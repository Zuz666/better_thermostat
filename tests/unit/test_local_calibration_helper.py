"""Unit tests for shared local calibration display and valve helpers."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock

from homeassistant.components.climate.const import HVACAction, HVACMode
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN, UnitOfTemperature
from homeassistant.core import State
import pytest

from custom_components.better_thermostat.core.decide import (
    ControlModeState,
    running_kernel_state,
)
from custom_components.better_thermostat.core.fsm.control_mode import ControlMode
from custom_components.better_thermostat.model_fixes.local_calibration import (
    crossed_valve_boundary,
    resolve_effective_room_temperature,
    resolve_live_valve_position,
    resolve_readonly_valve_sensor_position,
    resolve_trv_target_temperature,
    sync_display_local_calibration,
)
from custom_components.better_thermostat.trv import Trv
from custom_components.better_thermostat.utils.const import CalibrationMode
from tests.factories import ThermostatStandIn, trv_record

ENTITY_ID = "climate.test_trv"
VALVE_ENTITY_ID = "sensor.test_trv_position"


def _make_host(
    *,
    room_temperature: float | None = 21.0,
    heat_target_temperature: float = 21.5,
    hvac_action: HVACAction | None = HVACAction.IDLE,
    displayed_temperature: float | None = 22.0,
    last_calibration: float = -2.0,
    valve_position: float | None = None,
    valve_position_entity: str | None = None,
    valve_state: str | None = None,
    minimum_temperature: float | None = 5.0,
    maximum_temperature: float = 35.0,
    target_step: float | None = 0.5,
    control_mode: ControlMode = ControlMode.OPTIMAL,
) -> ThermostatStandIn:
    """Build a host stand-in for testing local calibration helpers."""
    host = ThermostatStandIn()
    host.device_name = "Test Local Helpers"
    host.room_temperature = room_temperature
    host.heat_target_temperature = heat_target_temperature
    host.hvac_action = hvac_action
    host.kernel_state = replace(
        running_kernel_state(), control_mode=ControlModeState(mode=control_mode)
    )
    host.hass = MagicMock()
    host.hass.config.units.temperature_unit = UnitOfTemperature.CELSIUS

    trv = trv_record(
        entity_id=ENTITY_ID,
        last_calibration=last_calibration,
        min_temp=minimum_temperature,
        max_temp=maximum_temperature,
        target_temp_step=target_step,
    )
    trv.current_temperature = displayed_temperature
    trv.valve_position = valve_position
    trv.valve_position_entity = valve_position_entity
    host.real_trvs = {ENTITY_ID: trv}

    trv_state = State(
        ENTITY_ID, HVACMode.HEAT, {"current_temperature": displayed_temperature}
    )
    sensor_state = (
        State(valve_position_entity, valve_state)
        if valve_position_entity is not None and valve_state is not None
        else None
    )
    host.hass.states.get.side_effect = lambda requested_entity_id: (
        sensor_state
        if requested_entity_id == valve_position_entity
        else trv_state
        if requested_entity_id == ENTITY_ID
        else None
    )
    return host


class TestValveBoundaryAndTelemetryHelpers:
    """Boundary detection and live valve position resolution."""

    @pytest.mark.parametrize(
        ("old_position", "new_position", "expected"),
        [
            (25.0, 25.0, False),
            (None, None, False),
            (None, 50.0, True),
            (50.0, None, True),
            (0.0, 5.0, True),
            (5.0, 0.0, True),
            (15.0, 20.0, True),
            (20.0, 15.0, True),
            (65.0, 60.0, True),
            (60.0, 65.0, True),
            (75.0, 80.0, True),
            (80.0, 75.0, True),
            (5.0, 19.0, False),
            (20.0, 55.0, False),
            (61.0, 79.0, False),
            (80.0, 95.0, False),
        ],
    )
    def test_crossed_valve_boundary_thresholds(
        self, old_position: float | None, new_position: float | None, expected: bool
    ) -> None:
        """Threshold predicates fire at 0, 20, 60, and 80 percent boundaries."""
        assert crossed_valve_boundary(old_position, new_position) is expected

    def test_resolve_readonly_valve_sensor_position(self) -> None:
        """Read-only sensor helper handles missing entities, bad strings, and live numbers."""
        no_entity_host = _make_host(valve_position_entity=None)
        assert (
            resolve_readonly_valve_sensor_position(
                no_entity_host, no_entity_host.real_trvs[ENTITY_ID]
            )
            is None
        )

        missing_state_host = _make_host(
            valve_position_entity=VALVE_ENTITY_ID, valve_state=None
        )
        assert (
            resolve_readonly_valve_sensor_position(
                missing_state_host, missing_state_host.real_trvs[ENTITY_ID]
            )
            is None
        )

        for bad_state in (STATE_UNAVAILABLE, STATE_UNKNOWN, "not_a_number"):
            bad_host = _make_host(
                valve_position_entity=VALVE_ENTITY_ID, valve_state=bad_state
            )
            assert (
                resolve_readonly_valve_sensor_position(
                    bad_host, bad_host.real_trvs[ENTITY_ID]
                )
                is None
            )

        live_host = _make_host(
            valve_position_entity=VALVE_ENTITY_ID, valve_state="42.5"
        )
        assert resolve_readonly_valve_sensor_position(
            live_host, live_host.real_trvs[ENTITY_ID]
        ) == pytest.approx(42.5)

    def test_resolve_live_valve_position_prefers_cached_attribute(self) -> None:
        """Cached valve position takes precedence over fallback read-only sensor state."""
        host = _make_host(
            valve_position=70.0, valve_position_entity=VALVE_ENTITY_ID, valve_state="20"
        )
        assert resolve_live_valve_position(
            host, host.real_trvs[ENTITY_ID]
        ) == pytest.approx(70.0)

        fallback_host = _make_host(
            valve_position=None, valve_position_entity=VALVE_ENTITY_ID, valve_state="20"
        )
        assert resolve_live_valve_position(
            fallback_host, fallback_host.real_trvs[ENTITY_ID]
        ) == pytest.approx(20.0)


class TestRoomTemperatureAndTargetHelpers:
    """Effective room temperature under fallback and target grid clamping."""

    def test_effective_room_temperature_averages_live_trvs_in_sensor_fallback(
        self,
    ) -> None:
        """SENSOR_FALLBACK uses the mean of live TRVs and falls back if unavailable."""
        optimal_host = _make_host(
            room_temperature=20.2,
            displayed_temperature=23.0,
            control_mode=ControlMode.OPTIMAL,
        )
        assert resolve_effective_room_temperature(optimal_host) == pytest.approx(20.2)

        fallback_host = _make_host(
            room_temperature=18.0,
            displayed_temperature=22.0,
            control_mode=ControlMode.SENSOR_FALLBACK,
        )
        second_trv = trv_record(entity_id="climate.second_trv")
        second_trv.current_temperature = 24.0
        fallback_host.real_trvs["climate.second_trv"] = second_trv
        unavailable_trv = trv_record(entity_id="climate.offline_trv")
        unavailable_trv.current_temperature = 10.0
        fallback_host.real_trvs["climate.offline_trv"] = unavailable_trv

        trv_one_state = State(ENTITY_ID, HVACMode.HEAT, {"current_temperature": 22.0})
        trv_two_state = State(
            "climate.second_trv", HVACMode.HEAT, {"current_temperature": 24.0}
        )
        offline_state = State("climate.offline_trv", STATE_UNAVAILABLE)
        fallback_host.hass.states.get.side_effect = {
            ENTITY_ID: trv_one_state,
            "climate.second_trv": trv_two_state,
            "climate.offline_trv": offline_state,
        }.get

        assert resolve_effective_room_temperature(fallback_host) == pytest.approx(23.0)

        fallback_host.hass.states.get.side_effect = lambda _requested: offline_state
        assert resolve_effective_room_temperature(fallback_host) == pytest.approx(18.0)

    def test_resolve_trv_target_temperature_quantizes_and_clamps(self) -> None:
        """TRV target temperature rounds onto device step and clamps within limits."""
        quantized_host = _make_host(heat_target_temperature=21.2, target_step=0.5)
        assert resolve_trv_target_temperature(
            quantized_host, quantized_host.real_trvs[ENTITY_ID]
        ) == pytest.approx(21.0)

        floor_host = _make_host(
            heat_target_temperature=3.0,
            minimum_temperature=5.0,
            maximum_temperature=30.0,
        )
        assert resolve_trv_target_temperature(
            floor_host, floor_host.real_trvs[ENTITY_ID]
        ) == pytest.approx(5.0)

        ceiling_host = _make_host(
            heat_target_temperature=40.0,
            minimum_temperature=None,
            maximum_temperature=30.0,
        )
        assert resolve_trv_target_temperature(
            ceiling_host, ceiling_host.real_trvs[ENTITY_ID]
        ) == pytest.approx(30.0)

        no_step_host = _make_host(heat_target_temperature=21.23)
        no_step_host.real_trvs[ENTITY_ID].target_temp_step = None
        assert resolve_trv_target_temperature(
            no_step_host, no_step_host.real_trvs[ENTITY_ID]
        ) == pytest.approx(21.0)

        tenth_step_host = _make_host(heat_target_temperature=21.23, target_step=0.1)
        assert resolve_trv_target_temperature(
            tenth_step_host, tenth_step_host.real_trvs[ENTITY_ID]
        ) == pytest.approx(21.2)


class TestSyncDisplayLocalCalibration:
    """Generic display synchronization helper behavior across actions and guards."""

    def test_guard_returns_candidate_when_inputs_missing_or_controller_active(
        self,
    ) -> None:
        """Missing TRV, reading, room temperature, or active balance preserves candidate."""
        missing_trv_host = _make_host()
        missing_trv_host.real_trvs = dict[str, Trv]()
        assert (
            sync_display_local_calibration(
                missing_trv_host,
                ENTITY_ID,
                -1.2,
                hold_margin_kelvin=0.5,
                safe_side_margin_kelvin=0.5,
                deadband_kelvin=0.75,
            )
            == -1.2
        )

        missing_room_host = _make_host(room_temperature=None)
        assert (
            sync_display_local_calibration(
                missing_room_host,
                ENTITY_ID,
                -1.2,
                hold_margin_kelvin=0.5,
                safe_side_margin_kelvin=0.5,
                deadband_kelvin=0.75,
            )
            == -1.2
        )

        balance_host = _make_host()
        balance_host.real_trvs[ENTITY_ID].calibration_balance = {
            "controller": CalibrationMode.MPC_CALIBRATION,
            "valve_percent": 40.0,
            "apply_valve": False,
        }
        assert (
            sync_display_local_calibration(
                balance_host,
                ENTITY_ID,
                -1.2,
                hold_margin_kelvin=0.5,
                safe_side_margin_kelvin=0.5,
                deadband_kelvin=0.75,
            )
            == -1.2
        )

    def test_idle_cooling_heating_and_off_sync_branches(self) -> None:
        """Side-margin and deadband checks govern hold vs update across actions."""
        # IDLE below safe_side_margin updates to hold_margin.
        idle_host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=21.2,
            displayed_temperature=21.6,
            last_calibration=-2.0,
        )
        assert sync_display_local_calibration(
            idle_host,
            ENTITY_ID,
            -9.0,
            hold_margin_kelvin=0.5,
            safe_side_margin_kelvin=0.3,
            deadband_kelvin=0.75,
        ) == pytest.approx(-1.6)

        # HEATING inside safe margin and deadband holds last calibration; beyond deadband updates.
        heating_hold = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=20.9,
            displayed_temperature=21.0,
            last_calibration=-2.0,
        )
        assert (
            sync_display_local_calibration(
                heating_hold,
                ENTITY_ID,
                -9.0,
                hold_margin_kelvin=0.5,
                safe_side_margin_kelvin=0.5,
                deadband_kelvin=0.75,
            )
            == -2.0
        )

        heating_update = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=21.2,
            displayed_temperature=21.4,
            last_calibration=-2.0,
        )
        assert sync_display_local_calibration(
            heating_update,
            ENTITY_ID,
            -9.0,
            hold_margin_kelvin=0.5,
            safe_side_margin_kelvin=0.5,
            deadband_kelvin=0.75,
        ) == pytest.approx(-2.4)

        off_host = _make_host(
            hvac_action=HVACAction.OFF,
            room_temperature=21.1,
            displayed_temperature=21.4,
            last_calibration=-1.0,
        )
        assert (
            sync_display_local_calibration(
                off_host,
                ENTITY_ID,
                -9.0,
                hold_margin_kelvin=0.5,
                safe_side_margin_kelvin=0.5,
                deadband_kelvin=0.75,
            )
            == -1.0
        )
