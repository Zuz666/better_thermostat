"""Unit tests for the TS0601_thermostat true-temperature and setpoint-pulse quirks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components.climate.const import HVACAction, HVACMode
from homeassistant.const import STATE_UNAVAILABLE, UnitOfTemperature
from homeassistant.core import State
import pytest

from custom_components.better_thermostat.core.clock import FakeClock
from custom_components.better_thermostat.core.decide import (
    ControlModeState,
    running_kernel_state,
)
from custom_components.better_thermostat.core.desired import (
    DesiredState,
    Suppression,
    TrvDesired,
)
from custom_components.better_thermostat.core.fsm.control_mode import ControlMode
from custom_components.better_thermostat.core.recorder import FlightRecorder
from custom_components.better_thermostat.core.snapshot import HvacMode as CoreHvacMode
from custom_components.better_thermostat.events.trv import convert_outbound_states
from custom_components.better_thermostat.model_fixes import TS0601_thermostat as ts0601
from custom_components.better_thermostat.model_fixes.TS0601_thermostat import (
    fix_local_calibration,
    fix_target_temperature_calibration,
    override_set_hvac_mode,
    override_set_temperature,
    resolve_local_calibration_setpoint,
)
from custom_components.better_thermostat.model_fixes.types import (
    LocalCalibrationSetpointPlan,
)
from custom_components.better_thermostat.trv import Trv
from custom_components.better_thermostat.utils.const import (
    CONF_CALIBRATION,
    CONF_CALIBRATION_MODE,
    CONF_FAST_VALVE_SETPOINT_PULSE,
    CONF_HOMEMATICIP,
    CalibrationMode,
    CalibrationOutput,
)
from custom_components.better_thermostat.utils.controlling import (
    _cancel_pulse_recheck,
    _schedule_pulse_recheck,
    control_trv,
)
from tests.factories import ThermostatStandIn, make_snapshot, trv_record

ENTITY_ID = "climate.ts0601_trv"
VALVE_ENTITY_ID = "sensor.ts0601_trv_position"
CALIBRATION_ENTITY_ID = "number.ts0601_trv_local_temperature_calibration"
_CONTROLLING = "custom_components.better_thermostat.utils.controlling"


def _close_coroutine(coroutine, **_kwargs):
    """Close spawned coroutines to avoid unawaited coroutine warnings."""
    if asyncio.iscoroutine(coroutine):
        coroutine.close()
    return MagicMock()


def _make_host(
    *,
    room_temperature: float | None = 22.0,
    heat_target_temperature: float = 21.5,
    hvac_action: HVACAction | None = HVACAction.IDLE,
    bt_hvac_mode: HVACMode = HVACMode.HEAT,
    displayed_temperature: float | None = 22.5,
    last_calibration: float = -2.0,
    min_local_calibration: float = -7.0,
    max_local_calibration: float = 7.0,
    valve_position: float | None = 0.0,
    valve_position_entity: str | None = None,
    valve_state_value: str | None = None,
    minimum_temperature: float | None = 5.0,
    maximum_temperature: float = 35.0,
    target_step: float = 0.5,
    fast_valve_setpoint_pulse: bool = False,
    homematicip: bool = False,
    control_mode: ControlMode = ControlMode.OPTIMAL,
    with_calibration_balance: bool = False,
    include_trv: bool = True,
    now_monotonic: float = 100.0,
) -> ThermostatStandIn:
    """Build a host stand-in with one TS0601_thermostat TRV."""
    host = ThermostatStandIn()
    host.device_name = "Test TS0601"
    host.context = None
    host.room_temperature = room_temperature
    host.heat_target_temperature = heat_target_temperature
    host.hvac_action = hvac_action
    host.bt_hvac_mode = bt_hvac_mode
    host.clock = FakeClock(monotonic_value=now_monotonic)
    host.kernel_state = replace(
        running_kernel_state(), control_mode=ControlModeState(mode=control_mode)
    )
    host.hass = MagicMock()
    host.hass.config.units.temperature_unit = UnitOfTemperature.CELSIUS
    host.hass.services.async_call = AsyncMock()
    host.hass.states.get.side_effect = lambda entity: (
        State(entity, valve_state_value)
        if entity == valve_position_entity and valve_state_value is not None
        else None
    )
    if not include_trv:
        host.real_trvs = dict[str, Trv]()
        return host

    trv = trv_record(
        entity_id=ENTITY_ID,
        last_calibration=last_calibration,
        min_temp=minimum_temperature,
        max_temp=maximum_temperature,
        target_temp_step=target_step,
        calibration=CalibrationOutput.LOCAL_BASED,
        model="TS0601_thermostat",
    )
    trv.current_temperature = displayed_temperature
    trv.min_local_calibration = min_local_calibration
    trv.max_local_calibration = max_local_calibration
    trv.valve_position = valve_position
    trv.valve_position_entity = valve_position_entity
    trv.local_calibration_step = 0.5
    trv.model_quirks = ts0601._MODEL_QUIRKS
    trv.advanced = {
        CONF_CALIBRATION: CalibrationOutput.LOCAL_BASED,
        CONF_CALIBRATION_MODE: CalibrationMode.HEATING_POWER_CALIBRATION,
        CONF_FAST_VALVE_SETPOINT_PULSE: fast_valve_setpoint_pulse,
        CONF_HOMEMATICIP: homematicip,
    }
    if with_calibration_balance:
        trv.calibration_balance = {
            "controller": CalibrationMode.HEATING_POWER_CALIBRATION,
            "valve_percent": 50.0,
            "apply_valve": False,
            "debug": {"source": "heating_power_calibration"},
        }
    host.real_trvs = {ENTITY_ID: trv}
    return host


class TestOptionATrueTemperatureSync:
    """Default TS0601 behavior syncs displayed temperature smoothly without snap jumps."""

    def test_missing_room_temperature_returns_candidate_offset(self) -> None:
        """Missing room temperature returns the candidate offset."""
        host = _make_host(room_temperature=None)
        assert fix_local_calibration(host, ENTITY_ID, -1.5) == -1.5

    def test_missing_trv_record_returns_candidate_offset(self) -> None:
        """Unknown entity ids return the candidate offset."""
        host = _make_host(include_trv=False)
        assert fix_local_calibration(host, ENTITY_ID, -1.5) == -1.5

    def test_missing_trv_current_temperature_returns_candidate_offset(self) -> None:
        """Missing TRV temperature reading returns the candidate offset."""
        host = _make_host(displayed_temperature=None)
        assert fix_local_calibration(host, ENTITY_ID, -1.5) == -1.5

    def test_valve_controller_balance_passes_through_candidate_offset(self) -> None:
        """Valve controller balance passes through the candidate offset."""
        host = _make_host(with_calibration_balance=True)
        assert fix_local_calibration(host, ENTITY_ID, -3.5) == -3.5

    @pytest.mark.parametrize("valve_position", [0.0, 35.0, 100.0])
    def test_heating_keeps_smooth_true_temperature_sync_without_snap(
        self, valve_position: float
    ) -> None:
        """Open or closed valve positions under HEATING hold smooth display sync without snaps."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=21.0,
            displayed_temperature=21.0,
            last_calibration=-3.0,
            valve_position=valve_position,
        )
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == -3.0

    @pytest.mark.parametrize("action", [HVACAction.IDLE, HVACAction.COOLING])
    def test_idle_and_cooling_sync_without_snap_and_respect_deadband(
        self, action: HVACAction
    ) -> None:
        """Positive valve positions under IDLE or COOLING adjust smoothly past margin without snap jumps."""
        host = _make_host(
            hvac_action=action,
            heat_target_temperature=21.5,
            room_temperature=21.6,
            displayed_temperature=21.6,
            last_calibration=-2.5,
            valve_position=25.0,
        )
        # raw = 24.1; desired = max(21.6, 22.0) = 22.0 => -2.1 (no +7.0 K snap)
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(-2.1)

        steady_host = _make_host(
            hvac_action=action,
            heat_target_temperature=21.5,
            room_temperature=21.6,
            displayed_temperature=22.4,
            last_calibration=-2.0,
            valve_position=25.0,
        )
        assert fix_local_calibration(steady_host, ENTITY_ID, -9.0) == -2.0

    @pytest.mark.parametrize("action", [HVACAction.OFF, None])
    def test_off_and_unknown_actions_sync_room_temperature_with_deadband(
        self, action: HVACAction | None
    ) -> None:
        """Non-active HVAC actions hold inside deadband and recompute outside it."""
        inside_host = _make_host(
            hvac_action=action,
            room_temperature=21.0,
            displayed_temperature=21.5,
            last_calibration=-2.5,
        )
        assert fix_local_calibration(inside_host, ENTITY_ID, -9.0) == -2.5

        outside_host = _make_host(
            hvac_action=action,
            room_temperature=21.0,
            displayed_temperature=22.0,
            last_calibration=-2.5,
        )
        assert fix_local_calibration(outside_host, ENTITY_ID, -9.0) == pytest.approx(
            -3.5
        )

    def test_resolve_setpoint_leaves_target_unchanged_when_pulse_disabled(self) -> None:
        """Default Option A mode leaves the commanded setpoint unchanged."""
        heating_host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            valve_position=0.0,
            fast_valve_setpoint_pulse=False,
        )
        assert resolve_local_calibration_setpoint(
            heating_host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=21.5, recheck_after_seconds=None)

        idle_host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            displayed_temperature=22.5,
            valve_position=100.0,
            fast_valve_setpoint_pulse=False,
        )
        assert resolve_local_calibration_setpoint(
            idle_host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=21.5, recheck_after_seconds=None)


class TestOptionBFastValveSetpointPulse:
    """Opt-in fast setpoint pulse drives full stroke with strict fail-safe bounds."""

    def test_heating_starts_bounded_open_pulse_up_to_sixty_percent(self) -> None:
        """HEATING starts an open pulse bounded by max_temp up to 60 percent valve."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            maximum_temperature=35.0,
            valve_position=0.0,
        )
        plan = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert plan == LocalCalibrationSetpointPlan(
            setpoint=33.5, recheck_after_seconds=90.0
        )

        clamped_host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=24.0,
            maximum_temperature=30.0,
            valve_position=60.0,
        )
        assert resolve_local_calibration_setpoint(
            clamped_host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=30.0, recheck_after_seconds=90.0)

        already_open_host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            valve_position=65.0,
        )
        assert resolve_local_calibration_setpoint(
            already_open_host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=21.5, recheck_after_seconds=None)

    @pytest.mark.parametrize("action", [HVACAction.IDLE, HVACAction.COOLING])
    def test_idle_and_cooling_start_bounded_close_pulse_from_twenty_percent(
        self, action: HVACAction
    ) -> None:
        """IDLE and COOLING start a close pulse bounded by min_temp at or above 20 percent."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=action,
            heat_target_temperature=21.5,
            displayed_temperature=22.0,
            minimum_temperature=5.0,
            valve_position=100.0,
        )
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=11.5, recheck_after_seconds=90.0)

        fallback_minimum_host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=action,
            heat_target_temperature=12.0,
            displayed_temperature=11.0,
            minimum_temperature=None,
            valve_position=20.0,
        )
        assert resolve_local_calibration_setpoint(
            fallback_minimum_host, ENTITY_ID, 12.0
        ) == LocalCalibrationSetpointPlan(setpoint=5.0, recheck_after_seconds=90.0)

        near_closed_host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=action,
            heat_target_temperature=21.5,
            displayed_temperature=22.0,
            valve_position=15.0,
        )
        assert resolve_local_calibration_setpoint(
            near_closed_host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=21.5, recheck_after_seconds=None)

    def test_pulse_continues_then_completes_at_stroke_endpoint_with_cooldown(
        self,
    ) -> None:
        """In-flight pulse tracks remaining time, completes at 80 percent, and enforces cooldown."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            valve_position=0.0,
            now_monotonic=100.0,
        )
        trv = host.real_trvs[ENTITY_ID]

        started = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert started == LocalCalibrationSetpointPlan(
            setpoint=33.5, recheck_after_seconds=90.0
        )

        host.clock.advance(30.0)
        trv.valve_position = 50.0
        continuing = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert continuing == LocalCalibrationSetpointPlan(
            setpoint=33.5, recheck_after_seconds=60.0
        )

        host.clock.advance(10.0)
        trv.valve_position = 80.0
        completed = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert completed == LocalCalibrationSetpointPlan(
            setpoint=21.5, recheck_after_seconds=None
        )
        assert "_ts0601_pulse_direction" not in trv.extra
        assert "_ts0601_pulse_started_monotonic" not in trv.extra

        # Success cooldown blocks re-pulsing for 180 seconds from completion (t=140).
        host.clock.advance(60.0)
        trv.valve_position = 50.0
        blocked = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert blocked == LocalCalibrationSetpointPlan(
            setpoint=21.5, recheck_after_seconds=None
        )

        host.clock.advance(120.0)
        restarted = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert restarted == LocalCalibrationSetpointPlan(
            setpoint=33.5, recheck_after_seconds=90.0
        )

    def test_pulse_timeout_restores_setpoint_and_applies_longer_cooldown(self) -> None:
        """Elapsed pulse duration aborts back to room setpoint and enters timeout cooldown."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            displayed_temperature=22.0,
            valve_position=100.0,
            now_monotonic=100.0,
        )
        trv = host.real_trvs[ENTITY_ID]
        assert (
            resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5).setpoint == 11.5
        )

        host.clock.advance(90.0)
        trv.valve_position = 40.0
        timed_out = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert timed_out == LocalCalibrationSetpointPlan(
            setpoint=21.5, recheck_after_seconds=None
        )

        # Timeout cooldown runs 900 seconds from t=190 until t=1090.
        host.clock.advance(310.0)
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=21.5, recheck_after_seconds=None)

        host.clock.advance(590.0)
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=11.5, recheck_after_seconds=90.0)

    def test_active_pulse_without_start_timestamp_clears_to_timeout_cooldown(
        self,
    ) -> None:
        """Corrupted active pulse missing start timestamp aborts into timeout cooldown."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            valve_position=25.0,
            now_monotonic=100.0,
        )
        trv = host.real_trvs[ENTITY_ID]
        trv.extra["_ts0601_pulse_direction"] = "open"

        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=21.5, recheck_after_seconds=None)
        assert "_ts0601_pulse_direction" not in trv.extra
        assert trv.extra["_ts0601_pulse_cooldown_until_monotonic"] == 1000.0

    def test_direction_flip_mid_pulse_clears_and_switches_or_restores(self) -> None:
        """Changing between HEATING and IDLE mid-pulse clears old state cleanly."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            valve_position=30.0,
            now_monotonic=100.0,
        )
        trv = host.real_trvs[ENTITY_ID]
        assert (
            resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5).setpoint == 33.5
        )

        host.clock.advance(20.0)
        host.hvac_action = HVACAction.IDLE
        flipped_close = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert flipped_close == LocalCalibrationSetpointPlan(
            setpoint=11.0, recheck_after_seconds=90.0
        )
        assert trv.extra["_ts0601_pulse_direction"] == "close"

        host.clock.advance(10.0)
        trv.valve_position = 10.0
        host.hvac_action = HVACAction.IDLE
        still_closing = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert still_closing == LocalCalibrationSetpointPlan(
            setpoint=11.0, recheck_after_seconds=80.0
        )

        trv.valve_position = 0.0
        restored = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert restored == LocalCalibrationSetpointPlan(
            setpoint=21.5, recheck_after_seconds=None
        )
        assert "_ts0601_pulse_direction" not in trv.extra

        # Flipping from open to IDLE below the close threshold restores immediately.
        below_threshold_host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            valve_position=10.0,
            now_monotonic=100.0,
        )
        assert (
            resolve_local_calibration_setpoint(
                below_threshold_host, ENTITY_ID, 21.5
            ).setpoint
            == 33.5
        )
        below_threshold_host.hvac_action = HVACAction.IDLE
        assert resolve_local_calibration_setpoint(
            below_threshold_host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=21.5, recheck_after_seconds=None)
        assert (
            "_ts0601_pulse_direction"
            not in below_threshold_host.real_trvs[ENTITY_ID].extra
        )

    def test_pulse_reads_readonly_valve_entity_when_cached_valve_none(self) -> None:
        """Missing cached valve falls back to live read-only sensor state."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            valve_position=None,
            valve_position_entity=VALVE_ENTITY_ID,
            valve_state_value="25",
        )
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=33.5, recheck_after_seconds=90.0)

    @dataclass(frozen=True, kw_only=True)
    class _FailSafeCase:
        """One fail-safe condition expected to abort an active pulse."""

        valve_position: float | None = 25.0
        valve_state_value: str | None = "25"
        bt_hvac_mode: HVACMode = HVACMode.HEAT
        control_mode: ControlMode = ControlMode.OPTIMAL
        homematicip: bool = False
        with_calibration_balance: bool = False
        hvac_action: HVACAction | None = HVACAction.HEATING
        displayed_temperature: float | None = 21.0

    @pytest.mark.parametrize(
        "case",
        [
            _FailSafeCase(valve_position=None, valve_state_value=STATE_UNAVAILABLE),
            _FailSafeCase(bt_hvac_mode=HVACMode.OFF),
            _FailSafeCase(control_mode=ControlMode.HOLD),
            _FailSafeCase(control_mode=ControlMode.SENSOR_FALLBACK),
            _FailSafeCase(homematicip=True),
            _FailSafeCase(with_calibration_balance=True),
            _FailSafeCase(hvac_action=HVACAction.OFF),
            _FailSafeCase(displayed_temperature=None),
        ],
    )
    def test_fail_safe_conditions_abort_active_pulse(self, case: _FailSafeCase) -> None:
        """Unsafe operating states clear active pulses and restore normal setpoint."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=case.hvac_action,
            bt_hvac_mode=case.bt_hvac_mode,
            control_mode=case.control_mode,
            homematicip=case.homematicip,
            with_calibration_balance=case.with_calibration_balance,
            displayed_temperature=case.displayed_temperature,
            valve_position=case.valve_position,
            valve_position_entity=VALVE_ENTITY_ID,
            valve_state_value=case.valve_state_value,
        )
        trv = host.real_trvs[ENTITY_ID]
        trv.extra["_ts0601_pulse_direction"] = "open"
        trv.extra["_ts0601_pulse_started_monotonic"] = 90.0
        trv.extra["_ts0601_pulse_setpoint"] = 33.5

        plan = resolve_local_calibration_setpoint(host, ENTITY_ID, 21.5)
        assert plan == LocalCalibrationSetpointPlan(
            setpoint=21.5, recheck_after_seconds=None
        )
        assert "_ts0601_pulse_direction" not in trv.extra
        assert "_ts0601_pulse_started_monotonic" not in trv.extra

    def test_missing_trv_restores_setpoint(self) -> None:
        """Unknown TRV entity returns normal setpoint without recheck delay."""
        host = _make_host(fast_valve_setpoint_pulse=True, include_trv=False)
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 21.5
        ) == LocalCalibrationSetpointPlan(setpoint=21.5, recheck_after_seconds=None)


class TestOptionBWiringAndExistingSurface:
    """Outbound payload conversion, controlling retry wiring, cleanup, and overrides."""

    def test_convert_outbound_states_propagates_pulse_and_recheck(self) -> None:
        """Outbound conversion carries the pulsed setpoint and recheck timeout."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            last_calibration=-3.0,
            valve_position=0.0,
        )
        host.map_on_hvac_mode = HVACMode.HEAT
        host.room_temperature_filtered = 21.0
        host.tolerance = 0.3
        host.call_for_heat = True
        host.humidity_sensor_entity_id = None
        host.window_open = False
        trv = host.real_trvs[ENTITY_ID]
        trv.hvac_modes = [HVACMode.OFF, HVACMode.HEAT]

        payload = convert_outbound_states(host, ENTITY_ID, HVACMode.HEAT)
        assert payload is not None
        assert payload["temperature"] == 33.5
        assert payload["recheck_after_seconds"] == 90.0

    def _controlling_host(
        self,
        *,
        bt_hvac_mode: HVACMode = HVACMode.HEAT,
        control_mode: ControlMode = ControlMode.OPTIMAL,
    ) -> ThermostatStandIn:
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            bt_hvac_mode=bt_hvac_mode,
            control_mode=control_mode,
            heat_target_temperature=21.5,
            displayed_temperature=21.0,
            last_calibration=-3.0,
            valve_position=0.0,
        )
        host._temperature_lock = asyncio.Lock()
        host.attr_hvac_action = host.hvac_action
        host.bt_target_temperature_step = 0.5
        host.bt_min_temp = 5.0
        host.bt_max_temp = 35.0
        host.cool_target_temperature = None
        host.room_temperature_filtered = 21.0
        host.temperature_slope = None
        host.window_open = False
        host.window_sensor_entity_id = None
        host.cooler_entity_id = None
        host.outdoor_sensor_entity_id = None
        host.weather_entity_id = None
        host.call_for_heat = True
        host.preset_mode = None
        host.tolerance = 0.3
        host.ignore_states = False
        host.in_maintenance = False
        host.degraded_mode = False
        host.startup_running = False
        host.control_queue_task = asyncio.Queue(maxsize=1)
        host.task_manager = MagicMock(
            create_task=MagicMock(side_effect=_close_coroutine)
        )
        host.flight_recorder = FlightRecorder()
        host.calculate_heating_power = AsyncMock()
        host.hass.states.get.side_effect = None
        host.hass.states.get.return_value = State(
            ENTITY_ID, bt_hvac_mode, {"temperature": 21.5, "current_temperature": 21.0}
        )
        trv = host.real_trvs[ENTITY_ID]
        trv.hvac_mode = bt_hvac_mode
        trv.hvac_modes = [HVACMode.OFF, HVACMode.HEAT]
        trv.last_hvac_mode = bt_hvac_mode
        trv.commanded_setpoint = 21.5
        trv.system_mode_received = True
        trv.target_temperature_received = True
        trv.calibration_received = True
        trv.last_calibration_requested = -3.0
        trv.local_temperature_calibration_entity = CALIBRATION_ENTITY_ID
        return host

    @pytest.mark.asyncio
    async def test_control_trv_schedules_pulse_recheck_retry(self) -> None:
        """Active pulse recheck schedules a budget retry for timeout recovery."""
        host = self._controlling_host()
        snapshot = make_snapshot()
        desired = DesiredState(
            call_for_heat=True,
            trvs={
                ENTITY_ID: TrvDesired(
                    entity_id=ENTITY_ID,
                    hvac_mode=CoreHvacMode.HEAT,
                    setpoint=21.5,
                    suppression=None,
                )
            },
        )
        outbound = {
            "system_mode": HVACMode.HEAT,
            "temperature": 33.5,
            "local_temperature_calibration": -3.0,
            "recheck_after_seconds": 90.0,
        }
        with (
            patch(f"{_CONTROLLING}.convert_outbound_states", return_value=outbound),
            patch(
                f"{_CONTROLLING}.get_calibration_offset",
                autospec=True,
                return_value=-3.0,
            ),
            patch(f"{_CONTROLLING}.set_temperature", autospec=True, return_value=True),
            patch(f"{_CONTROLLING}.control_cooler", AsyncMock()),
            patch(f"{_CONTROLLING}._schedule_pulse_recheck") as schedule_recheck,
            patch(f"{_CONTROLLING}._cancel_pulse_recheck") as cancel_recheck,
            patch(f"{_CONTROLLING}.asyncio.sleep", AsyncMock()),
        ):
            result = await control_trv(host, ENTITY_ID, cycle=(snapshot, desired))

        assert result is True
        schedule_recheck.assert_called_once_with(host, ENTITY_ID, 90.0)
        cancel_recheck.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("bt_hvac_mode", "control_mode", "core_hvac_mode", "suppression"),
        [
            (HVACMode.OFF, ControlMode.OPTIMAL, CoreHvacMode.OFF, None),
            (HVACMode.HEAT, ControlMode.HOLD, CoreHvacMode.HEAT, None),
            (HVACMode.HEAT, ControlMode.OPTIMAL, CoreHvacMode.OFF, Suppression.WINDOW),
        ],
    )
    async def test_control_trv_clears_active_pulse_when_suppressed_or_off(
        self,
        bt_hvac_mode: HVACMode,
        control_mode: ControlMode,
        core_hvac_mode: CoreHvacMode,
        suppression: Suppression | None,
    ) -> None:
        """OFF, HOLD, or suppressed cycles clear active pulse state and cancel recheck."""
        host = self._controlling_host(
            bt_hvac_mode=bt_hvac_mode, control_mode=control_mode
        )
        trv = host.real_trvs[ENTITY_ID]
        trv.extra["_ts0601_pulse_direction"] = "open"
        trv.extra["_ts0601_pulse_started_monotonic"] = 90.0
        trv.extra["_ts0601_pulse_setpoint"] = 33.5
        snapshot = make_snapshot()
        desired = DesiredState(
            call_for_heat=False,
            trvs={
                ENTITY_ID: TrvDesired(
                    entity_id=ENTITY_ID,
                    hvac_mode=core_hvac_mode,
                    setpoint=21.5,
                    suppression=suppression,
                )
            },
        )
        outbound = {
            "system_mode": bt_hvac_mode,
            "temperature": 33.5,
            "local_temperature_calibration": -3.0,
            "recheck_after_seconds": 90.0,
        }
        with (
            patch(f"{_CONTROLLING}.convert_outbound_states", return_value=outbound),
            patch(
                f"{_CONTROLLING}.get_calibration_offset",
                autospec=True,
                return_value=-3.0,
            ),
            patch(f"{_CONTROLLING}.set_temperature", autospec=True, return_value=True),
            patch(f"{_CONTROLLING}.control_cooler", AsyncMock()),
            patch(f"{_CONTROLLING}._schedule_pulse_recheck") as schedule_recheck,
            patch(f"{_CONTROLLING}._cancel_pulse_recheck") as cancel_recheck,
            patch(f"{_CONTROLLING}.asyncio.sleep", AsyncMock()),
        ):
            await control_trv(host, ENTITY_ID, cycle=(snapshot, desired))

        assert "_ts0601_pulse_direction" not in trv.extra
        assert "_ts0601_pulse_started_monotonic" not in trv.extra
        assert "_ts0601_pulse_setpoint" not in trv.extra
        schedule_recheck.assert_not_called()
        cancel_recheck.assert_called_once_with(trv)

    @pytest.mark.asyncio
    async def test_pulse_recheck_scheduler_deduplicates_replaces_and_cancels(
        self,
    ) -> None:
        """Pulse recheck helper deduplicates later timers, replaces earlier ones, and cancels cleanly."""
        host = self._controlling_host()
        host.hass.loop = asyncio.get_running_loop()
        trv = host.real_trvs[ENTITY_ID]
        callbacks = []
        cancelled_timers: list[int] = []

        def fake_call_later(_hass, _delay, action):
            callbacks.append(action)
            token = len(callbacks)
            return lambda: cancelled_timers.append(token)

        created_tasks: list[asyncio.Task[object]] = []

        def track_task(coroutine, name=None):
            task = asyncio.create_task(coroutine, name=name)
            created_tasks.append(task)
            return task

        host.task_manager = MagicMock(create_task=MagicMock(side_effect=track_task))

        with (
            patch(f"{_CONTROLLING}.async_call_later", side_effect=fake_call_later),
            patch(f"{_CONTROLLING}.request_control_cycle") as request_cycle,
        ):
            _schedule_pulse_recheck(host, ENTITY_ID, 90.0)
            await asyncio.sleep(0)
            first = trv.pulse_recheck
            assert first is not None

            # A later deadline keeps the earlier scheduled recheck intact.
            _schedule_pulse_recheck(host, ENTITY_ID, 120.0)
            assert trv.pulse_recheck is first
            assert len(created_tasks) == 1

            # An earlier deadline cancels the previous recheck and replaces it.
            _schedule_pulse_recheck(host, ENTITY_ID, 30.0)
            await asyncio.sleep(0)
            assert first.task.cancelled()
            second = trv.pulse_recheck
            assert second is not None
            assert second is not first

            # Firing the HA timer resolves the waiter and queues a control cycle.
            callbacks[-1](None)
            await second.task
            assert trv.pulse_recheck is None
            request_cycle.assert_called_once_with(host)

            # Scheduling again then cancelling removes the pending task cleanly.
            _schedule_pulse_recheck(host, ENTITY_ID, 60.0)
            await asyncio.sleep(0)
            pending = trv.pulse_recheck
            assert pending is not None
            _cancel_pulse_recheck(trv)
            await asyncio.sleep(0)
            assert trv.pulse_recheck is None
            assert pending.task.cancelled()
            assert len(cancelled_timers) == 3

    def test_forget_external_temperature_writes_clears_ts0601_pulse_keys(self) -> None:
        """Forgetting writes removes TS0601 pulse scratchpad direction, start, and cooldown."""
        trv = trv_record(entity_id=ENTITY_ID)
        trv.extra["_ts0601_pulse_direction"] = "open"
        trv.extra["_ts0601_pulse_started_monotonic"] = 100.0
        trv.extra["_ts0601_pulse_setpoint"] = 33.5
        trv.extra["_ts0601_pulse_cooldown_until_monotonic"] = 280.0

        trv.forget_external_temperature_writes()

        assert "_ts0601_pulse_direction" not in trv.extra
        assert "_ts0601_pulse_started_monotonic" not in trv.extra
        assert "_ts0601_pulse_setpoint" not in trv.extra
        assert "_ts0601_pulse_cooldown_until_monotonic" not in trv.extra

    @pytest.mark.asyncio
    async def test_target_temperature_fix_and_no_op_overrides(self) -> None:
        """TS0601 target temperature fix nudges small gaps by 1.5 K and leaves overrides disabled."""
        host = _make_host()
        host.hass.states.get.side_effect = None
        host.hass.states.get.return_value = State(
            ENTITY_ID, HVACMode.HEAT, {"current_temperature": 20.5}
        )
        assert fix_target_temperature_calibration(
            host, ENTITY_ID, 21.0
        ) == pytest.approx(22.5)
        assert fix_target_temperature_calibration(
            host, ENTITY_ID, 23.0
        ) == pytest.approx(23.0)
        host.hass.states.get.return_value = None
        assert fix_target_temperature_calibration(
            host, ENTITY_ID, 21.0
        ) == pytest.approx(21.0)
        assert await override_set_hvac_mode(host, ENTITY_ID, HVACMode.HEAT) is False
        assert await override_set_temperature(host, ENTITY_ID, 21.0) is False


class TestRailSaturationAndPinnedPulse:
    """Calibration limit assist and pinned pulse setpoints prevent sawtooth and rewrites."""

    def test_lower_rail_heating_assists_both_options_and_valve_outages(self) -> None:
        """HEATING at minimum calibration assists setpoint past warm display."""
        for pulse_enabled, valve_position, valve_state in (
            (False, 100.0, "100"),
            (True, 65.0, "65"),
            (True, None, STATE_UNAVAILABLE),
        ):
            host = _make_host(
                fast_valve_setpoint_pulse=pulse_enabled,
                hvac_action=HVACAction.HEATING,
                heat_target_temperature=24.0,
                displayed_temperature=28.0,
                last_calibration=-9.0,
                min_local_calibration=-9.0,
                max_local_calibration=9.0,
                maximum_temperature=35.0,
                valve_position=valve_position,
                valve_position_entity=VALVE_ENTITY_ID,
                valve_state_value=valve_state,
            )
            assert resolve_local_calibration_setpoint(
                host, ENTITY_ID, 24.0
            ) == LocalCalibrationSetpointPlan(setpoint=29.5, recheck_after_seconds=None)

        clamped_host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=24.0,
            displayed_temperature=29.5,
            last_calibration=-9.0,
            min_local_calibration=-9.0,
            max_local_calibration=9.0,
            maximum_temperature=30.0,
            valve_position=100.0,
        )
        assert resolve_local_calibration_setpoint(
            clamped_host, ENTITY_ID, 24.0
        ) == LocalCalibrationSetpointPlan(setpoint=30.0, recheck_after_seconds=None)

    def test_upper_rail_idle_assists_and_respects_floor(self) -> None:
        """IDLE or COOLING at maximum calibration assists setpoint past cool display."""
        for action in (HVACAction.IDLE, HVACAction.COOLING):
            host = _make_host(
                hvac_action=action,
                heat_target_temperature=22.5,
                displayed_temperature=21.0,
                last_calibration=9.0,
                min_local_calibration=-9.0,
                max_local_calibration=9.0,
                minimum_temperature=5.0,
                valve_position=0.0,
            )
            assert resolve_local_calibration_setpoint(
                host, ENTITY_ID, 22.5
            ) == LocalCalibrationSetpointPlan(setpoint=19.5, recheck_after_seconds=None)

        floored_host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=10.0,
            displayed_temperature=5.5,
            last_calibration=9.0,
            min_local_calibration=-9.0,
            max_local_calibration=9.0,
            minimum_temperature=None,
            valve_position=0.0,
        )
        assert resolve_local_calibration_setpoint(
            floored_host, ENTITY_ID, 10.0
        ) == LocalCalibrationSetpointPlan(setpoint=5.0, recheck_after_seconds=None)

    @pytest.mark.parametrize(
        ("action", "displayed", "last_cal", "bt_mode", "ctrl_mode", "balanced"),
        [
            (HVACAction.HEATING, 28.0, -8.5, HVACMode.HEAT, ControlMode.OPTIMAL, False),
            (HVACAction.HEATING, 23.0, -9.0, HVACMode.HEAT, ControlMode.OPTIMAL, False),
            (HVACAction.IDLE, 28.0, -9.0, HVACMode.HEAT, ControlMode.OPTIMAL, False),
            (HVACAction.IDLE, 21.0, 8.5, HVACMode.HEAT, ControlMode.OPTIMAL, False),
            (HVACAction.IDLE, 25.0, 9.0, HVACMode.HEAT, ControlMode.OPTIMAL, False),
            (HVACAction.HEATING, 21.0, 9.0, HVACMode.HEAT, ControlMode.OPTIMAL, False),
            (HVACAction.HEATING, 28.0, -9.0, HVACMode.OFF, ControlMode.OPTIMAL, False),
            (HVACAction.HEATING, 28.0, -9.0, HVACMode.HEAT, ControlMode.HOLD, False),
            (
                HVACAction.HEATING,
                28.0,
                -9.0,
                HVACMode.HEAT,
                ControlMode.SENSOR_FALLBACK,
                False,
            ),
            (HVACAction.HEATING, 28.0, -9.0, HVACMode.HEAT, ControlMode.OPTIMAL, True),
        ],
    )
    def test_rail_assist_inactive_when_off_rail_safe_or_guarded(
        self,
        action: HVACAction,
        displayed: float,
        last_cal: float,
        bt_mode: HVACMode,
        ctrl_mode: ControlMode,
        balanced: bool,
    ) -> None:
        """Assist stays inactive off the limits, well on the safe side, or under guards."""
        host = _make_host(
            hvac_action=action,
            bt_hvac_mode=bt_mode,
            control_mode=ctrl_mode,
            with_calibration_balance=balanced,
            heat_target_temperature=24.0,
            displayed_temperature=displayed,
            last_calibration=last_cal,
            min_local_calibration=-9.0,
            max_local_calibration=9.0,
            valve_position=100.0 if action == HVACAction.HEATING else 0.0,
        )
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 24.0
        ) == LocalCalibrationSetpointPlan(setpoint=24.0, recheck_after_seconds=None)

    def test_option_b_completes_or_times_out_into_rail_assist_then_recovers(
        self,
    ) -> None:
        """Open pulse on lower rail restores into assisted setpoint instead of room target."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=24.0,
            displayed_temperature=28.0,
            last_calibration=-9.0,
            min_local_calibration=-9.0,
            max_local_calibration=9.0,
            valve_position=60.0,
            now_monotonic=100.0,
        )
        trv = host.real_trvs[ENTITY_ID]

        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 24.0
        ) == LocalCalibrationSetpointPlan(setpoint=35.0, recheck_after_seconds=90.0)
        assert trv.extra["_ts0601_pulse_setpoint"] == 35.0

        host.clock.advance(20.0)
        trv.valve_position = 100.0
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 24.0
        ) == LocalCalibrationSetpointPlan(setpoint=29.5, recheck_after_seconds=None)
        assert "_ts0601_pulse_setpoint" not in trv.extra

        # Cooling down the radiator off the -9.0 limit immediately restores 24.0.
        host.clock.advance(20.0)
        trv.valve_position = 55.0
        trv.last_calibration = -8.5
        trv.current_temperature = 23.0
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 24.0
        ) == LocalCalibrationSetpointPlan(setpoint=24.0, recheck_after_seconds=None)

        # Timeout while pinned on the -9.0 rail also exits into assisted 29.5.
        host.clock.advance(200.0)
        trv.last_calibration = -9.0
        trv.current_temperature = 28.0
        trv.valve_position = 50.0
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 24.0
        ) == LocalCalibrationSetpointPlan(setpoint=35.0, recheck_after_seconds=90.0)
        host.clock.advance(90.0)
        assert resolve_local_calibration_setpoint(
            host, ENTITY_ID, 24.0
        ) == LocalCalibrationSetpointPlan(setpoint=29.5, recheck_after_seconds=None)

    def test_pinned_pulse_setpoint_ignores_mid_pulse_display_rise_and_backfills_legacy(
        self,
    ) -> None:
        """An active pulse retains its initial setpoint across display temperature updates."""
        host = _make_host(
            fast_valve_setpoint_pulse=True,
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=24.0,
            displayed_temperature=23.5,
            valve_position=100.0,
            now_monotonic=100.0,
        )
        trv = host.real_trvs[ENTITY_ID]

        started = resolve_local_calibration_setpoint(host, ENTITY_ID, 24.0)
        assert started == LocalCalibrationSetpointPlan(
            setpoint=13.5, recheck_after_seconds=90.0
        )
        assert trv.extra["_ts0601_pulse_setpoint"] == 13.5

        host.clock.advance(30.0)
        trv.current_temperature = 25.0
        still_closing = resolve_local_calibration_setpoint(host, ENTITY_ID, 24.0)
        assert still_closing == LocalCalibrationSetpointPlan(
            setpoint=13.5, recheck_after_seconds=60.0
        )

        trv.valve_position = 0.0
        completed = resolve_local_calibration_setpoint(host, ENTITY_ID, 24.0)
        assert completed == LocalCalibrationSetpointPlan(
            setpoint=24.0, recheck_after_seconds=None
        )
        assert "_ts0601_pulse_setpoint" not in trv.extra

        # A legacy in-flight state missing _ts0601_pulse_setpoint computes and caches it.
        trv.extra.clear()
        trv.extra["_ts0601_pulse_direction"] = "close"
        trv.extra["_ts0601_pulse_started_monotonic"] = 110.0
        trv.valve_position = 80.0
        host.clock.advance(10.0)
        backfilled = resolve_local_calibration_setpoint(host, ENTITY_ID, 24.0)
        assert backfilled == LocalCalibrationSetpointPlan(
            setpoint=14.0, recheck_after_seconds=60.0
        )
        assert trv.extra["_ts0601_pulse_setpoint"] == 14.0
