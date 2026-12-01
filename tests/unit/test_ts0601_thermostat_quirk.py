"""Unit tests for the TS0601_thermostat local calibration quirk."""

from __future__ import annotations

from unittest.mock import MagicMock

from homeassistant.components.climate.const import HVACAction
from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import State
import pytest

from custom_components.better_thermostat.model_fixes.TS0601_thermostat import (
    fix_local_calibration,
)
from custom_components.better_thermostat.trv import Trv
from custom_components.better_thermostat.utils.const import CalibrationMode
from tests.factories import ThermostatStandIn, trv_record

ENTITY_ID = "climate.ts0601_trv"
VALVE_ENTITY_ID = "sensor.ts0601_trv_position"


def _make_host(
    *,
    room_temperature: float | None = 22.0,
    heat_target_temperature: float = 21.5,
    hvac_action: HVACAction | None = HVACAction.IDLE,
    displayed_temperature: float | None = 22.5,
    last_calibration: float = -2.0,
    valve_position: float | None = 0.0,
    valve_position_entity: str | None = None,
    valve_state_value: str | None = None,
    trv_hvac_action: HVACAction | None = None,
    with_calibration_balance: bool = False,
    include_trv: bool = True,
) -> ThermostatStandIn:
    """Build a host stand-in with one TS0601_thermostat TRV."""
    host = ThermostatStandIn()
    host.device_name = "Test TS0601"
    host.room_temperature = room_temperature
    host.heat_target_temperature = heat_target_temperature
    host.hvac_action = hvac_action
    host.hass = MagicMock()
    host.hass.states.get.side_effect = lambda entity: (
        State(entity, valve_state_value)
        if entity == valve_position_entity and valve_state_value is not None
        else None
    )
    if not include_trv:
        host.real_trvs = dict[str, Trv]()
        return host

    trv = trv_record(entity_id=ENTITY_ID, last_calibration=last_calibration)
    trv.current_temperature = displayed_temperature
    trv.valve_position = valve_position
    trv.valve_position_entity = valve_position_entity
    trv.hvac_action = trv_hvac_action
    if with_calibration_balance:
        trv.calibration_balance = {
            "controller": CalibrationMode.HEATING_POWER_CALIBRATION,
            "valve_percent": 50.0,
            "apply_valve": False,
            "debug": {"source": "heating_power_calibration"},
        }
    host.real_trvs = {ENTITY_ID: trv}
    return host


class TestPassThroughGuards:
    """Candidate offsets pass through untouched when local sync lacks inputs."""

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


class TestValvePositionResolution:
    """Valve position falls back through entity state and TRV HVAC action."""

    def test_reads_live_valve_position_entity_when_cached_position_absent(self) -> None:
        """A live valve entity with positive opening triggers close snap."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=22.0,
            displayed_temperature=22.0,
            last_calibration=-2.0,
            valve_position=None,
            valve_position_entity=VALVE_ENTITY_ID,
            valve_state_value="25",
        )
        # raw = 22.0 - (-2.0) = 24.0; close snap target = 21.5 + 7.0 = 28.5 => +4.5
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(4.5)

    def test_unavailable_valve_entity_uses_trv_idle_fallback(self) -> None:
        """Unavailable valve entity with TRV IDLE resolves to steady closed hold."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=22.0,
            displayed_temperature=22.0,
            last_calibration=-2.0,
            valve_position=None,
            valve_position_entity=VALVE_ENTITY_ID,
            valve_state_value=STATE_UNAVAILABLE,
            trv_hvac_action=HVACAction.IDLE,
        )
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == -2.0

    def test_trv_heating_fallback_keeps_steady_open_calibration(self) -> None:
        """TRV HEATING action resolves fallback position to full open."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=22.0,
            room_temperature=21.0,
            displayed_temperature=21.0,
            last_calibration=-3.0,
            valve_position=None,
            trv_hvac_action=HVACAction.HEATING,
        )
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == -3.0

    def test_absent_valve_and_trv_action_falls_back_to_steady_state(self) -> None:
        """Unknown valve position settles in the steady branch without snap."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=23.0,
            displayed_temperature=22.0,
            last_calibration=-2.0,
            valve_position=None,
            trv_hvac_action=None,
        )
        # raw = 24.0; desired = max(23.0, 22.0) = 23.0 => 23.0 - 24.0 = -1.0
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(-1.0)


class TestIdleAndCoolingStates:
    """IDLE and COOLING close an open valve in one stroke then hold room sync."""

    @pytest.mark.parametrize("action", [HVACAction.IDLE, HVACAction.COOLING])
    def test_open_valve_issues_close_snap(self, action: HVACAction) -> None:
        """Positive valve position drives a single +7.0 K close snap."""
        host = _make_host(
            hvac_action=action,
            heat_target_temperature=21.5,
            room_temperature=21.6,
            displayed_temperature=21.6,
            last_calibration=-2.5,
            valve_position=20.0,
        )
        # raw = 24.1; snap target = 28.5 => 28.5 - 24.1 = 4.4
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(4.4)

    def test_active_close_snap_holds_when_already_at_snap_target(self) -> None:
        """Displayed temperature above +6.5 K holds the in-flight close offset."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=21.6,
            displayed_temperature=28.0,
            last_calibration=4.0,
            valve_position=15.0,
        )
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == 4.0

    def test_closed_valve_holds_within_deadband_on_warm_side(self) -> None:
        """Displayed temperature within 0.75 K above hold margin holds offset."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=21.6,
            displayed_temperature=22.4,
            last_calibration=-2.0,
            valve_position=0.0,
        )
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == -2.0

    def test_closed_valve_recomputes_when_displayed_drops_below_hold_margin(
        self,
    ) -> None:
        """Crossing below target + 0.5 K forces a fresh offset toward hold margin."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=21.0,
            displayed_temperature=21.8,
            last_calibration=-2.0,
            valve_position=0.0,
        )
        # raw = 23.8; desired = max(21.0, 22.0) = 22.0 => 22.0 - 23.8 = -1.8
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(-1.8)

    def test_closed_valve_recomputes_when_error_exceeds_deadband(self) -> None:
        """Room drift beyond 0.75 K updates the calibration offset."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=23.5,
            displayed_temperature=22.5,
            last_calibration=-2.0,
            valve_position=0.0,
        )
        # raw = 24.5; desired = 23.5 => 23.5 - 24.5 = -1.0
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(-1.0)

    def test_no_three_kelvin_cliff_around_target_minus_margin(self) -> None:
        """Steady closed valve moves smoothly past target - 0.1 without a cliff."""
        host_above = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=21.45,
            displayed_temperature=22.0,
            last_calibration=-2.0,
            valve_position=0.0,
        )
        host_below = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=21.35,
            displayed_temperature=22.0,
            last_calibration=-2.0,
            valve_position=0.0,
        )
        offset_above = fix_local_calibration(host_above, ENTITY_ID, -9.0)
        offset_below = fix_local_calibration(host_below, ENTITY_ID, -9.0)
        assert offset_above == -2.0
        assert offset_below == -2.0


class TestHeatingStates:
    """HEATING opens the valve in one stroke then keeps displayed synced."""

    def test_under_open_valve_issues_open_snap(self) -> None:
        """Valve opening below 80 percent drives a single -9.5 K open snap."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=21.0,
            displayed_temperature=21.0,
            last_calibration=-3.0,
            valve_position=35.0,
        )
        # raw = 24.0; open snap target = 21.5 - 9.5 = 12.0 => 12.0 - 24.0 = -12.0
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(-12.0)

    def test_active_open_snap_holds_when_displayed_below_snap_threshold(self) -> None:
        """Displayed temperature at or below target - 9.0 K holds open snap."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=21.0,
            displayed_temperature=12.5,
            last_calibration=-9.0,
            valve_position=60.0,
        )
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == -9.0

    def test_open_valve_holds_within_deadband_on_cold_side(self) -> None:
        """Valve at 80 percent or higher holds within 0.75 K deadband."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=20.9,
            displayed_temperature=20.7,
            last_calibration=-3.0,
            valve_position=80.0,
        )
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == -3.0

    def test_open_valve_recomputes_when_displayed_rises_past_hold_margin(self) -> None:
        """Displayed rising above target - 0.5 K forces a cool-side nudge."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=21.3,
            displayed_temperature=21.3,
            last_calibration=-3.0,
            valve_position=100.0,
        )
        # raw = 24.3; desired = min(21.3, 21.0) = 21.0 => 21.0 - 24.3 = -3.3
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(-3.3)

    def test_open_valve_recomputes_when_error_exceeds_deadband(self) -> None:
        """Room warming or cooling beyond 0.75 K updates the steady offset."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=22.0,
            room_temperature=19.5,
            displayed_temperature=20.8,
            last_calibration=-3.0,
            valve_position=100.0,
        )
        # raw = 23.8; desired = 19.5 => 19.5 - 23.8 = -4.3
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(-4.3)


class TestFallbackHvacActions:
    """OFF and unknown HVAC actions keep plain room sync with a deadband."""

    @pytest.mark.parametrize("action", [HVACAction.OFF, None])
    def test_holds_inside_deadband_for_non_active_actions(
        self, action: HVACAction | None
    ) -> None:
        """Displayed temperature within 0.75 K of room holds offset."""
        host = _make_host(
            hvac_action=action,
            room_temperature=21.0,
            displayed_temperature=21.5,
            last_calibration=-2.5,
        )
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == -2.5

    def test_recomputes_outside_deadband_for_off_action(self) -> None:
        """Displayed drift at or beyond 0.75 K syncs to room temperature."""
        host = _make_host(
            hvac_action=HVACAction.OFF,
            room_temperature=21.0,
            displayed_temperature=22.0,
            last_calibration=-2.5,
        )
        # raw = 24.5; desired = 21.0 => 21.0 - 24.5 = -3.5
        assert fix_local_calibration(host, ENTITY_ID, -9.0) == pytest.approx(-3.5)
