"""Unit tests for the TV01-ZB alias and TV02-Zigbee calibration quirk."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components.climate.const import HVACAction, HVACMode
from homeassistant.const import UnitOfTemperature
from homeassistant.core import State
import pytest

from custom_components.better_thermostat.calibration import calculate_calibration_local
from custom_components.better_thermostat.core.decide import running_kernel_state
from custom_components.better_thermostat.core.fsm.control_mode import (
    ControlMode,
    ControlModeState,
)
from custom_components.better_thermostat.model_fixes.local_calibration import (
    resolve_trv_target_temperature,
)
from custom_components.better_thermostat.model_fixes.model_quirks import (
    get_model_quirks_name,
    load_model_quirks,
)
from custom_components.better_thermostat.trv import Trv
from custom_components.better_thermostat.utils.const import (
    CONF_PROTECT_OVERHEATING,
    CalibrationMode,
    CalibrationOutput,
)
from tests.factories import DEFAULT_TRV_ID, ThermostatStandIn, make_bt, trv_record

TV02 = import_module("custom_components.better_thermostat.model_fixes.TV02-Zigbee")

ENTITY_ID = "climate.tv01_zb_trv"


def _make_host(
    *,
    room_temperature: float | None = 22.0,
    heat_target_temperature: float = 21.5,
    hvac_action: HVACAction | None = HVACAction.IDLE,
    displayed_temperature: float | None = 22.0,
    last_calibration: float = -2.0,
    target_temp_step: float = 0.5,
    with_calibration_balance: bool = False,
    include_trv: bool = True,
    model: str = "TV01-ZB",
) -> ThermostatStandIn:
    """Build a host stand-in with one TV01-ZB / TV02-Zigbee TRV."""
    host = ThermostatStandIn()
    host.device_name = "Test TV01"
    host.context = None
    host.room_temperature = room_temperature
    host.heat_target_temperature = heat_target_temperature
    host.hvac_action = hvac_action
    host.kernel_state = running_kernel_state()
    host.hass = MagicMock()
    host.hass.config.units.temperature_unit = UnitOfTemperature.CELSIUS
    host.hass.services.async_call = AsyncMock()
    if not include_trv:
        host.real_trvs = dict[str, Trv]()
        return host

    trv = trv_record(
        entity_id=ENTITY_ID,
        last_calibration=last_calibration,
        target_temp_step=target_temp_step,
    )
    trv.model = model
    trv.current_temperature = displayed_temperature
    if with_calibration_balance:
        trv.calibration_balance = {
            "controller": CalibrationMode.HEATING_POWER_CALIBRATION,
            "valve_percent": 50.0,
            "apply_valve": False,
            "debug": {"source": "heating_power_calibration"},
        }
    host.real_trvs = {ENTITY_ID: trv}
    return host


class TestTv01AliasAndPresetOverrides:
    """TV01-ZB resolves to TV02-Zigbee and drives the manual preset on writes."""

    def test_tv01_zb_maps_to_tv02_zigbee_quirk_name(self) -> None:
        """TV01-ZB resolves to the TV02-Zigbee quirk module name."""
        assert get_model_quirks_name("TV01-ZB") == "TV02-Zigbee"

    @pytest.mark.asyncio
    async def test_load_model_quirks_resolves_tv01_zb_alias(self) -> None:
        """Loading quirks for TV01-ZB returns the TV02-Zigbee quirk module."""
        host = _make_host()
        with patch(
            "custom_components.better_thermostat.model_fixes.model_quirks.async_import_module",
            side_effect=lambda _hass, path: import_module(path),
        ):
            quirks = await load_model_quirks(host, "TV01-ZB", ENTITY_ID)
        assert quirks is TV02

    @pytest.mark.asyncio
    async def test_override_set_hvac_mode_sends_manual_preset_for_tv01_zb(self) -> None:
        """Setting heat mode on TV01-ZB selects the manual preset."""
        host = _make_host(model="TV01-ZB")
        result = await TV02.override_set_hvac_mode(host, ENTITY_ID, HVACMode.HEAT)
        assert result is True
        assert [
            call.args[:3] for call in host.hass.services.async_call.await_args_list
        ] == [
            (
                "climate",
                "set_hvac_mode",
                {"entity_id": ENTITY_ID, "hvac_mode": HVACMode.HEAT},
            ),
            (
                "climate",
                "set_preset_mode",
                {"entity_id": ENTITY_ID, "preset_mode": "manual"},
            ),
        ]

    @pytest.mark.asyncio
    async def test_override_set_hvac_mode_skips_manual_preset_when_off(self) -> None:
        """Setting OFF mode omits the manual preset write."""
        host = _make_host(model="TV01-ZB")
        result = await TV02.override_set_hvac_mode(host, ENTITY_ID, HVACMode.OFF)
        assert result is True
        host.hass.services.async_call.assert_awaited_once_with(
            "climate",
            "set_hvac_mode",
            {"entity_id": ENTITY_ID, "hvac_mode": HVACMode.OFF},
            blocking=True,
            context=None,
        )

    @pytest.mark.asyncio
    async def test_override_set_temperature_sends_manual_preset_for_tv01_zb(
        self,
    ) -> None:
        """Setting temperature on TV01-ZB selects manual before writing setpoint."""
        host = _make_host(model="TV01-ZB")
        result = await TV02.override_set_temperature(host, ENTITY_ID, 21.5)
        assert result is True
        assert [
            call.args[:3] for call in host.hass.services.async_call.await_args_list
        ] == [
            (
                "climate",
                "set_preset_mode",
                {"entity_id": ENTITY_ID, "preset_mode": "manual"},
            ),
            (
                "climate",
                "set_temperature",
                {"entity_id": ENTITY_ID, "temperature": 21.5},
            ),
        ]


class TestTv02FixLocalCalibrationGuards:
    """Missing state or controller balance returns the candidate offset unchanged."""

    def test_missing_room_temperature_returns_candidate_offset(self) -> None:
        """Missing room temperature returns the candidate offset."""
        host = _make_host(room_temperature=None)
        assert TV02.fix_local_calibration(host, ENTITY_ID, -1.7) == -1.7

    def test_missing_trv_returns_candidate_offset(self) -> None:
        """Missing TRV record returns the candidate offset."""
        host = _make_host(include_trv=False)
        assert TV02.fix_local_calibration(host, ENTITY_ID, -1.7) == -1.7

    def test_missing_trv_current_temperature_returns_candidate_offset(self) -> None:
        """Missing TRV current temperature returns the candidate offset."""
        host = _make_host(displayed_temperature=None)
        assert TV02.fix_local_calibration(host, ENTITY_ID, -1.7) == -1.7

    def test_calibration_balance_passes_through_candidate_offset(self) -> None:
        """Controller-backed TRVs keep the candidate calibration offset."""
        host = _make_host(with_calibration_balance=True)
        assert TV02.fix_local_calibration(host, ENTITY_ID, -3.2) == -3.2


class TestTv02FixLocalCalibrationDeadband:
    """Side-safe true-temperature sync absorbs 0.1 K sensor jitter."""

    @pytest.mark.parametrize("action", [HVACAction.IDLE, HVACAction.COOLING])
    def test_idle_and_cooling_hold_inside_deadband_on_safe_side(
        self, action: HVACAction
    ) -> None:
        """Safe warm-side offset delta below 0.3 K holds last calibration."""
        host = _make_host(
            hvac_action=action,
            heat_target_temperature=21.5,
            room_temperature=21.6,
            displayed_temperature=21.8,
            last_calibration=-2.0,
        )
        # raw = 23.75; desired = 21.8 => -1.95 (delta 0.05 < 0.3)
        host.real_trvs[ENTITY_ID].current_temperature = 21.75
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == -2.0

    def test_idle_recomputes_when_displayed_drops_below_safe_margin(self) -> None:
        """Displayed below target + 0.2 K updates even for a small offset delta."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=21.5,
            displayed_temperature=21.6,
            last_calibration=-2.0,
        )
        # raw = 23.6; desired = max(21.5, 21.8) = 21.8 => -1.8 (delta 0.2 < 0.3)
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == pytest.approx(-1.8)

    def test_idle_recomputes_when_delta_reaches_deadband(self) -> None:
        """Room warming by at least 0.3 K updates the steady offset."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.5,
            room_temperature=22.4,
            displayed_temperature=21.8,
            last_calibration=-2.0,
        )
        # raw = 23.8; desired = 22.4 => 22.4 - 23.8 = -1.4
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == pytest.approx(-1.4)

    def test_heating_holds_inside_deadband_on_safe_side(self) -> None:
        """Safe cold-side offset delta below 0.3 K holds last calibration."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=21.0,
            displayed_temperature=21.2,
            last_calibration=-2.5,
        )
        # raw = 23.7; desired = 21.0 => -2.7 (delta 0.2 < 0.3); displayed <= 21.3
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == -2.5

    def test_heating_recomputes_when_displayed_rises_past_safe_margin(self) -> None:
        """Displayed above target - 0.2 K updates even for a small offset delta."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=21.2,
            displayed_temperature=21.4,
            last_calibration=-2.5,
        )
        # raw = 23.9; desired = min(21.2, 21.2) = 21.2 => -2.7
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == pytest.approx(-2.7)

    def test_heating_recomputes_when_delta_reaches_deadband(self) -> None:
        """Room dropping by at least 0.3 K updates the steady offset."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=20.0,
            displayed_temperature=21.2,
            last_calibration=-2.5,
        )
        # raw = 23.7; desired = 20.0 => -3.7
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == pytest.approx(-3.7)

    @pytest.mark.parametrize("action", [HVACAction.OFF, None])
    def test_fallback_action_holds_inside_deadband(
        self, action: HVACAction | None
    ) -> None:
        """Non-active HVAC action holds offset when delta stays below 0.3 K."""
        host = _make_host(
            hvac_action=action,
            room_temperature=21.2,
            displayed_temperature=21.0,
            last_calibration=-2.0,
        )
        # raw = 23.0; desired = 21.2 => -1.8 (delta 0.2 < 0.3)
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == -2.0

    def test_fallback_action_recomputes_outside_deadband(self) -> None:
        """Non-active HVAC action recomputes when delta reaches 0.3 K."""
        host = _make_host(
            hvac_action=HVACAction.OFF,
            room_temperature=21.5,
            displayed_temperature=21.0,
            last_calibration=-2.0,
        )
        # raw = 23.0; desired = 21.5 => -1.5 (delta 0.5 >= 0.3)
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == pytest.approx(-1.5)


class TestTv02QuantizationOverheatingAndFallback:
    """Target quantization, overheating integration, and sensor fallback sync."""

    def test_target_temperature_quantizes_to_trv_half_degree_step(self) -> None:
        """Idle margin builds on the TRV setpoint quantized to its 0.5 degree step."""
        host = _make_host(
            hvac_action=HVACAction.IDLE,
            heat_target_temperature=21.2,
            room_temperature=21.1,
            displayed_temperature=21.0,
            last_calibration=-2.0,
            target_temp_step=0.5,
        )
        trv = host.real_trvs[ENTITY_ID]
        assert resolve_trv_target_temperature(host, trv) == pytest.approx(21.0)
        # raw = 23.0; desired = max(21.1, 21.0 + 0.3) = 21.3 => -1.7
        assert TV02.fix_local_calibration(host, ENTITY_ID, -2.0) == pytest.approx(-1.7)

    def test_protect_overheating_idle_remains_steady_across_cycles(self) -> None:
        """Overheating protection under IDLE keeps steady TV02 display calibration."""
        bt = make_bt(
            hvac_action=HVACAction.IDLE,
            room_temperature=22.0,
            heat_target_temperature=21.0,
            tolerance=0.5,
        )
        trv = bt.real_trvs[DEFAULT_TRV_ID]
        trv.model = "TV01-ZB"
        trv.model_quirks = TV02._MODEL_QUIRKS
        trv.calibration = CalibrationOutput.LOCAL_BASED
        trv.local_calibration_step = 0.1
        trv.target_temp_step = 0.5
        trv.current_temperature = 23.0
        trv.last_calibration = 0.0
        trv.valve_position = 50.0
        trv.advanced = {
            "calibration_mode": CalibrationMode.HEATING_POWER_CALIBRATION,
            "calibration": CalibrationOutput.LOCAL_BASED,
            CONF_PROTECT_OVERHEATING: True,
        }

        first_offset = calculate_calibration_local(bt, DEFAULT_TRV_ID)
        assert first_offset == pytest.approx(-1.0)

        trv.current_temperature = 22.0
        trv.last_calibration = first_offset
        second_offset = calculate_calibration_local(bt, DEFAULT_TRV_ID)
        assert second_offset == pytest.approx(-1.0)

    def test_sensor_fallback_syncs_to_live_trv_average_not_stale_room_sensor(
        self,
    ) -> None:
        """Under SENSOR_FALLBACK the quirk syncs against live TRV temperatures."""
        host = _make_host(
            hvac_action=HVACAction.HEATING,
            heat_target_temperature=21.5,
            room_temperature=18.0,
            displayed_temperature=22.0,
            last_calibration=0.0,
        )
        host.kernel_state = replace(
            host.kernel_state,
            control_mode=ControlModeState(mode=ControlMode.SENSOR_FALLBACK),
        )
        host.hass.states.get.return_value = State(
            ENTITY_ID, HVACMode.HEAT, {"current_temperature": 22.0}
        )
        # Effective room temperature is 22.0; desired = min(22.0, 21.2) = 21.2 => -0.8
        assert TV02.fix_local_calibration(host, ENTITY_ID, -5.0) == pytest.approx(-0.8)
