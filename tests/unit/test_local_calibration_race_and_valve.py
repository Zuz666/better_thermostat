"""Unit tests for calibration write race guards, valve snap tracking, and idle overheating gate."""

from __future__ import annotations

import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components.climate.const import HVACAction, HVACMode
from homeassistant.const import (
    EVENT_STATE_CHANGED,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    UnitOfTemperature,
)
from homeassistant.core import Event, EventStateChangedData, State
from homeassistant.exceptions import HomeAssistantError
import pytest

from custom_components.better_thermostat.calibration import calculate_calibration_local
from custom_components.better_thermostat.climate import (
    BetterThermostat,
    _crossed_valve_snap_boundary,
)
from custom_components.better_thermostat.core.clock import FakeClock
from custom_components.better_thermostat.core.decide import running_kernel_state
from custom_components.better_thermostat.core.recorder import FlightRecorder
from custom_components.better_thermostat.events.trv import trigger_trv_change
from custom_components.better_thermostat.model_fixes import default as default_quirk
from custom_components.better_thermostat.utils.const import (
    CONF_PROTECT_OVERHEATING,
    CalibrationMode,
    CalibrationOutput,
)
from custom_components.better_thermostat.utils.controlling import control_trv
from tests.factories import (
    DEFAULT_TRV_ID,
    ThermostatStandIn,
    make_bt,
    make_entity_registry,
    trv_record,
)

ENTITY_ID = "climate.trv"
VALVE_ENTITY_ID = "sensor.trv_position"
CALIBRATION_ENTITY_ID = "number.trv_local_temperature_calibration"

_CLIMATE = "custom_components.better_thermostat.climate"
_CONTROLLING = "custom_components.better_thermostat.utils.controlling"
_EVENTS_TRV = "custom_components.better_thermostat.events.trv"
_HELPERS = "custom_components.better_thermostat.utils.helpers"


def _close_coro(coro, **kwargs):
    """Close spawned coroutines to avoid unawaited coroutine warnings."""
    if asyncio.iscoroutine(coro):
        coro.close()
    return MagicMock()


class TestControlTrvCalibrationWriteGate:
    """In-flight write gate protection and float noise tolerance in control_trv."""

    def _controlling_host(self, *, last_calibration: float = -2.0) -> ThermostatStandIn:
        host = ThermostatStandIn()
        host.device_name = "Test BT"
        host.context = None
        host.hass = MagicMock()
        host.hass.config.units.temperature_unit = UnitOfTemperature.CELSIUS
        host.hass.states.get.return_value = State(
            ENTITY_ID, HVACMode.HEAT, {"temperature": 21.5, "current_temperature": 21.5}
        )
        host.hass.services.async_call = AsyncMock()
        host._temperature_lock = asyncio.Lock()
        host.attr_hvac_action = None
        host.bt_hvac_mode = HVACMode.HEAT
        host.bt_target_temperature_step = 0.5
        host.bt_min_temp = 5.0
        host.bt_max_temp = 30.0
        host.heat_target_temperature = 21.5
        host.cool_target_temperature = None
        host.room_temperature = 20.5
        host.room_temperature_filtered = 20.5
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
        host.task_manager = MagicMock(create_task=MagicMock(side_effect=_close_coro))
        host.clock = FakeClock()
        host.flight_recorder = FlightRecorder()
        host.calculate_heating_power = AsyncMock()
        host.kernel_state = running_kernel_state()

        trv = trv_record(
            entity_id=ENTITY_ID,
            hvac_mode=HVACMode.HEAT,
            hvac_modes=[HVACMode.OFF, HVACMode.HEAT],
            last_hvac_mode=HVACMode.HEAT,
            commanded_setpoint=21.5,
            current_temperature=21.5,
            calibration=CalibrationOutput.LOCAL_BASED,
            last_calibration=last_calibration,
            last_calibration_requested=last_calibration,
            calibration_received=True,
            calibration_write_generation=4,
            system_mode_received=True,
            target_temperature_received=True,
            min_temp=5.0,
            max_temp=30.0,
            min_local_calibration=-9.0,
            max_local_calibration=9.0,
            local_calibration_step=0.5,
            local_temperature_calibration_entity=CALIBRATION_ENTITY_ID,
            advanced={
                "calibration_mode": CalibrationMode.HEATING_POWER_CALIBRATION,
                "calibration": CalibrationOutput.LOCAL_BASED,
                "no_off_system_mode": False,
            },
        )
        host.real_trvs = {ENTITY_ID: trv}
        return host

    @pytest.mark.asyncio
    async def test_sets_write_gate_before_await_and_rolls_back_on_false_or_raise(
        self,
    ) -> None:
        """control_trv closes calibration_received before yielding and restores on failure."""
        host = self._controlling_host(last_calibration=-2.0)
        trv = host.real_trvs[ENTITY_ID]
        in_flight_flags: list[tuple[bool, int]] = []

        async def false_write(_host, _entity_id, _calibration_offset):
            in_flight_flags.append(
                (trv.calibration_received, trv.calibration_write_generation)
            )
            return False

        outbound = {
            "system_mode": HVACMode.HEAT,
            "temperature": 21.5,
            "local_temperature_calibration": -1.0,
        }

        with (
            patch(f"{_HELPERS}.er.async_get", return_value=make_entity_registry()),
            patch(f"{_CONTROLLING}.convert_outbound_states", return_value=outbound),
            patch(
                f"{_CONTROLLING}.get_calibration_offset",
                autospec=True,
                return_value=-2.0,
            ),
            patch(f"{_CONTROLLING}.write_hvac_mode", autospec=True, return_value=True),
            patch(f"{_CONTROLLING}.set_temperature", autospec=True, return_value=True),
            patch(
                f"{_CONTROLLING}.set_calibration_offset",
                autospec=True,
                side_effect=false_write,
            ),
            patch(f"{_CONTROLLING}.control_cooler", AsyncMock()),
        ):
            await control_trv(host, ENTITY_ID)

        assert in_flight_flags == [(False, 5)]
        assert trv.calibration_received is True
        assert trv.calibration_write_generation == 4
        host.task_manager.create_task.assert_not_called()

        host_raise = self._controlling_host(last_calibration=-2.0)
        trv_raise = host_raise.real_trvs[ENTITY_ID]
        with (
            patch(f"{_HELPERS}.er.async_get", return_value=make_entity_registry()),
            patch(f"{_CONTROLLING}.convert_outbound_states", return_value=outbound),
            patch(
                f"{_CONTROLLING}.get_calibration_offset",
                autospec=True,
                return_value=-2.0,
            ),
            patch(f"{_CONTROLLING}.write_hvac_mode", autospec=True, return_value=True),
            patch(f"{_CONTROLLING}.set_temperature", autospec=True, return_value=True),
            patch(
                f"{_CONTROLLING}.set_calibration_offset",
                autospec=True,
                side_effect=HomeAssistantError("boom"),
            ),
            patch(f"{_CONTROLLING}.control_cooler", AsyncMock()),
            pytest.raises(HomeAssistantError),
        ):
            await control_trv(host_raise, ENTITY_ID)

        assert trv_raise.calibration_received is True
        assert trv_raise.calibration_write_generation == 4

    @pytest.mark.asyncio
    async def test_float_noise_within_tolerance_skips_duplicate_offset_write(
        self,
    ) -> None:
        """Float representation noise on step multiples does not re-write calibration."""
        host = self._controlling_host(last_calibration=0.6)
        trv = host.real_trvs[ENTITY_ID]
        trv.local_calibration_step = 0.1
        outbound = {
            "system_mode": HVACMode.HEAT,
            "temperature": 21.5,
            "local_temperature_calibration": 0.6000000000000001,
        }

        with (
            patch(f"{_HELPERS}.er.async_get", return_value=make_entity_registry()),
            patch(f"{_CONTROLLING}.convert_outbound_states", return_value=outbound),
            patch(
                f"{_CONTROLLING}.get_calibration_offset",
                autospec=True,
                return_value=0.6,
            ) as get_cal,
            patch(f"{_CONTROLLING}.write_hvac_mode", autospec=True, return_value=True),
            patch(f"{_CONTROLLING}.set_temperature", autospec=True, return_value=True),
            patch(
                f"{_CONTROLLING}.set_calibration_offset",
                autospec=True,
                return_value=True,
            ) as set_offset,
            patch(f"{_CONTROLLING}.control_cooler", AsyncMock()),
        ):
            await control_trv(host, ENTITY_ID)

        get_cal.assert_awaited()
        set_offset.assert_not_awaited()


class TestSplitCalibrationConfirmInTrvEvents:
    """Split-entity confirmation preserves in-flight calibration until matched."""

    def _event_host(
        self,
        *,
        calibration_entity: str | None = CALIBRATION_ENTITY_ID,
        reported_calibration: str = "-2.0",
        calibration_state_value: str | None = "-2.0",
    ) -> tuple[ThermostatStandIn, Event[EventStateChangedData]]:
        host = ThermostatStandIn()
        host.device_name = "Test BT"
        host.model = None
        host.hass = MagicMock()
        host.hass.config.units.temperature_unit = UnitOfTemperature.CELSIUS
        host.bt_hvac_mode = HVACMode.HEAT
        host.map_on_hvac_mode = HVACMode.HEAT
        host.heat_target_temperature = 21.5
        host.cool_target_temperature = None
        host.bt_min_temp = 5.0
        host.bt_max_temp = 30.0
        host.cool_min_temperature = None
        host.cool_max_temperature = None
        host.bt_target_temperature_step = 0.5
        host.tolerance = 0.3
        host.ignore_states = False
        host.bt_update_lock = False
        host.startup_running = False
        host.cooler_entity_id = None
        host.all_trvs = None
        host.clock = FakeClock()
        host.task_manager = MagicMock(create_task=MagicMock(side_effect=_close_coro))
        host.control_queue_task = MagicMock()
        host.async_write_ha_state = MagicMock()
        host.context = MagicMock()
        host.kernel_state = running_kernel_state()

        old_state = State(
            ENTITY_ID, HVACMode.HEAT, {"current_temperature": 22.0, "temperature": 21.5}
        )
        new_state = State(
            ENTITY_ID, HVACMode.HEAT, {"current_temperature": 28.5, "temperature": 21.5}
        )
        cal_state = (
            State(calibration_entity, calibration_state_value, {"step": 0.5})
            if calibration_entity is not None and calibration_state_value is not None
            else None
        )
        host.hass.states.get.side_effect = lambda eid: (
            new_state
            if eid == ENTITY_ID
            else cal_state
            if eid == calibration_entity
            else None
        )

        trv = trv_record(
            entity_id=ENTITY_ID,
            hvac_mode=HVACMode.HEAT,
            hvac_modes=[HVACMode.OFF, HVACMode.HEAT],
            last_hvac_mode=HVACMode.HEAT,
            commanded_setpoint=21.5,
            current_temperature=22.0,
            last_calibration=4.5,
            calibration_received=False,
            system_mode_received=True,
            target_temperature_received=True,
            local_calibration_step=0.5,
            local_temperature_calibration_entity=calibration_entity,
            calibration=CalibrationOutput.LOCAL_BASED,
            advanced={"calibration": CalibrationOutput.LOCAL_BASED},
        )
        host.real_trvs = {ENTITY_ID: trv}

        event: Event[EventStateChangedData] = Event(
            EVENT_STATE_CHANGED,
            EventStateChangedData(
                entity_id=ENTITY_ID, old_state=old_state, new_state=new_state
            ),
        )
        return host, event

    @pytest.mark.asyncio
    async def test_stale_split_calibration_entity_keeps_gate_closed(self) -> None:
        """Stale live calibration entity does not overwrite last_calibration or release gate."""
        host, event = self._event_host(calibration_state_value="-2.0")
        with (
            patch(
                f"{_EVENTS_TRV}.get_calibration_offset",
                autospec=True,
                return_value=-2.0,
            ),
            patch(f"{_EVENTS_TRV}.request_control_cycle") as request_cycle,
        ):
            await trigger_trv_change(host, event)

        trv = host.real_trvs[ENTITY_ID]
        assert trv.calibration_received is False
        assert trv.last_calibration == 4.5
        request_cycle.assert_not_called()

    @pytest.mark.asyncio
    async def test_matching_split_calibration_entity_confirms_gate(self) -> None:
        """Live calibration entity matching commanded offset opens the write gate."""
        host, event = self._event_host(calibration_state_value="4.5")
        with (
            patch(
                f"{_EVENTS_TRV}.get_calibration_offset", autospec=True, return_value=4.5
            ),
            patch(f"{_EVENTS_TRV}.request_control_cycle"),
        ):
            await trigger_trv_change(host, event)

        trv = host.real_trvs[ENTITY_ID]
        assert trv.calibration_received is True
        assert trv.last_calibration == 4.5

    @pytest.mark.asyncio
    async def test_unavailable_split_calibration_entity_preserves_command(self) -> None:
        """Unavailable split calibration entity does not confirm a pending command."""
        host, event = self._event_host(calibration_state_value=STATE_UNAVAILABLE)
        with (
            patch(
                f"{_EVENTS_TRV}.get_calibration_offset", autospec=True, return_value=0.0
            ),
            patch(f"{_EVENTS_TRV}.request_control_cycle"),
        ):
            await trigger_trv_change(host, event)

        trv = host.real_trvs[ENTITY_ID]
        assert trv.calibration_received is False
        assert trv.last_calibration == 4.5

    @pytest.mark.asyncio
    async def test_attribute_based_trv_keeps_legacy_confirmation_path(self) -> None:
        """TRVs without a split calibration entity confirm and adopt reported offset."""
        host, event = self._event_host(calibration_entity=None)
        with (
            patch(
                f"{_EVENTS_TRV}.get_calibration_offset", autospec=True, return_value=4.0
            ),
            patch(f"{_EVENTS_TRV}.request_control_cycle"),
        ):
            await trigger_trv_change(host, event)

        trv = host.real_trvs[ENTITY_ID]
        assert trv.calibration_received is True
        assert trv.last_calibration == 4.0

    @pytest.mark.asyncio
    async def test_in_flight_write_with_ignore_trv_states_blocks_premature_confirmation(
        self,
    ) -> None:
        """In-flight write suppression prevents stale calibration confirmation mid-call."""
        host, event = self._event_host(calibration_state_value="-2.0")
        trv = host.real_trvs[ENTITY_ID]
        trv.ignore_trv_states = True
        trv.last_calibration = -2.0
        with (
            patch(
                f"{_EVENTS_TRV}.get_calibration_offset",
                autospec=True,
                return_value=-2.0,
            ),
            patch(f"{_EVENTS_TRV}.request_control_cycle") as request_cycle,
        ):
            await trigger_trv_change(host, event)

        assert trv.calibration_received is False
        assert trv.last_calibration == -2.0
        request_cycle.assert_not_called()


class TestOverheatingProtectionValveIdleGate:
    """protect_overheating skips inflation once the valve reports closed (0 percent)."""

    @pytest.mark.parametrize(
        ("valve_position", "expected_offset"), [(0.0, 0.0), (50.0, 12.0), (None, 12.0)]
    )
    def test_idle_overheating_term_gated_by_reported_valve_position(
        self, valve_position: float | None, expected_offset: float
    ) -> None:
        """Reported 0 percent valve skips overheating term; open or unknown applies it."""
        bt = make_bt(
            hvac_action=HVACAction.IDLE,
            room_temperature=23.0,
            heat_target_temperature=21.0,
            tolerance=0.5,
        )
        bt.calibration_mode = CalibrationMode.HEATING_POWER_CALIBRATION
        trv = bt.real_trvs[DEFAULT_TRV_ID]
        trv.current_temperature = 23.0
        trv.last_calibration = 0.0
        trv.local_calibration_step = 0.5
        trv.calibration = CalibrationOutput.LOCAL_BASED
        trv.valve_position = valve_position
        trv.model_quirks = default_quirk._MODEL_QUIRKS
        trv.advanced = {
            "calibration_mode": CalibrationMode.HEATING_POWER_CALIBRATION,
            "calibration": CalibrationOutput.LOCAL_BASED,
            CONF_PROTECT_OVERHEATING: True,
        }

        result = calculate_calibration_local(bt, DEFAULT_TRV_ID)
        assert result == pytest.approx(expected_offset)


class TestClimateReadonlyValveTracking:
    """Startup seeding, listener subscription, and snap boundary triggers."""

    @pytest.mark.parametrize(
        ("old_position", "new_position", "expected"),
        [
            (None, 0.0, True),
            (100.0, 0.0, True),
            (0.0, 5.0, True),
            (20.0, 50.0, False),
            (50.0, 80.0, True),
            (80.0, 90.0, False),
            (85.0, 70.0, True),
            (0.0, 0.0, False),
            (80.0, 80.0, False),
        ],
    )
    def test_crossed_valve_snap_boundary(
        self, old_position: float | None, new_position: float, expected: bool
    ) -> None:
        """Boundary crossing fires only at 0 percent and 80 percent endpoints."""
        assert _crossed_valve_snap_boundary(old_position, new_position) is expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("valve_state", "expected"), [("35", 35.0), (STATE_UNAVAILABLE, None)]
    )
    async def test_initialize_trvs_seeds_readonly_valve_entity(
        self, valve_state: str, expected: float | None
    ) -> None:
        """Startup seeds trv.valve_position from live read-only valve entity."""
        bt = ThermostatStandIn()
        bt.device_name = "Test BT"
        bt.hass = MagicMock()
        bt.hass.config.units.temperature_unit = UnitOfTemperature.CELSIUS
        bt.bt_hvac_mode = HVACMode.HEAT
        bt.bt_min_temp = 5.0
        bt.bt_max_temp = 30.0
        bt.bt_target_temperature_step = None
        bt._configured_temperature_step = None
        bt.configured_min_temperature = None
        bt.configured_max_temperature = None
        bt.available = True
        bt.cooler_entity_id = None
        bt.all_entities = dict[str, None]()
        bt.heat_target_temperature = 21.0
        bt.cool_target_temperature = None
        trv = trv_record(entity_id=ENTITY_ID, calibration=CalibrationOutput.LOCAL_BASED)
        trv.valve_position_entity = VALVE_ENTITY_ID
        trv.valve_position_writable = False
        bt.real_trvs = {ENTITY_ID: trv}

        trv_state = State(ENTITY_ID, HVACMode.HEAT, {"current_temperature": 21.0})
        valve_obj = State(VALVE_ENTITY_ID, valve_state)
        bt.hass.states.get.side_effect = lambda eid: (
            valve_obj if eid == VALVE_ENTITY_ID else trv_state
        )

        with (
            patch(f"{_CLIMATE}.init", autospec=True, return_value=None),
            patch(f"{_CLIMATE}.initial_tweak", autospec=True, return_value=None),
            patch(f"{_CLIMATE}.control_trv", AsyncMock(return_value=True)),
        ):
            await BetterThermostat._initialize_trvs(bt)

        assert trv.valve_position == expected

    @pytest.mark.asyncio
    async def test_finalize_startup_and_late_trv_subscribe_deduplicated_readonly_valves(
        self,
    ) -> None:
        """Startup and late TRV arrival subscribe read-only LOCAL_BASED valve entities."""
        bt = ThermostatStandIn()
        bt.device_name = "Test BT"
        bt.is_removed = False
        bt.in_maintenance = False
        bt.kernel_state = running_kernel_state()
        bt.clock = FakeClock(
            now_value=datetime.fromisoformat("2026-01-01T12:00:00+00:00"),
            monotonic_value=1000.0,
        )
        bt._degraded_grace_until = None
        bt.bt_hvac_mode = HVACMode.HEAT
        bt.entity_ids = ["climate.trv1", "climate.trv2", "climate.trv3"]
        bt.all_trvs = None
        bt.all_entities = dict[str, None]()
        bt.sensor_entity_id = "sensor.room"
        bt.humidity_sensor_entity_id = None
        bt.window_sensor_entity_id = None
        bt.door_sensor_entity_id = None
        bt.cooler_entity_id = None
        bt.outdoor_sensor_entity_id = None
        bt.heat_target_temperature = 21.0
        bt.cool_target_temperature = None
        bt._async_unsub_state_changed = None
        bt._trvs_initializing = set()
        bt._trigger_time = AsyncMock()
        bt._trigger_check_weather = AsyncMock()
        bt._startup_control_trvs = AsyncMock()
        bt._initialize_arrived_trvs = AsyncMock()
        bt._hand_over_room_sensor_state = AsyncMock()
        bt._hand_over_humidity_state = AsyncMock()
        bt._hand_over_contact_states = AsyncMock()
        bt._collect_trv_states = MagicMock(return_value=[])
        bt._resolve_temperature_range = MagicMock()
        bt._bound_target_to_range = MagicMock(side_effect=lambda v: v)
        bt.async_update_ha_state = AsyncMock()
        bt.hass = MagicMock()

        trv1 = trv_record(
            entity_id="climate.trv1", calibration=CalibrationOutput.LOCAL_BASED
        )
        trv1.valve_position_entity = "sensor.trv1_position"
        trv1.valve_position_writable = False

        # Writable or non-LOCAL_BASED valve entities are excluded.
        trv2 = trv_record(
            entity_id="climate.trv2", calibration=CalibrationOutput.TARGET_TEMP_BASED
        )
        trv2.valve_position_entity = "sensor.trv2_position"
        trv2.valve_position_writable = False

        trv3 = trv_record(
            entity_id="climate.trv3", calibration=CalibrationOutput.LOCAL_BASED
        )
        trv3.valve_position_entity = None
        trv3.valve_position_writable = False
        trv3.awaiting_initialization = True

        bt.real_trvs = {
            "climate.trv1": trv1,
            "climate.trv2": trv2,
            "climate.trv3": trv3,
        }

        track_state = MagicMock()
        with (
            patch(f"{_CLIMATE}.await_critical_entities", AsyncMock()),
            patch(f"{_CLIMATE}.check_critical_entities", AsyncMock()),
            patch(f"{_CLIMATE}.await_optional_sensors", AsyncMock()),
            patch(f"{_CLIMATE}.check_and_update_degraded_mode", AsyncMock()),
            patch(f"{_CLIMATE}.find_battery_entity", AsyncMock(return_value=None)),
            patch(f"{_CLIMATE}.request_control_cycle", MagicMock()),
            patch(f"{_CLIMATE}.dual_role_entity_id", MagicMock(return_value=None)),
            patch(f"{_CLIMATE}.async_track_time_interval", MagicMock()),
            patch(f"{_CLIMATE}.async_track_state_change_event", track_state),
            patch(f"{_CLIMATE}.async_track_time_change", MagicMock()),
            patch(f"{_CLIMATE}.asyncio.sleep", AsyncMock()),
        ):
            await BetterThermostat._finalize_startup(bt)

        assert [list(call.args[1]) for call in track_state.call_args_list] == [
            ["sensor.room"],
            ["climate.trv1", "climate.trv2", "climate.trv3"],
            ["sensor.trv1_position"],
        ]

        # Late arrival discovers sensor.trv3_position and skips already tracked sensor.trv1_position.
        track_state.reset_mock()

        async def discover_late(entity_ids):
            assert entity_ids == ["climate.trv3"]
            trv3.valve_position_entity = "sensor.trv3_position"
            return set()

        bt._initialize_trvs = AsyncMock(side_effect=discover_late)
        with (
            patch(f"{_CLIMATE}.is_trv_available", return_value=True),
            patch(f"{_CLIMATE}.async_track_state_change_event", track_state),
            patch(f"{_CLIMATE}.request_control_cycle", MagicMock()),
        ):
            await BetterThermostat._initialize_arrived_trvs(bt)

        assert [list(call.args[1]) for call in track_state.call_args_list] == [
            ["sensor.trv3_position"]
        ]

    def test_trigger_valve_position_change_caches_and_requests_cycle_on_boundary(
        self,
    ) -> None:
        """Read-only valve handler ignores noise and requests cycles at snap boundaries."""
        bt = ThermostatStandIn()
        bt.device_name = "Test BT"
        trv_local = trv_record(
            entity_id="climate.local_trv", calibration=CalibrationOutput.LOCAL_BASED
        )
        trv_local.valve_position_entity = VALVE_ENTITY_ID
        trv_local.valve_position = 20.0

        trv_other = trv_record(
            entity_id="climate.other_trv", calibration=CalibrationOutput.LOCAL_BASED
        )
        trv_other.valve_position_entity = "sensor.other_position"
        trv_other.valve_position = 10.0

        trv_setpoint = trv_record(
            entity_id="climate.setpoint_trv",
            calibration=CalibrationOutput.TARGET_TEMP_BASED,
        )
        trv_setpoint.valve_position_entity = VALVE_ENTITY_ID
        trv_setpoint.valve_position = 100.0

        bt.real_trvs = {
            "climate.other_trv": trv_other,
            "climate.local_trv": trv_local,
            "climate.setpoint_trv": trv_setpoint,
        }

        with patch(f"{_CLIMATE}.request_control_cycle") as request_cycle:
            # Missing entity_id / unavailable / unparseable do not update cache.
            missing_entity_event = MagicMock()
            missing_entity_event.data = {"new_state": State(VALVE_ENTITY_ID, "50")}
            BetterThermostat._trigger_valve_position_change(bt, missing_entity_event)
            BetterThermostat._trigger_valve_position_change(
                bt,
                Event(
                    EVENT_STATE_CHANGED,
                    EventStateChangedData(
                        entity_id=VALVE_ENTITY_ID,
                        old_state=None,
                        new_state=State(VALVE_ENTITY_ID, STATE_UNKNOWN),
                    ),
                ),
            )
            BetterThermostat._trigger_valve_position_change(
                bt,
                Event(
                    EVENT_STATE_CHANGED,
                    EventStateChangedData(
                        entity_id=VALVE_ENTITY_ID,
                        old_state=None,
                        new_state=State(VALVE_ENTITY_ID, "not_a_number"),
                    ),
                ),
            )
            assert trv_local.valve_position == 20.0
            request_cycle.assert_not_called()

            # Intermediate update updates cache without requesting cycle.
            BetterThermostat._trigger_valve_position_change(
                bt,
                Event(
                    EVENT_STATE_CHANGED,
                    EventStateChangedData(
                        entity_id=VALVE_ENTITY_ID,
                        old_state=None,
                        new_state=State(VALVE_ENTITY_ID, "50"),
                    ),
                ),
            )
            assert trv_local.valve_position == 50.0
            assert trv_setpoint.valve_position == 50.0
            assert trv_other.valve_position == 10.0
            request_cycle.assert_not_called()

            # Crossing 0 percent requests cycle unless TRV is released.
            bt.released_trvs = {"climate.local_trv"}
            BetterThermostat._trigger_valve_position_change(
                bt,
                Event(
                    EVENT_STATE_CHANGED,
                    EventStateChangedData(
                        entity_id=VALVE_ENTITY_ID,
                        old_state=None,
                        new_state=State(VALVE_ENTITY_ID, "0"),
                    ),
                ),
            )
            assert trv_local.valve_position == 0.0
            request_cycle.assert_not_called()

            bt.released_trvs = set()
            BetterThermostat._trigger_valve_position_change(
                bt,
                Event(
                    EVENT_STATE_CHANGED,
                    EventStateChangedData(
                        entity_id=VALVE_ENTITY_ID,
                        old_state=None,
                        new_state=State(VALVE_ENTITY_ID, "85"),
                    ),
                ),
            )
            assert trv_local.valve_position == 85.0
            request_cycle.assert_called_once_with(bt)
