"""Integration tests for TS0601_thermostat and TV01-ZB local calibration quirks."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

from homeassistant.components.climate import HVACMode
from homeassistant.core import Context
from homeassistant.util import dt as dt_util
import pytest
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.better_thermostat.core.clock import FakeClock
from custom_components.better_thermostat.utils.controlling import request_control_cycle

from .conftest import (
    BT_ENTITY,
    WRITE_BUDGET,
    assert_profile_adopted,
    make_entry,
    set_room_sensor,
    setup_entry,
    wait_for,
    wait_for_startup,
)
from .device_profiles import (
    TRV_ID,
    TS0601_THERMOSTAT_OFFSET_TRV,
    TV01_ZB_OFFSET_TRV,
    valve_sensor_id,
)

TS0601_WARM_HEAD = replace(
    TS0601_THERMOSTAT_OFFSET_TRV,
    name="ts0601_thermostat_warm_head",
    current_temperature=21.0,
)
TS0601_HOT_RADIATOR = replace(
    TS0601_THERMOSTAT_OFFSET_TRV,
    name="ts0601_thermostat_hot_radiator",
    current_temperature=37.0,
)


def _mirror_offset_to_trv_display(fake_trv, raw_temperature: float) -> None:
    """Mirror accepted calibration writes onto the simulated TRV display temperature."""
    offset_number = fake_trv.offset_number
    assert offset_number is not None
    original_set = offset_number.async_set_native_value

    async def apply_with_display(value: float) -> None:
        await original_set(value)
        if offset_number.native_value == value:
            fake_trv._attr_native_current_temperature = raw_temperature + float(value)
            fake_trv.async_set_context(Context())
            fake_trv.async_write_ha_state()

    offset_number.async_set_native_value = apply_with_display


@pytest.mark.parametrize("fake_trv", [TS0601_WARM_HEAD], indirect=True)
async def test_ts0601_option_a_smooth_sync_and_split_confirm_race(hass, fake_trv):
    """TS0601 Option A discovers read-only valve state, avoids snaps, and guards 1-step confirm."""
    valve_sensor = fake_trv.valve_sensor
    offset_number = fake_trv.offset_number
    assert valve_sensor is not None
    assert offset_number is not None
    _mirror_offset_to_trv_display(fake_trv, raw_temperature=21.0)

    valve_sensor.set_value(25.0)
    set_room_sensor(hass, 19.0)
    entry = make_entry(fake_trv.profile, fast_valve_setpoint_pulse=False)

    with patch(WRITE_BUDGET, 0.0):
        await setup_entry(hass, entry)
        bt = await wait_for_startup(hass, entry)
        assert_profile_adopted(bt, fake_trv.profile)

        trv = bt.real_trvs[TRV_ID]
        assert trv.valve_position_entity == valve_sensor_id(fake_trv.profile)
        assert trv.valve_position_writable is False
        assert trv.valve_position == pytest.approx(25.0)

        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": BT_ENTITY, "temperature": 21.5},
            blocking=True,
        )
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature == pytest.approx(21.5)
                and bool(offset_number.set_value_calls)
                and trv.calibration_received is True
                and not bt.ignore_states
            ),
        )
        # Option A sends the plain room setpoint with no pulse excursion or open-snap cliff.
        assert (
            max(
                temperature
                for temperature in fake_trv.set_temperature_calls
                if isinstance(temperature, float)
            )
            <= 21.5 + 1e-6
        )
        assert min(offset_number.set_value_calls) >= -3.0 - 1e-6

        # Simulate a 0.5 K split-entity race where offset_number lags 1 step behind climate.
        previous_calibration = trv.last_calibration
        offset_number.drop_next_write = True
        set_room_sensor(hass, 17.5)
        request_control_cycle(bt)
        assert await wait_for(
            hass,
            lambda: (
                trv.last_calibration != previous_calibration
                and trv.calibration_received is False
                and not bt.ignore_states
            ),
        )
        commanded_calibration = trv.last_calibration
        assert abs(offset_number.native_value - commanded_calibration) >= 0.45

        fake_trv._attr_native_current_temperature = 19.2
        fake_trv.async_set_context(Context())
        fake_trv.async_write_ha_state()
        await hass.async_block_till_done()
        assert trv.calibration_received is False
        assert trv.last_calibration == pytest.approx(commanded_calibration)

        offset_number._attr_native_value = commanded_calibration
        offset_number.async_write_ha_state()
        fake_trv._attr_native_current_temperature = 17.5
        fake_trv.async_set_context(Context())
        fake_trv.async_write_ha_state()
        await hass.async_block_till_done()
        assert trv.calibration_received is True


@pytest.mark.parametrize("fake_trv", [TS0601_THERMOSTAT_OFFSET_TRV], indirect=True)
async def test_ts0601_option_b_pulses_restores_on_stroke_and_fails_safe(hass, fake_trv):
    """TS0601 Option B pulses setpoint on stroke mismatch and restores on completion or outage."""
    valve_sensor = fake_trv.valve_sensor
    assert valve_sensor is not None

    valve_sensor.set_value(0.0)
    set_room_sensor(hass, 21.0)
    entry = make_entry(fake_trv.profile, fast_valve_setpoint_pulse=True)

    with patch(WRITE_BUDGET, 0.0):
        await setup_entry(hass, entry)
        bt = await wait_for_startup(hass, entry)
        clock = FakeClock(monotonic_value=bt.clock.monotonic(), now_value=dt_util.now())
        bt.clock = clock

        set_room_sensor(hass, 19.5)
        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": BT_ENTITY, "temperature": 21.5},
            blocking=True,
        )
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature is not None
                and fake_trv.native_target_temperature >= 31.0
                and not bt.ignore_states
            ),
        )

        # Completing the opening stroke at 80 percent restores the normal room target.
        valve_sensor.set_value(80.0)
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature == pytest.approx(21.5)
                and not bt.ignore_states
            ),
        )

        # Past the 180-second cooldown, warming the room drives a bounded close pulse.
        clock.advance(200.0)
        valve_sensor.set_value(100.0)
        set_room_sensor(hass, 22.5)
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature is not None
                and fake_trv.native_target_temperature <= 13.0
                and not bt.ignore_states
            ),
        )

        # Losing valve telemetry immediately aborts the close pulse back to the room target.
        valve_sensor.set_available(False)
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature == pytest.approx(21.5)
                and not bt.ignore_states
            ),
        )


@pytest.mark.parametrize("fake_trv", [TS0601_THERMOSTAT_OFFSET_TRV], indirect=True)
async def test_ts0601_option_b_timeout_timer_restores_setpoint(hass, fake_trv):
    """TS0601 Option B restores normal setpoint when pulse timeout fires before stroke completes."""
    valve_sensor = fake_trv.valve_sensor
    assert valve_sensor is not None

    valve_sensor.set_value(0.0)
    set_room_sensor(hass, 21.0)
    entry = make_entry(fake_trv.profile, fast_valve_setpoint_pulse=True)

    with patch(WRITE_BUDGET, 0.0):
        await setup_entry(hass, entry)
        bt = await wait_for_startup(hass, entry)
        clock = FakeClock(monotonic_value=bt.clock.monotonic(), now_value=dt_util.now())
        bt.clock = clock

        set_room_sensor(hass, 19.5)
        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": BT_ENTITY, "temperature": 21.5},
            blocking=True,
        )
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature is not None
                and fake_trv.native_target_temperature >= 31.0
                and not bt.ignore_states
            ),
        )

        clock.advance(95.0)
        async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=95))
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature == pytest.approx(21.5)
                and not bt.ignore_states
            ),
        )


@pytest.mark.parametrize("fake_trv", [TV01_ZB_OFFSET_TRV], indirect=True)
async def test_tv01_zb_manual_preset_overheating_stability_and_tolerance_band(
    hass, fake_trv
):
    """TV01-ZB sends manual preset, stays steady with protect_overheating, and holds inside deadband."""
    offset_number = fake_trv.offset_number
    assert offset_number is not None
    _mirror_offset_to_trv_display(fake_trv, raw_temperature=19.0)

    set_room_sensor(hass, 22.0)
    entry = make_entry(fake_trv.profile, protect_overheating=True)

    with patch(WRITE_BUDGET, 0.0):
        await setup_entry(hass, entry)
        bt = await wait_for_startup(hass, entry)
        assert_profile_adopted(bt, fake_trv.profile)

        await hass.services.async_call(
            "climate",
            "set_hvac_mode",
            {"entity_id": BT_ENTITY, "hvac_mode": HVACMode.HEAT},
            blocking=True,
        )
        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": BT_ENTITY, "temperature": 21.0},
            blocking=True,
        )
        assert await wait_for(
            hass,
            lambda: (
                "manual" in fake_trv.set_preset_mode_calls
                and bool(offset_number.set_value_calls)
                and bt.real_trvs[TRV_ID].calibration_received is True
                and not bt.ignore_states
            ),
        )
        # Overheating excess does not inflate the displayed room calibration above +3.5 K.
        assert max(offset_number.set_value_calls) <= 3.5 + 1e-6

        settled_writes = len(offset_number.set_value_calls)
        set_room_sensor(hass, 21.8)
        request_control_cycle(bt)
        assert await wait_for(hass, lambda: not bt.ignore_states)
        assert len(offset_number.set_value_calls) == settled_writes


@pytest.mark.parametrize("fake_trv", [TS0601_HOT_RADIATOR], indirect=True)
async def test_ts0601_option_b_rail_assist_and_pinned_close_pulse(hass, fake_trv):
    """Saturated lower offset holds assisted setpoint and retains pinned close pulses."""
    valve_sensor = fake_trv.valve_sensor
    offset_number = fake_trv.offset_number
    assert valve_sensor is not None
    assert offset_number is not None
    _mirror_offset_to_trv_display(fake_trv, raw_temperature=37.0)

    valve_sensor.set_value(60.0)
    set_room_sensor(hass, 22.5)
    entry = make_entry(fake_trv.profile, fast_valve_setpoint_pulse=True)

    with patch(WRITE_BUDGET, 0.0):
        await setup_entry(hass, entry)
        bt = await wait_for_startup(hass, entry)
        clock = FakeClock(monotonic_value=bt.clock.monotonic(), now_value=dt_util.now())
        bt.clock = clock
        trv = bt.real_trvs[TRV_ID]

        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": BT_ENTITY, "temperature": 24.0},
            blocking=True,
        )
        assert await wait_for(
            hass,
            lambda: (
                offset_number.native_value == pytest.approx(-9.0)
                and fake_trv.native_current_temperature == pytest.approx(28.0)
                and fake_trv.native_target_temperature == pytest.approx(35.0)
                and not bt.ignore_states
            ),
        )

        # Open stroke completion at -9.0 K limit rests at 29.5 C instead of 24.0 C.
        valve_sensor.set_value(100.0)
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature == pytest.approx(29.5)
                and trv.extra.get("_ts0601_pulse_direction") is None
                and not bt.ignore_states
            ),
        )

        # Past cooldown, warming to IDLE starts a close pulse whose setpoint stays pinned
        # even if the TRV display temperature shifts mid-stroke.
        clock.advance(200.0)
        set_room_sensor(hass, 24.5)
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature == pytest.approx(14.0)
                and trv.extra.get("_ts0601_pulse_setpoint") == pytest.approx(14.0)
                and not bt.ignore_states
            ),
        )

        writes_before_display_shift = len(fake_trv.set_temperature_calls)
        fake_trv._attr_native_current_temperature = 22.0
        fake_trv.async_set_context(Context())
        fake_trv.async_write_ha_state()
        await hass.async_block_till_done()
        assert fake_trv.native_target_temperature == pytest.approx(14.0)
        assert len(fake_trv.set_temperature_calls) == writes_before_display_shift

        valve_sensor.set_value(0.0)
        assert await wait_for(
            hass,
            lambda: (
                fake_trv.native_target_temperature == pytest.approx(24.0)
                and not bt.ignore_states
            ),
        )
