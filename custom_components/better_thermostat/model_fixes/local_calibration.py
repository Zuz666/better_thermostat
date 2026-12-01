"""Shared true-temperature display calibration helpers for offset-based TRVs."""

from __future__ import annotations

from typing import Final

from homeassistant.components.climate.const import HVACAction

from custom_components.better_thermostat.core.fsm.control_mode import ControlMode
from custom_components.better_thermostat.model_fixes.types import (
    ModelFixHost,
    ModelFixTrv,
)
from custom_components.better_thermostat.utils.helpers import (
    Rounding,
    convert_to_float,
    normalize_step,
    round_by_step,
    state_is_live,
)

VALVE_OPEN_COMPLETE_PERCENT: Final = 80.0
VALVE_PULSE_OPEN_START_MAX_PERCENT: Final = 60.0
VALVE_PULSE_CLOSE_START_MIN_PERCENT: Final = 20.0


def crossed_valve_boundary(
    old_position: float | None, new_position: float | None
) -> bool:
    """Return whether a valve update enters or crosses a pulse threshold."""
    if old_position == new_position:
        return False
    if old_position is None or new_position is None:
        return True
    return (
        (old_position <= 0.0) != (new_position <= 0.0)
        or (old_position >= VALVE_PULSE_CLOSE_START_MIN_PERCENT)
        != (new_position >= VALVE_PULSE_CLOSE_START_MIN_PERCENT)
        or (old_position <= VALVE_PULSE_OPEN_START_MAX_PERCENT)
        != (new_position <= VALVE_PULSE_OPEN_START_MAX_PERCENT)
        or (old_position >= VALVE_OPEN_COMPLETE_PERCENT)
        != (new_position >= VALVE_OPEN_COMPLETE_PERCENT)
    )


def resolve_readonly_valve_sensor_position(
    host: ModelFixHost, trv: ModelFixTrv
) -> float | None:
    """Resolve the live opening percentage from ``trv.valve_position_entity``."""
    if trv.valve_position_entity is None:
        return None
    valve_state = host.hass.states.get(trv.valve_position_entity)
    if state_is_live(valve_state):
        return convert_to_float(
            valve_state.state, host.device_name, "resolve_live_valve_position"
        )
    return None


def resolve_live_valve_position(host: ModelFixHost, trv: ModelFixTrv) -> float | None:
    """Resolve the live valve opening percentage for ``trv`` when known."""
    if trv.valve_position is not None:
        return trv.valve_position
    return resolve_readonly_valve_sensor_position(host, trv)


def resolve_effective_room_temperature(host: ModelFixHost) -> float | None:
    """Resolve the effective room temperature, honoring ``SENSOR_FALLBACK``."""
    if host.kernel_state.control_mode.mode == ControlMode.SENSOR_FALLBACK:
        temperatures = [
            trv.current_temperature
            for entity_id, trv in host.real_trvs.items()
            if trv.current_temperature is not None
            and state_is_live(host.hass.states.get(entity_id))
        ]
        if temperatures:
            return sum(temperatures) / len(temperatures)
    return host.room_temperature


def resolve_trv_target_temperature(host: ModelFixHost, trv: ModelFixTrv) -> float:
    """Quantize the room heating target onto ``trv``'s own setpoint grid and bounds."""
    target_temperature = round_by_step(
        host.heat_target_temperature,
        normalize_step(trv.target_temp_step),
        Rounding.nearest,
    )
    if trv.min_temp is not None:
        target_temperature = max(trv.min_temp, target_temperature)
    return min(trv.max_temp, target_temperature)


def sync_display_local_calibration(
    host: ModelFixHost,
    entity_id: str,
    calibration_offset: float,
    *,
    hold_margin_kelvin: float,
    safe_side_margin_kelvin: float,
    deadband_kelvin: float,
) -> float:
    """Align a TRV's displayed temperature with the room temperature smoothly.

    During active ``HEATING`` or ``IDLE`` / ``COOLING`` states the displayed
    temperature is kept at least ``hold_margin_kelvin`` on the side of the
    TRV setpoint that maintains the current valve state while absorbing tiny
    jitter inside ``deadband_kelvin`` whenever the display is already past
    ``safe_side_margin_kelvin``.
    """
    trv = host.real_trvs.get(entity_id)
    if (
        trv is None
        or trv.current_temperature is None
        or trv.calibration_balance is not None
    ):
        return calibration_offset

    room_temperature = resolve_effective_room_temperature(host)
    if room_temperature is None:
        return calibration_offset

    displayed_temperature = trv.current_temperature
    raw_temperature = displayed_temperature - trv.last_calibration
    target_temperature = resolve_trv_target_temperature(host, trv)
    action = host.hvac_action

    if action in (HVACAction.IDLE, HVACAction.COOLING):
        desired_temperature = max(
            room_temperature, target_temperature + hold_margin_kelvin
        )
        desired_calibration_offset = desired_temperature - raw_temperature
        if (
            displayed_temperature >= target_temperature + safe_side_margin_kelvin
            and abs(desired_calibration_offset - trv.last_calibration) < deadband_kelvin
        ):
            return trv.last_calibration
        return desired_calibration_offset

    if action == HVACAction.HEATING:
        desired_temperature = min(
            room_temperature, target_temperature - hold_margin_kelvin
        )
        desired_calibration_offset = desired_temperature - raw_temperature
        if (
            displayed_temperature <= target_temperature - safe_side_margin_kelvin
            and abs(desired_calibration_offset - trv.last_calibration) < deadband_kelvin
        ):
            return trv.last_calibration
        return desired_calibration_offset

    desired_calibration_offset = room_temperature - raw_temperature
    if abs(desired_calibration_offset - trv.last_calibration) < deadband_kelvin:
        return trv.last_calibration
    return desired_calibration_offset
