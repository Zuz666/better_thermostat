"""Model quirks for TS0601 thermostat devices.

These helpers fix or adapt device-reported and outbound values for TS0601
thermostat devices used by the Better Thermostat integration.
"""

from __future__ import annotations

from typing import Final, Literal

from homeassistant.components.climate.const import HVACAction, HVACMode

from custom_components.better_thermostat.core.fsm.control_mode import ControlMode
from custom_components.better_thermostat.model_fixes.local_calibration import (
    VALVE_OPEN_COMPLETE_PERCENT,
    VALVE_PULSE_CLOSE_START_MIN_PERCENT,
    VALVE_PULSE_OPEN_START_MAX_PERCENT,
    resolve_live_valve_position,
    resolve_trv_target_temperature,
    sync_display_local_calibration,
)
from custom_components.better_thermostat.model_fixes.types import (
    LocalCalibrationSetpointPlan,
    LocalCalibrationSetpointQuirk,
    ModelFixHost,
    ModelFixTrv,
    ModelQuirks,
)
from custom_components.better_thermostat.utils.advanced_flags import advanced_flag
from custom_components.better_thermostat.utils.const import (
    CONF_FAST_VALVE_SETPOINT_PULSE,
    CONF_HOMEMATICIP,
)
from custom_components.better_thermostat.utils.helpers import (
    convert_to_float_celsius,
    state_temperature_unit,
)

# Empirically measured on Tuya _TZE200_ckud7u2l (MCU 2.0.0): keeping displayed
# local temperature at least 0.5 K past the TRV setpoint avoids unrequested
# valve steps while a 0.75 K deadband absorbs 0.5 K offset quantization.
_HOLD_MARGIN_KELVIN: Final = 0.5
_HOLD_DEADBAND_KELVIN: Final = 0.75

# Setpoint pulse amplitudes and safety bounds when ``fast_valve_setpoint_pulse``
# is enabled on a TRV that reports live valve position telemetry.
_PULSE_OPEN_DELTA_KELVIN: Final = 12.0
_PULSE_CLOSE_DELTA_KELVIN: Final = 10.0
_PULSE_MAX_DURATION_SECONDS: Final = 90.0
_PULSE_SUCCESS_COOLDOWN_SECONDS: Final = 180.0
_PULSE_TIMEOUT_COOLDOWN_SECONDS: Final = 900.0
_DEFAULT_MIN_SETPOINT_CELSIUS: Final = 5.0
_RAIL_LIMIT_EPSILON_KELVIN: Final = 0.01
_RAIL_ASSIST_MARGIN_KELVIN: Final = 1.5


def _clear_pulse(trv: ModelFixTrv, *, cooldown_until: float | None = None) -> None:
    """Clear any active setpoint pulse bookkeeping on ``trv``."""
    trv.extra.pop("_ts0601_pulse_direction", None)
    trv.extra.pop("_ts0601_pulse_started_monotonic", None)
    trv.extra.pop("_ts0601_pulse_setpoint", None)
    if cooldown_until is not None:
        trv.extra["_ts0601_pulse_cooldown_until_monotonic"] = cooldown_until


def _trv_min_temperature(trv: ModelFixTrv) -> float:
    """Return the lowest setpoint accepted by ``trv`` in °C."""
    return trv.min_temp if trv.min_temp is not None else _DEFAULT_MIN_SETPOINT_CELSIUS


def _rail_saturation_assisted_setpoint(
    trv: ModelFixTrv,
    displayed_temperature: float,
    target_temperature: float,
    desired_direction: Literal["open", "close"],
    fallback_setpoint: float,
) -> float:
    """Keep the TRV valve on the demanded side when offset calibration hits its limit."""
    if (
        desired_direction == "open"
        and trv.last_calibration
        <= trv.min_local_calibration + _RAIL_LIMIT_EPSILON_KELVIN
        and displayed_temperature >= target_temperature - _HOLD_MARGIN_KELVIN
    ):
        return min(trv.max_temp, displayed_temperature + _RAIL_ASSIST_MARGIN_KELVIN)
    if (
        desired_direction == "close"
        and trv.last_calibration
        >= trv.max_local_calibration - _RAIL_LIMIT_EPSILON_KELVIN
        and displayed_temperature <= target_temperature + _HOLD_MARGIN_KELVIN
    ):
        return max(
            _trv_min_temperature(trv),
            displayed_temperature - _RAIL_ASSIST_MARGIN_KELVIN,
        )
    return fallback_setpoint


def _pulse_setpoint(
    trv: ModelFixTrv,
    displayed_temperature: float,
    target_temperature: float,
    direction: Literal["open", "close"],
) -> float:
    """Compute a single-stroke opening or closing setpoint bounded by device limits."""
    if direction == "open":
        return min(
            trv.max_temp,
            max(displayed_temperature, target_temperature) + _PULSE_OPEN_DELTA_KELVIN,
        )
    return max(
        _trv_min_temperature(trv),
        min(displayed_temperature, target_temperature) - _PULSE_CLOSE_DELTA_KELVIN,
    )


def fix_local_calibration(
    self: ModelFixHost, entity_id: str, calibration_offset: float
) -> float:
    """Sync the TRV display to the effective room temperature without snap jumps.

    Parameters
    ----------
    self : ModelFixHost
        Better Thermostat host providing device state and HA access.
    entity_id : str
        Entity id of the TRV the offset belongs to.
    calibration_offset : float
        Candidate local calibration offset passed down from calibration math.

    Returns
    -------
    float
        The adjusted local calibration offset.
    """
    return sync_display_local_calibration(
        self,
        entity_id,
        calibration_offset,
        hold_margin_kelvin=_HOLD_MARGIN_KELVIN,
        safe_side_margin_kelvin=_HOLD_MARGIN_KELVIN,
        deadband_kelvin=_HOLD_DEADBAND_KELVIN,
    )


def resolve_local_calibration_setpoint(
    self: ModelFixHost, entity_id: str, setpoint: float
) -> LocalCalibrationSetpointPlan:
    """Return a bounded transient setpoint pulse when ``fast_valve_setpoint_pulse`` is on.

    When disabled (the default), offline/unreadable valve telemetry applies, or
    the thermostat is off/held/in ``SENSOR_FALLBACK``/``homematicip``, the room
    setpoint is returned untouched so the device stays purely on local-offset
    synchronization.

    Parameters
    ----------
    self : ModelFixHost
        Better Thermostat host providing device state, clock, and kernel state.
    entity_id : str
        Entity id of the TRV being commanded.
    setpoint : float
        Normal room heating setpoint, in °C.

    Returns
    -------
    LocalCalibrationSetpointPlan
        Setpoint to command and an optional timeout in seconds to restore the
        room setpoint if valve telemetry has not yet reported completion.
    """
    trv = self.real_trvs.get(entity_id)
    if trv is None:
        return LocalCalibrationSetpointPlan(setpoint=setpoint)

    if (
        trv.calibration_balance is not None
        or self.bt_hvac_mode == HVACMode.OFF
        or self.kernel_state.control_mode.mode != ControlMode.OPTIMAL
        or trv.current_temperature is None
    ):
        _clear_pulse(trv)
        return LocalCalibrationSetpointPlan(setpoint=setpoint)

    action = self.hvac_action
    desired_direction: Literal["open", "close"] | None = None
    if action == HVACAction.HEATING:
        desired_direction = "open"
    elif action in (HVACAction.IDLE, HVACAction.COOLING):
        desired_direction = "close"

    if desired_direction is None:
        _clear_pulse(trv)
        return LocalCalibrationSetpointPlan(setpoint=setpoint)

    target_temperature = resolve_trv_target_temperature(self, trv)
    base_setpoint = _rail_saturation_assisted_setpoint(
        trv, trv.current_temperature, target_temperature, desired_direction, setpoint
    )

    if (
        not advanced_flag(trv.advanced, CONF_FAST_VALVE_SETPOINT_PULSE)
        or advanced_flag(trv.advanced, CONF_HOMEMATICIP)
        or (valve_position := resolve_live_valve_position(self, trv)) is None
    ):
        _clear_pulse(trv)
        return LocalCalibrationSetpointPlan(setpoint=base_setpoint)

    now = self.clock.monotonic()
    active_direction = trv.extra.get("_ts0601_pulse_direction")
    started = trv.extra.get("_ts0601_pulse_started_monotonic")
    active_setpoint = trv.extra.get("_ts0601_pulse_setpoint")

    if active_direction is not None:
        completed = (
            active_direction == "open" and valve_position >= VALVE_OPEN_COMPLETE_PERCENT
        ) or (active_direction == "close" and valve_position <= 0.0)
        if completed:
            _clear_pulse(trv, cooldown_until=now + _PULSE_SUCCESS_COOLDOWN_SECONDS)
            return LocalCalibrationSetpointPlan(setpoint=base_setpoint)
        if active_direction != desired_direction:
            _clear_pulse(trv)
        elif started is None or now - started >= _PULSE_MAX_DURATION_SECONDS:
            _clear_pulse(trv, cooldown_until=now + _PULSE_TIMEOUT_COOLDOWN_SECONDS)
            return LocalCalibrationSetpointPlan(setpoint=base_setpoint)
        else:
            remaining = _PULSE_MAX_DURATION_SECONDS - (now - started)
            if active_setpoint is None:
                active_setpoint = _pulse_setpoint(
                    trv, trv.current_temperature, target_temperature, active_direction
                )
                trv.extra["_ts0601_pulse_setpoint"] = active_setpoint
            return LocalCalibrationSetpointPlan(
                setpoint=active_setpoint, recheck_after_seconds=remaining
            )

    cooldown_until = trv.extra.get("_ts0601_pulse_cooldown_until_monotonic")
    if cooldown_until is not None and now < cooldown_until:
        return LocalCalibrationSetpointPlan(setpoint=base_setpoint)

    needs_pulse = (
        desired_direction == "open"
        and valve_position <= VALVE_PULSE_OPEN_START_MAX_PERCENT
    ) or (
        desired_direction == "close"
        and valve_position >= VALVE_PULSE_CLOSE_START_MIN_PERCENT
    )
    if not needs_pulse:
        return LocalCalibrationSetpointPlan(setpoint=base_setpoint)

    pulse_setpoint = _pulse_setpoint(
        trv, trv.current_temperature, target_temperature, desired_direction
    )
    trv.extra["_ts0601_pulse_direction"] = desired_direction
    trv.extra["_ts0601_pulse_started_monotonic"] = now
    trv.extra["_ts0601_pulse_setpoint"] = pulse_setpoint
    return LocalCalibrationSetpointPlan(
        setpoint=pulse_setpoint, recheck_after_seconds=_PULSE_MAX_DURATION_SECONDS
    )


def fix_target_temperature_calibration(
    self: ModelFixHost, entity_id: str, temperature: float
) -> float:
    """Adjust the target temperature for TS0601 thermostat devices.

    Parameters
    ----------
    self : ModelFixHost
        Better Thermostat host providing device state and HA access.
    entity_id : str
        Entity id of the TRV whose setpoint is calibrated.
    temperature : float
        Requested setpoint temperature.

    Returns
    -------
    float
        The adjusted setpoint temperature.
    """
    _state = self.hass.states.get(entity_id)
    _cur_trv_temperature = None
    if _state is not None and _state.attributes.get("current_temperature") is not None:
        # A climate entity reports in the system unit; the setpoint is °C.
        _cur_trv_temperature = convert_to_float_celsius(
            _state.attributes.get("current_temperature"),
            self.device_name,
            "fix_target_temperature_calibration",
            state_temperature_unit(
                _state.attributes, self.hass.config.units.temperature_unit
            ),
        )
    if _cur_trv_temperature is None:
        return temperature
    if (
        round(temperature, 1) > round(_cur_trv_temperature, 1)
        and temperature - _cur_trv_temperature < 1.5
    ):
        temperature += 1.5

    return temperature


async def override_set_hvac_mode(
    self: ModelFixHost, entity_id: str, hvac_mode: str
) -> bool:
    """No special override for HVAC mode on TS0601 thermostats.

    Parameters
    ----------
    self : ModelFixHost
        Better Thermostat host providing device state and HA access.
    entity_id : str
        Entity id of the TRV.
    hvac_mode : str
        Requested HVAC mode.

    Returns
    -------
    bool
        True if the model handled the change, otherwise False.
    """
    return False


async def override_set_temperature(
    self: ModelFixHost, entity_id: str, temperature: float
) -> bool:
    """No special override for target temperature on TS0601 thermostats.

    Parameters
    ----------
    self : ModelFixHost
        Better Thermostat host providing device state and HA access.
    entity_id : str
        Entity id of the TRV.
    temperature : float
        Requested setpoint temperature.

    Returns
    -------
    bool
        True if the model handled the change, otherwise False.
    """
    return False


class _Surface:
    """Quirk surface of the module, bound below to each Protocol it implements."""

    fix_local_calibration = staticmethod(fix_local_calibration)
    fix_target_temperature_calibration = staticmethod(
        fix_target_temperature_calibration
    )
    override_set_hvac_mode = staticmethod(override_set_hvac_mode)
    override_set_temperature = staticmethod(override_set_temperature)
    resolve_local_calibration_setpoint = staticmethod(
        resolve_local_calibration_setpoint
    )


_MODEL_QUIRKS: ModelQuirks = _Surface()
_LOCAL_CALIBRATION_SETPOINT_QUIRK: LocalCalibrationSetpointQuirk = _Surface()
