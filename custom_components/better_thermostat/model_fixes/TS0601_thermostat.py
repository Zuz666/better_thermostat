"""Model quirks for TS0601 thermostat devices.

These helpers fix or adapt device-reported values for TS0601 thermostat
devices used by the Better Thermostat integration.
"""

from __future__ import annotations

from typing import Final

from homeassistant.components.climate.const import HVACAction

from custom_components.better_thermostat.model_fixes.types import (
    ModelFixHost,
    ModelFixTrv,
    ModelQuirks,
)
from custom_components.better_thermostat.utils.helpers import (
    convert_to_float,
    convert_to_float_celsius,
    state_is_live,
    state_temperature_unit,
)

# Empirically measured on Tuya _TZE200_ckud7u2l (MCU 2.0.0): keeping displayed
# local temperature at least 0.5 K above/below setpoint prevents unrequested
# openings/closings while 0.75 K deadband absorbs 0.5 K offset quantization.
_HOLD_MARGIN_KELVIN: Final = 0.5
_HOLD_DEADBAND_KELVIN: Final = 0.75
_CLOSE_SNAP_KELVIN: Final = 7.0
_CLOSE_SNAP_ACTIVE_KELVIN: Final = 6.5
_OPEN_SNAP_KELVIN: Final = 9.5
_OPEN_SNAP_ACTIVE_KELVIN: Final = 9.0
_OPEN_COMPLETE_PERCENT: Final = 80.0


def _read_valve_position(host: ModelFixHost, trv: ModelFixTrv) -> float | None:
    """Return the TRV's current valve opening percentage when known."""
    if trv.valve_position is not None:
        return trv.valve_position
    if trv.valve_position_entity is not None:
        valve_state = host.hass.states.get(trv.valve_position_entity)
        if state_is_live(valve_state):
            return convert_to_float(
                valve_state.state, host.device_name, "fix_local_calibration"
            )
    if trv.hvac_action == HVACAction.IDLE:
        return 0.0
    if trv.hvac_action == HVACAction.HEATING:
        return 100.0
    return None


def fix_local_calibration(
    self: ModelFixHost, entity_id: str, calibration_offset: float
) -> float:
    """Normalize a local calibration offset for TS0601 thermostat devices.

    Keeps the TRV display synced to real room temperature when settled at
    end positions (with a 0.5 K hold margin past the setpoint) and issues a
    single-stroke temperature snap when opening or closing the valve so the
    device moves in one smooth stroke instead of 5-minute 5 % steps.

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
    room_temperature = self.room_temperature
    if room_temperature is None:
        return calibration_offset

    trv = self.real_trvs.get(entity_id)
    if (
        trv is None
        or trv.current_temperature is None
        or trv.calibration_balance is not None
    ):
        return calibration_offset

    displayed_temperature = trv.current_temperature
    raw_temperature = displayed_temperature - trv.last_calibration
    heat_target_temperature = self.heat_target_temperature
    action = self.hvac_action
    valve_position = _read_valve_position(self, trv)

    if action in (HVACAction.IDLE, HVACAction.COOLING):
        if valve_position is not None and valve_position > 0.0:
            if (
                displayed_temperature
                >= heat_target_temperature + _CLOSE_SNAP_ACTIVE_KELVIN
            ):
                return trv.last_calibration
            return (heat_target_temperature + _CLOSE_SNAP_KELVIN) - raw_temperature

        desired_temperature = max(
            room_temperature, heat_target_temperature + _HOLD_MARGIN_KELVIN
        )
        if (
            displayed_temperature >= heat_target_temperature + _HOLD_MARGIN_KELVIN
            and abs(displayed_temperature - desired_temperature) < _HOLD_DEADBAND_KELVIN
        ):
            return trv.last_calibration
        return desired_temperature - raw_temperature

    if action == HVACAction.HEATING:
        if valve_position is not None and valve_position < _OPEN_COMPLETE_PERCENT:
            if (
                displayed_temperature
                <= heat_target_temperature - _OPEN_SNAP_ACTIVE_KELVIN
            ):
                return trv.last_calibration
            return (heat_target_temperature - _OPEN_SNAP_KELVIN) - raw_temperature

        desired_temperature = min(
            room_temperature, heat_target_temperature - _HOLD_MARGIN_KELVIN
        )
        if (
            displayed_temperature <= heat_target_temperature - _HOLD_MARGIN_KELVIN
            and abs(displayed_temperature - desired_temperature) < _HOLD_DEADBAND_KELVIN
        ):
            return trv.last_calibration
        return desired_temperature - raw_temperature

    if abs(displayed_temperature - room_temperature) < _HOLD_DEADBAND_KELVIN:
        return trv.last_calibration
    return room_temperature - raw_temperature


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


_MODEL_QUIRKS: ModelQuirks = _Surface()
