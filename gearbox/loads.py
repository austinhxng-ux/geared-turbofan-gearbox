"""Loads on the planetary gearbox: shaft torques and tooth forces.

Everything inside a calculation is in SI units (W, rad/s, N*m). rpm is only
converted at the edge with rpm_to_rad_s.
"""

import math


def rpm_to_rad_s(speed_rpm: float) -> float:
    """Convert a rotational speed from revolutions per minute to rad/s.

    One revolution is 2*pi rad and one minute is 60 s, so
    omega = rpm * 2*pi / 60.

    Args:
        speed_rpm: rotational speed in rpm. A negative value means reverse.

    Returns:
        Rotational speed in rad/s, with the same sign as the input.
    """
    return speed_rpm * 2 * math.pi / 60


def input_torque(power_W: float, speed_rad_s: float) -> float:
    """Return the torque on the input (sun) shaft from T = P / omega.

    Power is torque times angular speed, so torque is power divided by speed.

    Args:
        power_W: power transmitted through the input shaft in W. Must be
            positive and finite. Zero power is rejected because Step 3 calculates
            safety factor = allowable stress / actual stress, and zero
            torque would give zero actual stress, a divide-by-zero.
        speed_rad_s: input shaft speed in rad/s. Must be positive and finite.
            Zero would be a divide-by-zero here, and an infinite speed would
            silently give zero torque. Use rpm_to_rad_s to convert from rpm.

    Returns:
        Input torque in N*m.

    Raises:
        ValueError: if power_W or speed_rad_s is not a positive, finite number
            (nan and inf are rejected).
    """
    # nan <= 0 is False, so "not (finite and > 0)" is used to catch nan too.
    if not (math.isfinite(power_W) and power_W > 0):
        raise ValueError(f"power must be positive and finite, got {power_W} W")
    if not (math.isfinite(speed_rad_s) and speed_rad_s > 0):
        raise ValueError(f"speed must be positive and finite, got {speed_rad_s} rad/s")
    return power_W / speed_rad_s


def _check_sun_torque_and_ratio(sun_torque_Nm: float, ratio: float) -> None:
    """Raise ValueError unless the sun torque and gear ratio are physical.

    Args:
        sun_torque_Nm: torque on the sun shaft in N*m. Must be positive and
            finite.
        ratio: gear ratio, input speed / output speed (dimensionless). Must be
            finite and above 1, because a fixed-ring planetary gives
            1 + z_ring / z_sun.

    Raises:
        ValueError: if sun_torque_Nm is not positive and finite, or ratio is
            not finite and above 1 (nan and inf are rejected).
    """
    if not (math.isfinite(sun_torque_Nm) and sun_torque_Nm > 0):
        raise ValueError(f"torque must be positive and finite, got {sun_torque_Nm} N*m")
    if not (math.isfinite(ratio) and ratio > 1):
        raise ValueError(f"ratio must be finite and above 1, got {ratio}")


def carrier_torque(sun_torque_Nm: float, ratio: float) -> float:
    """Return the carrier (output) torque with the ring fixed.

    With no losses, power in equals power out: T_sun * w_sun = T_carrier *
    w_carrier. Since w_sun / w_carrier = ratio, T_carrier = T_sun * ratio.

    Args:
        sun_torque_Nm: torque on the sun shaft in N*m. Must be positive and
            finite.
        ratio: gear ratio, input speed / output speed (dimensionless). Must be
            finite and above 1.

    Returns:
        Carrier torque in N*m, in the same sense as the input torque.

    Raises:
        ValueError: if sun_torque_Nm is not positive and finite, or ratio is
            not finite and above 1.
    """
    _check_sun_torque_and_ratio(sun_torque_Nm, ratio)
    return sun_torque_Nm * ratio


def ring_torque(sun_torque_Nm: float, ratio: float) -> float:
    """Return the torque the casing must supply to hold the ring still.

    The torques on the whole gearbox balance: T_sun + T_ring = T_carrier, so
    T_ring = T_sun * (ratio - 1). It is written this way, not as
    carrier_torque - sun torque, so it is an independent check of
    T_sun + T_ring = T_carrier.

    Args:
        sun_torque_Nm: torque on the sun shaft in N*m. Must be positive and
            finite.
        ratio: gear ratio, input speed / output speed (dimensionless). Must be
            finite and above 1.

    Returns:
        Ring reaction torque in N*m, in the same sense as the input torque.

    Raises:
        ValueError: if sun_torque_Nm is not positive and finite, or ratio is
            not finite and above 1.
    """
    _check_sun_torque_and_ratio(sun_torque_Nm, ratio)
    return sun_torque_Nm * (ratio - 1)
