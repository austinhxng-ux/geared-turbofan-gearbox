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
            positive. Zero power is rejected because Step 3 calculates
            safety factor = allowable stress / actual stress, and zero
            torque would give zero actual stress, a divide-by-zero.
        speed_rad_s: input shaft speed in rad/s. Must be positive. Zero would
            be a divide-by-zero here. Use rpm_to_rad_s to convert from rpm.

    Returns:
        Input torque in N*m.

    Raises:
        ValueError: if power_W <= 0 or speed_rad_s <= 0.
    """
    if power_W <= 0:
        raise ValueError(f"power must be positive, got {power_W} W")
    if speed_rad_s <= 0:
        raise ValueError(f"speed must be positive, got {speed_rad_s} rad/s")
    return power_W / speed_rad_s
