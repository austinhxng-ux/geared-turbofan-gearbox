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


def pitch_radius(module_m: float, teeth: int) -> float:
    """Return the pitch radius of a gear, r = module * teeth / 2.

    The pitch diameter is d = module * teeth. This is where meshing teeth
    effectively roll on each other. The same formula works for the ring gear,
    even though its teeth point inwards.

    Args:
        module_m: gear module in metres (a 5 mm module is 0.005). Must be
            positive and finite.
        teeth: number of teeth on the gear (count). Must be positive.

    Returns:
        Pitch radius in m.

    Raises:
        ValueError: if module_m is not positive and finite or teeth <= 0.
    """
    if not (math.isfinite(module_m) and module_m > 0):
        raise ValueError(f"module must be positive and finite, got {module_m} m")
    if not teeth > 0:
        raise ValueError(f"teeth must be positive, got {teeth}")
    return module_m * teeth / 2


def sun_planet_tooth_force(
    T_sun: float,
    n_planets: int,
    module_m: float,
    z_sun: int,
) -> float:
    """Return the tangential tooth force at each sun-planet mesh.

    The sun's torque is shared between n_planets meshes, each acting at the
    sun's pitch radius, so W_t = T_sun / (n_planets * r_sun). This is the
    force along the pitch circle that carries the torque.

    Assumes the planets share the load equally. Real planets share unevenly,
    which the AGMA load-sharing factor covers in Step 3. The radial part of
    the tooth force, W_t * tan(pressure angle), is not included.

    Args:
        T_sun: torque on the sun shaft in N*m. Must be positive and finite.
        n_planets: number of planet gears (count). Must be at least 2.
        module_m: gear module in metres (a 5 mm module is 0.005). Must be
            positive and finite.
        z_sun: number of teeth on the sun gear (count). Must be positive.

    Returns:
        Tangential tooth force at each sun-planet mesh in N.

    Raises:
        ValueError: if T_sun is not positive and finite, n_planets < 2,
            module_m is not positive and finite or z_sun <= 0.
    """
    if not (math.isfinite(T_sun) and T_sun > 0):
        raise ValueError(f"torque must be positive and finite, got {T_sun} N*m")
    if n_planets < 2:
        raise ValueError(f"n_planets must be at least 2, got {n_planets}")
    r_sun = pitch_radius(module_m, z_sun)
    return T_sun / (n_planets * r_sun)
