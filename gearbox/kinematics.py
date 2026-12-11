"""Kinematics of a planetary gear stage: sun input, ring fixed, carrier output.

Every result here depends only on tooth counts. The module (tooth size) cancels
out of each formula, so gear sizes don't need to be chosen yet.
"""


def gear_ratio(z_sun: int, z_ring: int) -> float:
    """Return the gear ratio (input speed / output speed) with the ring fixed.

    From the Willis equation with zero ring speed: i = 1 + z_ring / z_sun.

    Args:
        z_sun: number of teeth on the sun gear (count).
        z_ring: number of teeth on the ring gear (count).

    Returns:
        Gear ratio (dimensionless).

    Raises:
        ValueError: if either tooth count is not positive.
    """
    if z_sun <= 0 or z_ring <= 0:
        raise ValueError("tooth counts must be positive")
    return 1 + z_ring / z_sun
