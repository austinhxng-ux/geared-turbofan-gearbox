"""Kinematics of a planetary gear stage: sun input, ring fixed, carrier output.

Every result here depends only on tooth counts. The module (tooth size) cancels
out of each formula, so gear sizes don't need to be chosen yet.
"""

import math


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


def ring_teeth(z_sun: int, z_planet: int) -> int:
    """Return the ring tooth count that makes the gears fit together.

    The sun-planet and planet-ring centre distances must be equal, which with
    a shared module gives z_ring = z_sun + 2 * z_planet.

    Args:
        z_sun: number of teeth on the sun gear (count).
        z_planet: number of teeth on each planet gear (count).

    Returns:
        Number of teeth on the ring gear (count).

    Raises:
        ValueError: if either tooth count is not positive.
    """
    if z_sun <= 0 or z_planet <= 0:
        raise ValueError("tooth counts must be positive")
    return z_sun + 2 * z_planet


def check_concentric(z_sun: int, z_planet: int, z_ring: int) -> bool:
    """Condition A: check that one planet can mesh with both sun and ring.

    Args:
        z_sun: number of teeth on the sun gear (count).
        z_planet: number of teeth on each planet gear (count).
        z_ring: number of teeth on the ring gear (count).

    Returns:
        True if z_ring = z_sun + 2 * z_planet.
    """
    return z_ring == ring_teeth(z_sun, z_planet)


def check_equal_spacing(z_sun: int, z_ring: int, n_planets: int) -> bool:
    """Condition B: check that the planets can be assembled evenly spaced.

    Evenly spaced planets only line up with both the sun and ring teeth when
    (z_sun + z_ring) / n_planets is a whole number.

    Args:
        z_sun: number of teeth on the sun gear (count).
        z_ring: number of teeth on the ring gear (count).
        n_planets: number of planet gears (count).

    Returns:
        True if even spacing is possible.

    Raises:
        ValueError: if any input is not positive.
    """
    if z_sun <= 0 or z_ring <= 0 or n_planets <= 0:
        raise ValueError("tooth counts and planet count must be positive")
    # % is the remainder after division; zero remainder means a whole number.
    return (z_sun + z_ring) % n_planets == 0


def check_adjacency(
    z_sun: int,
    z_planet: int,
    n_planets: int,
    clearance: float = 0.0,
) -> bool:
    """Condition C: check that neighbouring planets don't touch.

    The planet tip diameter must be smaller than the distance between
    neighbouring planet centres. Dividing both by the module gives
    z_planet + 2 + clearance < (z_sun + z_planet) * sin(pi / n_planets).

    Args:
        z_sun: number of teeth on the sun gear (count).
        z_planet: number of teeth on each planet gear (count).
        n_planets: number of planet gears (count), at least 2.
        clearance: extra gap required between planet tips, in modules
            (a gap of 0.5 with a 4 mm module is 2 mm).

    Returns:
        True if the gap between planet tips is larger than the clearance.
        Planets that exactly touch return False.

    Raises:
        ValueError: if a tooth count is not positive, n_planets < 2 or
            clearance is negative.
    """
    if z_sun <= 0 or z_planet <= 0:
        raise ValueError("tooth counts must be positive")
    if n_planets < 2:
        raise ValueError("adjacency needs at least 2 planets")
    if clearance < 0:
        raise ValueError("clearance cannot be negative")
    tip_diameter = z_planet + 2  # in modules
    centre_spacing = (z_sun + z_planet) * math.sin(math.pi / n_planets)  # in modules
    return tip_diameter + clearance < centre_spacing


def check_min_teeth(
    z_sun: int,
    z_planet: int,
    z_ring: int,
    z_min: int = 18,
) -> bool:
    """Condition D: check that no gear is small enough to be undercut.

    For 20 degree standard teeth the rule of thumb is 2 / sin(20 deg)^2 = 17.1,
    so the default minimum is 18.

    Args:
        z_sun: number of teeth on the sun gear (count).
        z_planet: number of teeth on each planet gear (count).
        z_ring: number of teeth on the ring gear (count).
        z_min: fewest teeth allowed on any gear (count).

    Returns:
        True if every gear has at least z_min teeth.
    """
    return min(z_sun, z_planet, z_ring) >= z_min


def validate_design(
    z_sun: int,
    z_planet: int,
    z_ring: int,
    n_planets: int,
    clearance: float = 0.0,
    z_min: int = 18,
) -> tuple[bool, list[str]]:
    """Run the fit checks on one design and report which rules failed.

    Equal spacing and adjacency are only checked when the design is concentric.
    Their formulas assume the planet sits correctly between sun and ring, so
    they have no meaning otherwise.

    Args:
        z_sun: number of teeth on the sun gear (count).
        z_planet: number of teeth on each planet gear (count).
        z_ring: number of teeth on the ring gear (count).
        n_planets: number of planet gears (count), at least 2.
        clearance: extra gap required between planet tips, in modules.
        z_min: fewest teeth allowed on any gear (count).

    Returns:
        (is_valid, failures). failures holds any of "concentric",
        "equal_spacing", "adjacency" and "min_teeth", and is empty when
        is_valid is True.

    Raises:
        ValueError: if an input is outside the range a check accepts.
    """
    failures = []

    if not check_concentric(z_sun, z_planet, z_ring):
        failures.append("concentric")
    else:
        if not check_equal_spacing(z_sun, z_ring, n_planets):
            failures.append("equal_spacing")
        if not check_adjacency(z_sun, z_planet, n_planets, clearance):
            failures.append("adjacency")

    if not check_min_teeth(z_sun, z_planet, z_ring, z_min):
        failures.append("min_teeth")

    return not failures, failures
