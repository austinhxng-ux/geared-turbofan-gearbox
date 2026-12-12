"""Kinematics of a planetary gear stage: sun input, ring fixed, carrier output.

Every result here depends only on tooth counts. The module (tooth size) cancels
out of each formula, so gear sizes don't need to be chosen yet.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class PlanetaryDesign:
    """Tooth counts and planet count for one planetary stage.

    Attributes:
        z_sun: number of teeth on the sun gear (count).
        z_planet: number of teeth on each planet gear (count).
        z_ring: number of teeth on the ring gear (count).
        n_planets: number of planet gears (count).
    """

    z_sun: int
    z_planet: int
    z_ring: int
    n_planets: int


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
        ValueError: if n_planets < 2 (checked first, so every design is treated
            the same) or an input is outside the range a check accepts.
    """
    if n_planets < 2:
        raise ValueError(f"n_planets must be at least 2, got {n_planets}")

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


def carrier_speed(input_speed: float, ratio: float) -> float:
    """Return the carrier (output) speed.

    Args:
        input_speed: sun speed in rad/s. A negative value means reverse.
        ratio: gear ratio, input speed / output speed (dimensionless).

    Returns:
        Carrier speed in rad/s, in the same direction as the sun. The formula
        is a plain division, so rpm in also gives rpm out.

    Raises:
        ValueError: if ratio is not positive.
    """
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    return input_speed / ratio


def planet_relative_speed(
    input_speed: float,
    output_speed: float,
    z_sun: int,
    z_planet: int,
) -> float:
    """Return the planet spin speed as seen from the carrier.

    This is the speed the planet bearings run at:
    -(z_sun / z_planet) * (input_speed - output_speed).

    Args:
        input_speed: sun speed in rad/s.
        output_speed: carrier speed in rad/s.
        z_sun: number of teeth on the sun gear (count).
        z_planet: number of teeth on each planet gear (count).

    Returns:
        Planet speed relative to the carrier in rad/s (rpm in gives rpm out).
        Negative means it spins opposite to a positive sun speed.

    Raises:
        ValueError: if either tooth count is not positive.
    """
    if z_sun <= 0 or z_planet <= 0:
        raise ValueError("tooth counts must be positive")
    return -(z_sun / z_planet) * (input_speed - output_speed)


def _check_ratio_and_tolerance(target_ratio: float, tolerance: float) -> None:
    """Raise ValueError unless the target ratio and tolerance are usable.

    nan and inf are rejected explicitly: nan <= 0 is False, so a plain
    "<= 0" check lets them through, and they would break the rounding later.

    Args:
        target_ratio: wanted gear ratio (dimensionless). Must be positive and finite.
        tolerance: allowed ratio error as a fraction of the target
            (dimensionless). Must be finite and not negative.

    Raises:
        ValueError: if either value is outside those limits.
    """
    if not (math.isfinite(target_ratio) and target_ratio > 0):
        raise ValueError(f"target_ratio must be positive and finite, got {target_ratio}")
    if not (math.isfinite(tolerance) and tolerance >= 0):
        raise ValueError(f"tolerance must be finite and not negative, got {tolerance}")


def planet_tooth_range(
    z_sun: int,
    target_ratio: float,
    tolerance: float,
) -> tuple[int, int]:
    """Return the planet tooth counts that could meet the target ratio.

    With the ring fixed, i = 1 + z_ring / z_sun, and the fit condition
    z_ring = z_sun + 2 * z_planet gives i = 2 + 2 * z_planet / z_sun.
    Solving for the planet gives z_planet = z_sun * (i - 2) / 2. Putting in
    the two ratio limits, target * (1 - tolerance) and target * (1 + tolerance),
    gives the smallest and largest planet that can pass.

    Both limits are widened by 1e-9 teeth before rounding (low up, high down)
    so that floating point error can never cut off a design sitting exactly on
    a limit. The range can be slightly too wide but never too narrow, so
    callers must still check the real ratio of every planet they try.

    Args:
        z_sun: number of teeth on the sun gear (count).
        target_ratio: wanted gear ratio (dimensionless).
        tolerance: allowed ratio error as a fraction of the target
            (0.02 means +/-2 %).

    Returns:
        (low, high): smallest and largest whole planet tooth counts (count).
        low is negative when the ratio limits are 2 or less, because a fixed
        ring cannot give such ratios, and low > high means no planet fits.
        The range is not clamped to a minimum or maximum tooth count.

    Raises:
        ValueError: if z_sun is not positive, target_ratio is not positive and
            finite, or tolerance is negative or not finite.
    """
    if z_sun <= 0:
        raise ValueError("z_sun must be positive")
    _check_ratio_and_tolerance(target_ratio, tolerance)

    widen = 1e-9  # teeth; far above float error (~1e-12), far below one tooth
    low = z_sun * (target_ratio * (1 - tolerance) - 2) / 2
    high = z_sun * (target_ratio * (1 + tolerance) - 2) / 2
    return math.ceil(low - widen), math.floor(high + widen)


def find_designs(
    target_ratio: float = 3.0,
    tolerance: float = 0.02,
    planet_counts: Iterable[int] = range(3, 6),
    z_min: int = 18,
    z_max: int = 100,
    clearance: float = 0.0,
) -> list[PlanetaryDesign]:
    """Search tooth counts for designs close to a target gear ratio.

    Tries every sun tooth count from z_min to z_max. For each sun it only tries
    the planet sizes from planet_tooth_range that could meet the ratio (within
    z_min to z_max), then checks the real ratio of each one. The ring is
    calculated from the sun and planet, so it can be larger than z_max.

    Args:
        target_ratio: wanted gear ratio (dimensionless).
        tolerance: allowed ratio error as a fraction of the target
            (0.02 means +/-2 %), limits included.
        planet_counts: numbers of planets to try (counts, each at least 2).
        z_min: fewest teeth allowed on any gear (count).
        z_max: most teeth tried on the sun and planets (count).
        clearance: extra gap required between planet tips, in modules.

    Returns:
        Valid designs sorted by ratio error, then by sun + planet + ring teeth,
        then by number of planets. Empty if nothing qualifies.

    Raises:
        ValueError: if target_ratio is not positive and finite, tolerance is
            negative or not finite, z_min is not positive or z_max < z_min.
    """
    _check_ratio_and_tolerance(target_ratio, tolerance)
    if z_min <= 0:
        raise ValueError("z_min must be positive")
    if z_max < z_min:
        raise ValueError("z_max cannot be smaller than z_min")

    planet_counts = list(planet_counts)  # it is looped over many times
    ranked = []

    for z_sun in range(z_min, z_max + 1):
        low, high = planet_tooth_range(z_sun, target_ratio, tolerance)
        for z_planet in range(max(low, z_min), min(high, z_max) + 1):
            z_ring = ring_teeth(z_sun, z_planet)
            error = abs(gear_ratio(z_sun, z_ring) - target_ratio) / target_ratio
            # isclose keeps designs that sit exactly on the limit but come out
            # a hair above it because of floating point rounding.
            if error > tolerance and not math.isclose(error, tolerance):
                continue

            for n_planets in planet_counts:
                is_valid, _ = validate_design(
                    z_sun, z_planet, z_ring, n_planets, clearance, z_min
                )
                if is_valid:
                    design = PlanetaryDesign(z_sun, z_planet, z_ring, n_planets)
                    # Rounding stops tiny float differences from deciding the
                    # order of designs whose errors are really equal.
                    key = (round(error, 9), z_sun + z_planet + z_ring, n_planets)
                    ranked.append((key, design))

    ranked.sort(key=lambda item: item[0])
    return [design for _, design in ranked]
