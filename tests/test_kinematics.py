"""Tests for gearbox.kinematics.

Expected values come from the hand calculations in section 5 of the guide.
"""

import pytest

from gearbox.kinematics import (
    PlanetaryDesign,
    carrier_speed,
    check_adjacency,
    check_concentric,
    check_equal_spacing,
    check_min_teeth,
    find_designs,
    gear_ratio,
    planet_relative_speed,
    ring_teeth,
    validate_design,
)


# --- gear_ratio ---


@pytest.mark.parametrize(
    "z_sun, z_ring, expected",
    [
        (36, 72, 3.0),  # 1 + 72/36
        (24, 48, 3.0),  # 1 + 48/24
        (20, 41, 3.05),  # 1 + 41/20
        (12, 60, 6.0),  # 1 + 60/12
    ],
)
def test_gear_ratio_matches_hand_calculation(z_sun, z_ring, expected):
    assert gear_ratio(z_sun, z_ring) == pytest.approx(expected)


@pytest.mark.parametrize("z_sun, z_ring", [(0, 72), (-36, 72), (36, 0)])
def test_gear_ratio_rejects_non_positive_teeth(z_sun, z_ring):
    with pytest.raises(ValueError):
        gear_ratio(z_sun, z_ring)


# --- ring_teeth ---


@pytest.mark.parametrize(
    "z_sun, z_planet, expected",
    [(24, 12, 48), (20, 10, 40), (12, 24, 60), (36, 18, 72)],
)
def test_ring_teeth_matches_hand_calculation(z_sun, z_planet, expected):
    assert ring_teeth(z_sun, z_planet) == expected


def test_ring_teeth_rejects_non_positive_teeth():
    with pytest.raises(ValueError):
        ring_teeth(24, 0)


# --- Condition A: concentric ---


@pytest.mark.parametrize(
    "z_sun, z_planet, z_ring",
    [(24, 12, 48), (20, 10, 40), (12, 24, 60), (36, 18, 72)],
)
def test_concentric_passes_when_gears_fit(z_sun, z_planet, z_ring):
    assert check_concentric(z_sun, z_planet, z_ring)


def test_concentric_fails_when_ring_is_one_tooth_too_big():
    assert not check_concentric(20, 10, 41)  # 20 + 20 = 40, not 41


# --- Condition B: equal spacing ---


@pytest.mark.parametrize(
    "z_sun, z_ring, n_planets",
    [
        (24, 48, 3),  # 72 / 3 = 24
        (20, 40, 5),  # 60 / 5 = 12
        (12, 60, 4),  # 72 / 4 = 18
        (36, 72, 3),  # 108 / 3 = 36
        (36, 72, 4),  # 108 / 4 = 27
    ],
)
def test_equal_spacing_passes_when_division_is_exact(z_sun, z_ring, n_planets):
    assert check_equal_spacing(z_sun, z_ring, n_planets)


@pytest.mark.parametrize(
    "z_sun, z_ring, n_planets",
    [
        (24, 48, 5),  # 72 / 5 = 14.4
        (36, 72, 5),  # 108 / 5 = 21.6
    ],
)
def test_equal_spacing_fails_when_division_is_not_exact(z_sun, z_ring, n_planets):
    assert not check_equal_spacing(z_sun, z_ring, n_planets)


def test_equal_spacing_rejects_zero_planets():
    with pytest.raises(ValueError):
        check_equal_spacing(24, 48, 0)


# --- Condition C: adjacency ---


@pytest.mark.parametrize(
    "z_sun, z_planet, n_planets",
    [
        (24, 12, 3),  # 14 < 36 sin60 = 31.2
        (20, 10, 5),  # 12 < 30 sin36 = 17.6
        (36, 18, 3),  # 20 < 54 sin60 = 46.8
        (36, 18, 4),  # 20 < 54 sin45 = 38.2
    ],
)
def test_adjacency_passes_when_planets_are_clear(z_sun, z_planet, n_planets):
    assert check_adjacency(z_sun, z_planet, n_planets)


def test_adjacency_fails_when_planets_overlap():
    assert not check_adjacency(12, 24, 4)  # 26 > 36 sin45 = 25.5


def test_adjacency_fails_when_planets_exactly_touch():
    # 18 + 2 = 20 and (22 + 18) sin30 = 20, so the tips just touch.
    assert not check_adjacency(22, 18, 6)


def test_adjacency_clearance_margin():
    # Gap for 24/12 with 3 planets is 31.18 - 14 = 17.18 modules.
    assert check_adjacency(24, 12, 3, clearance=17.0)
    assert not check_adjacency(24, 12, 3, clearance=18.0)


@pytest.mark.parametrize("n_planets, clearance", [(1, 0.0), (3, -1.0)])
def test_adjacency_rejects_bad_input(n_planets, clearance):
    with pytest.raises(ValueError):
        check_adjacency(24, 12, n_planets, clearance)


# --- Condition D: minimum teeth ---


def test_min_teeth_passes_realistic_design():
    assert check_min_teeth(36, 18, 72)  # smallest gear is exactly 18


def test_min_teeth_fails_small_planet():
    assert not check_min_teeth(24, 12, 48)  # planet has 12 < 18


def test_min_teeth_limit_can_be_changed():
    assert check_min_teeth(24, 12, 48, z_min=12)


# --- validate_design ---


# Rows of the answer key that pass the geometry rules. Some have fewer than 18
# teeth, so z_min is lowered to test the geometry on its own.
@pytest.mark.parametrize(
    "z_sun, z_planet, z_ring, n_planets",
    [(24, 12, 48, 3), (20, 10, 40, 5)],
)
def test_validate_geometry_examples(z_sun, z_planet, z_ring, n_planets):
    result = validate_design(z_sun, z_planet, z_ring, n_planets, z_min=1)
    assert result == (True, [])


@pytest.mark.parametrize("n_planets", [3, 4])
def test_validate_realistic_design(n_planets):
    assert validate_design(36, 18, 72, n_planets) == (True, [])


@pytest.mark.parametrize(
    "z_sun, z_planet, z_ring, n_planets, reason",
    [
        (24, 12, 48, 5, "equal_spacing"),
        (36, 18, 72, 5, "equal_spacing"),
        (20, 10, 41, 3, "concentric"),
        (12, 24, 60, 4, "adjacency"),
    ],
)
def test_validate_reports_the_failed_rule(z_sun, z_planet, z_ring, n_planets, reason):
    result = validate_design(z_sun, z_planet, z_ring, n_planets, z_min=1)
    assert result == (False, [reason])


def test_validate_reports_min_teeth():
    assert validate_design(24, 12, 48, 3) == (False, ["min_teeth"])


def test_validate_reports_every_failed_rule():
    # Planets touch (26 > 25.5) and the 12 tooth sun is below 18.
    assert validate_design(12, 24, 60, 4) == (False, ["adjacency", "min_teeth"])


def test_validate_passes_clearance_through():
    result = validate_design(36, 18, 72, 4, clearance=19.0)  # gap is 18.2
    assert result == (False, ["adjacency"])


def test_validate_rejects_bad_planet_count():
    with pytest.raises(ValueError):
        validate_design(36, 18, 72, 0)


# --- speeds ---


def test_carrier_speed_matches_hand_calculation():
    assert carrier_speed(9000, 3.0) == pytest.approx(3000)  # rpm


def test_carrier_speed_rejects_zero_ratio():
    with pytest.raises(ValueError):
        carrier_speed(9000, 0)


def test_planet_relative_speed_matches_hand_calculation():
    # -(36/18) * (9000 - 3000) = -12000 rpm
    assert planet_relative_speed(9000, 3000, 36, 18) == pytest.approx(-12000)


def test_planet_relative_speed_rejects_zero_teeth():
    with pytest.raises(ValueError):
        planet_relative_speed(9000, 3000, 36, 0)


# --- find_designs ---


def test_find_designs_small_search_matches_hand_calculation():
    # Exactly 3:1 needs z_sun = 2 * z_planet, so with 18 to 36 teeth only
    # 36/18/72 exists. 5 planets fails spacing (108 / 5 = 21.6).
    assert find_designs(3.0, tolerance=0.0, z_max=36) == [
        PlanetaryDesign(36, 18, 72, 3),
        PlanetaryDesign(36, 18, 72, 4),
    ]


def test_find_designs_results_are_valid_and_within_tolerance():
    designs = find_designs(3.0, tolerance=0.02)
    assert designs
    for d in designs:
        assert validate_design(d.z_sun, d.z_planet, d.z_ring, d.n_planets) == (
            True,
            [],
        )
        ratio = gear_ratio(d.z_sun, d.z_ring)
        assert abs(ratio - 3.0) / 3.0 <= 0.02 + 1e-12
        assert d.n_planets in (3, 4, 5)


@pytest.mark.parametrize("z_min", [18, 25])
def test_find_designs_respects_z_min(z_min):
    designs = find_designs(3.0, z_min=z_min)
    assert designs
    assert all(min(d.z_sun, d.z_planet, d.z_ring) >= z_min for d in designs)


def test_find_designs_includes_a_design_exactly_on_the_tolerance():
    # 1 + 194/100 = 2.94, exactly 2 % below 3. (100 + 194) / 3 = 98.
    assert PlanetaryDesign(100, 47, 194, 3) in find_designs(3.0, tolerance=0.02)


def test_find_designs_sorted_by_error_then_teeth():
    designs = find_designs(3.0)
    keys = [
        (
            round(abs(gear_ratio(d.z_sun, d.z_ring) - 3.0), 9),
            d.z_sun + d.z_planet + d.z_ring,
        )
        for d in designs
    ]
    assert keys == sorted(keys)
    assert designs[0] == PlanetaryDesign(36, 18, 72, 3)


def test_find_designs_returns_empty_when_nothing_fits():
    # A ratio of 10 needs z_planet = 4 * z_sun = at least 72, above z_max.
    assert find_designs(10.0, z_max=40) == []


@pytest.mark.parametrize(
    "kwargs",
    [{"tolerance": -0.01}, {"target_ratio": 0}, {"z_min": 50, "z_max": 40}],
)
def test_find_designs_rejects_bad_input(kwargs):
    with pytest.raises(ValueError):
        find_designs(**kwargs)
