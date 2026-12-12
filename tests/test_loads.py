"""Tests for gearbox.loads (Step 2a: input torque, Step 2b: carrier and ring torque,
Step 2c: pitch radius and tooth force).

Units: power in W, speed in rad/s (rpm only where the test says so), torque in N*m.
"""

import math

import pytest

from gearbox.kinematics import gear_ratio
from gearbox.loads import (
    carrier_torque,
    input_torque,
    pitch_radius,
    ring_torque,
    rpm_to_rad_s,
    sun_planet_tooth_force,
)


# --- rpm_to_rad_s ---


def test_rpm_to_rad_s_one_revolution_per_second():
    # 60 rpm = 1 rev/s = 2*pi rad/s
    assert rpm_to_rad_s(60) == pytest.approx(2 * math.pi)


def test_rpm_to_rad_s_9000_rpm():
    # 9000 * 2*pi / 60 = 300*pi = 942.48 rad/s
    assert rpm_to_rad_s(9000) == pytest.approx(300 * math.pi)
    assert rpm_to_rad_s(9000) == pytest.approx(942.48, abs=0.005)


def test_rpm_to_rad_s_zero():
    assert rpm_to_rad_s(0) == 0


def test_rpm_to_rad_s_keeps_the_sign_for_reverse_rotation():
    assert rpm_to_rad_s(-60) == pytest.approx(-2 * math.pi)


# --- input_torque ---


def test_input_torque_simple_case():
    # 1000 W / 100 rad/s = 10 N*m
    assert input_torque(1000, 100) == pytest.approx(10)


def test_input_torque_25_mw_at_9000_rpm():
    # 25e6 / (9000 * 2*pi / 60) ≈ 26525.82 N*m
    assert input_torque(25e6, rpm_to_rad_s(9000)) == pytest.approx(26525.82)


def test_input_torque_doubles_when_speed_halves():
    # Same power at half the speed needs twice the torque.
    assert input_torque(1000, 50) == pytest.approx(2 * input_torque(1000, 100))


@pytest.mark.parametrize("speed_rad_s", [0, -942.48])
def test_input_torque_rejects_non_positive_speed(speed_rad_s):
    with pytest.raises(ValueError, match="speed"):
        input_torque(25e6, speed_rad_s)


@pytest.mark.parametrize("power_W", [0, -25e6])
def test_input_torque_rejects_non_positive_power(power_W):
    with pytest.raises(ValueError, match="power"):
        input_torque(power_W, 942.48)


# --- carrier_torque and ring_torque (sun input, ring fixed) ---
# Hand calculation for 25 MW at 9,000 rpm and ratio 3.0:
#   sun torque     = 25e6 / (9000 * 2*pi / 60)  ≈ 26525.82 N*m
#   carrier torque = 26525.82 * 3               ≈ 79577.47 N*m
#   ring torque    = 26525.82 * (3 - 1)         ≈ 53051.65 N*m


def test_carrier_torque_25_mw_at_9000_rpm_ratio_3():
    sun_torque = input_torque(25e6, rpm_to_rad_s(9000))
    assert carrier_torque(sun_torque, 3.0) == pytest.approx(79577.47)


def test_ring_torque_25_mw_at_9000_rpm_ratio_3():
    sun_torque = input_torque(25e6, rpm_to_rad_s(9000))
    assert ring_torque(sun_torque, 3.0) == pytest.approx(53051.65)


def test_carrier_and_ring_torque_simple_case():
    # 100 N*m at ratio 3: carrier 100 * 3 = 300, ring 100 * (3 - 1) = 200
    assert carrier_torque(100, 3.0) == pytest.approx(300)
    assert ring_torque(100, 3.0) == pytest.approx(200)


@pytest.mark.parametrize(
    "ratio", [1.5, 3.0, 5.0, gear_ratio(36, 72)]  # 36/18/72 design from Step 1
)
def test_input_plus_ring_equals_carrier(ratio):
    sun_torque = 26525.82
    assert sun_torque + ring_torque(sun_torque, ratio) == pytest.approx(
        carrier_torque(sun_torque, ratio)
    )


@pytest.mark.parametrize("sun_torque_Nm", [0, -26525.82])
def test_carrier_and_ring_torque_reject_non_positive_torque(sun_torque_Nm):
    with pytest.raises(ValueError, match="torque"):
        carrier_torque(sun_torque_Nm, 3.0)
    with pytest.raises(ValueError, match="torque"):
        ring_torque(sun_torque_Nm, 3.0)


@pytest.mark.parametrize("ratio", [1.0, 0.5, 0, -3.0])
def test_carrier_and_ring_torque_reject_ratio_of_one_or_less(ratio):
    with pytest.raises(ValueError, match="ratio"):
        carrier_torque(26525.82, ratio)
    with pytest.raises(ValueError, match="ratio"):
        ring_torque(26525.82, ratio)


# --- non-finite input (nan and inf pass a plain "<= 0" check) ---

NON_FINITE = [float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("bad", NON_FINITE)
def test_input_torque_rejects_non_finite_power(bad):
    with pytest.raises(ValueError, match="power"):
        input_torque(bad, 942.48)


@pytest.mark.parametrize("bad", NON_FINITE)
def test_input_torque_rejects_non_finite_speed(bad):
    with pytest.raises(ValueError, match="speed"):
        input_torque(25e6, bad)  # inf speed would silently give 0 N*m


@pytest.mark.parametrize("bad", NON_FINITE)
def test_carrier_and_ring_torque_reject_non_finite_torque(bad):
    with pytest.raises(ValueError, match="torque"):
        carrier_torque(bad, 3.0)
    with pytest.raises(ValueError, match="torque"):
        ring_torque(bad, 3.0)


@pytest.mark.parametrize("bad", NON_FINITE)
def test_carrier_and_ring_torque_reject_non_finite_ratio(bad):
    with pytest.raises(ValueError, match="ratio"):
        carrier_torque(26525.82, bad)
    with pytest.raises(ValueError, match="ratio"):
        ring_torque(26525.82, bad)


# --- pitch_radius (module in metres: 5 mm = 0.005 m) ---


@pytest.mark.parametrize(
    "teeth, expected",
    [
        (36, 0.09),  # sun:    0.005 * 36 / 2
        (18, 0.045),  # planet: 0.005 * 18 / 2
        (72, 0.18),  # ring:   0.005 * 72 / 2
    ],
)
def test_pitch_radius_matches_hand_calculation(teeth, expected):
    assert pitch_radius(0.005, teeth) == pytest.approx(expected)


@pytest.mark.parametrize(
    "module_m, teeth, word",
    [
        (0, 36, "module"),
        (-0.005, 36, "module"),
        (float("nan"), 36, "module"),
        (float("inf"), 36, "module"),
        (0.005, 0, "teeth"),
        (0.005, -18, "teeth"),
    ],
)
def test_pitch_radius_rejects_bad_input(module_m, teeth, word):
    with pytest.raises(ValueError, match=word):
        pitch_radius(module_m, teeth)


# --- sun_planet_tooth_force: W_t = T_sun / (N * r_sun) ---


def test_sun_planet_tooth_force_36_18_72_with_three_planets():
    # Hand calculation, 25 MW at 9,000 rpm, 5 mm module:
    #   T_sun = 26525.82 N*m, r_sun = 0.005 * 36 / 2 = 0.09 m
    #   W_t   = 26525.82 / (3 * 0.09) ≈ 98243.79 N ≈ 98.2 kN
    t_sun = input_torque(25e6, rpm_to_rad_s(9000))
    assert sun_planet_tooth_force(t_sun, 3, 0.005, 36) == pytest.approx(98243.79)


def test_total_tooth_force_does_not_depend_on_planet_count():
    # The sun torque is just shared out: N * W_t = T_sun / r_sun
    # = 1000 N*m / 0.09 m = 11111.1 N for every N.
    for n_planets in (2, 3, 4, 5):
        w_t = sun_planet_tooth_force(1000, n_planets, 0.005, 36)
        assert n_planets * w_t == pytest.approx(1000 / 0.09)


def test_planet_forces_reproduce_the_carrier_torque():
    # Each planet pushes its carrier pin with 2 * W_t at the carrier radius
    # a = r_sun + r_planet = 0.09 + 0.045 = 0.135 m, so
    #   3 * 2 * 98243.79 * 0.135 ≈ 79577.47 N*m = carrier_torque(T_sun, 3.0)
    t_sun = input_torque(25e6, rpm_to_rad_s(9000))
    w_t = sun_planet_tooth_force(t_sun, 3, 0.005, 36)
    assert 3 * 2 * w_t * 0.135 == pytest.approx(carrier_torque(t_sun, 3.0))


@pytest.mark.parametrize(
    "z_sun, z_planet, z_ring, n_planets, module_m",
    [
        (36, 18, 72, 3, 0.005),
        (40, 20, 80, 5, 0.004),  # (40 + 80) / 5 = 24, so spacing works
        (38, 19, 76, 3, 0.006),  # (38 + 76) / 3 = 38, so spacing works
    ],
)
def test_tooth_force_cross_check_holds_for_other_designs(
    z_sun, z_planet, z_ring, n_planets, module_m
):
    t_sun = 26525.82
    w_t = sun_planet_tooth_force(t_sun, n_planets, module_m, z_sun)
    carrier_radius = pitch_radius(module_m, z_sun) + pitch_radius(module_m, z_planet)
    expected = carrier_torque(t_sun, gear_ratio(z_sun, z_ring))
    assert n_planets * 2 * w_t * carrier_radius == pytest.approx(expected)


@pytest.mark.parametrize(
    "args, word",
    [
        ((0, 3, 0.005, 36), "torque"),
        ((-1000, 3, 0.005, 36), "torque"),
        ((float("nan"), 3, 0.005, 36), "torque"),
        ((float("inf"), 3, 0.005, 36), "torque"),
        ((1000, 1, 0.005, 36), "n_planets"),
        ((1000, 0, 0.005, 36), "n_planets"),
        ((1000, 3, 0, 36), "module"),
        ((1000, 3, -0.005, 36), "module"),
        ((1000, 3, 0.005, 0), "teeth"),
        ((1000, 3, 0.005, -36), "teeth"),
    ],
)
def test_sun_planet_tooth_force_rejects_bad_input(args, word):
    with pytest.raises(ValueError, match=word):
        sun_planet_tooth_force(*args)
