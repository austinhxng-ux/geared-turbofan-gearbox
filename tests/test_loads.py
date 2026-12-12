"""Tests for gearbox.loads (Step 2a: input torque).

Units: power in W, speed in rad/s (rpm only where the test says so), torque in N*m.
"""

import math

import pytest

from gearbox.loads import input_torque, rpm_to_rad_s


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
