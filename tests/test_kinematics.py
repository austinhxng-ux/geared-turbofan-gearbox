"""Tests for gearbox.kinematics.

Expected values come from the hand calculations in section 5 of the guide.
"""

import pytest

from gearbox.kinematics import gear_ratio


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
