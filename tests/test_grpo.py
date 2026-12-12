"""GRPO advantages (M7): relative to the question's own group; no signal when every answer scored the same."""

import pytest

from nanosql.pretrained.grpo import advantages


def test_three_of_eight_right():
    a = advantages([1, 1, 1, 0, 0, 0, 0, 0])
    assert a[0] == pytest.approx(1.29, abs=0.01) and a[-1] == pytest.approx(-0.77, abs=0.01)
    assert sum(a) == pytest.approx(0, abs=1e-6)  # pushes up exactly as much as it pushes down


@pytest.mark.parametrize("rw", [[1] * 8, [0] * 8])
def test_all_same_is_no_signal(rw):
    assert advantages(rw) is None
