"""중심차분과 그래디언트 검증."""

import unittest
import numpy as np

from src.calculus import central_difference, gradient


class CalculusTests(unittest.TestCase):
    """해석적 값과 수치적 값을 비교한다."""

    def test_central_difference(self):
        """x=3에서 제곱 함수의 기울기는 6이다."""
        self.assertLessEqual(abs(central_difference(lambda x: x*x, 3) - 6), 1e-4)

    def test_gradient(self):
        """그래디언트는 등고선 접선과 수직이다."""
        result = gradient(lambda p: p @ p, [2, -1])
        np.testing.assert_allclose(result, [4, -2], atol=1e-8)
        self.assertAlmostEqual(result @ [1, 2], 0, places=8)
