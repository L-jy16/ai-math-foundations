"""고정 예제의 손계산과 중심차분 검증."""

import unittest

import numpy as np

from src import backprop as bp


class BackpropTests(unittest.TestCase):
    """순전파와 역전파의 숫자 및 차원을 검증한다."""

    def test_manual_checkpoints(self):
        """독립 손계산 표의 각 체크포인트를 네 자리까지 대조한다."""
        values = bp.forward(bp.X, bp.PARAMETERS, bp.TARGET)
        actual = {**values, **bp.backward(bp.X, bp.PARAMETERS, bp.TARGET, values)}
        manual = dict(z1=[.1000, .3000], a1=[.5250, .5744], z2=.6072,
                      y_pred=.6473, loss=.4350, dy_pred=-1.5449, dz2=-.3527,
                      w2=[-.1852, -.2026], da1=[-.1764, -.2116],
                      dz1=[-.0440, -.0517], w1=[[-.0440, 0], [-.0517, 0]],
                      b1=[-.0440, -.0517], b2=-.3527)
        for name, expected in manual.items():
            with self.subTest(name=name):
                self.assertEqual(np.shape(actual[name]), np.shape(expected))
                np.testing.assert_array_equal(np.round(actual[name], 4), expected)

    def test_gradient_check(self):
        """모든 가중치와 편향이 중심차분과 일치하는지 확인한다."""
        errors = bp.gradient_check(bp.X, bp.PARAMETERS, bp.TARGET)
        self.assertLess(max(errors.values()), 1e-7)
