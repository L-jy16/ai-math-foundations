"""최적화 갱신, 수렴과 발산의 검증."""

import unittest
import numpy as np

from src.optimizer import Momentum, VanillaGD


class OptimizerTests(unittest.TestCase):
    """이차 함수의 해석적 갱신과 실제 경로를 비교한다."""

    def test_rates(self):
        """여섯 학습률의 위치와 손실을 해석적 수열과 대조한다."""
        for lr in [.01, .1, .5, .9, 1., 1.1]:
            with self.subTest(lr=lr):
                path, losses = VanillaGD(lr).optimize([5, 5], [1, 1], 100)
                expected = 5 * (1 - 2*lr)**np.arange(101)
                np.testing.assert_allclose(path[:, 0], expected, atol=1e-10)
                np.testing.assert_allclose(losses, 2 * expected**2)
        path, _ = VanillaGD(.1).optimize([5, 5], [1, 1], 100)
        self.assertLessEqual(np.linalg.norm(path[-1]), .1)

    def test_momentum(self):
        """두 번째 스텝부터 이전 속도가 누적되며 호출별로 초기화된다."""
        method = Momentum(.1)
        for _ in range(2):
            path, losses = method.optimize([5, 5], [1, 1], 2)
            np.testing.assert_allclose(path, [[5, 5], [4, 4], [2.3, 2.3]])
            np.testing.assert_allclose(losses, [50, 32, 10.58])
