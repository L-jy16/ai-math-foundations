"""추가 과제의 해석적 기준을 검증한다."""

import unittest
import numpy as np

from src.bonus import adam, cross_entropy, entropy, kl_divergence, newton


class BonusTests(unittest.TestCase):
    """업데이트와 정보량 항등식을 검증한다."""

    def test_adam(self):
        """첫 갱신은 각 좌표의 그래디언트 부호에 맞춰 진행된다."""
        path = adam([5, -4], lambda x: 2*x, 1, lr=.1)
        np.testing.assert_allclose(path[1], [4.9, -3.9])

    def test_newton(self):
        """양의 정부호 이차 함수는 한 스텝에 최소점에 도달한다."""
        weights = np.array([1, 10])
        path = newton([5, 5], lambda x: 2*weights*x, lambda x: np.diag(2*weights), 1)
        np.testing.assert_allclose(path[1], [0, 0])

    def test_information(self):
        """KL 항등식, 동일 분포 및 영 확률 경계를 검증한다."""
        p, q = [.2, .8], [.6, .4]
        self.assertAlmostEqual(entropy([.5, .5]), np.log(2))
        self.assertEqual(kl_divergence(p, p), 0)
        self.assertGreater(kl_divergence(p, q), 0)
        self.assertAlmostEqual(cross_entropy(p, q), entropy(p) + kl_divergence(p, q))
        self.assertTrue(np.isinf(cross_entropy(p, [0, 1])))
