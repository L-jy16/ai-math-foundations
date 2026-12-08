"""변환, 고유쌍, 저랭크 근사 검증."""

import unittest

import numpy as np

from src import linear_algebra as la


class LinearAlgebraTests(unittest.TestCase):
    """기하학 및 분해 연산을 검증한다."""

    def test_transforms_and_area(self):
        """기저 벡터 변환과 독립 면적비를 비교한다."""
        np.testing.assert_allclose(la.rotation(np.pi/2) @ [1, 0], [0, 1], atol=1e-12)
        np.testing.assert_allclose(la.scaling(2, .5) @ [1, 1], [2, .5])
        np.testing.assert_allclose(la.shear(2) @ [1, 1], [3, 1])
        circle = la.unit_circle()
        for matrix in (la.rotation(.3), la.scaling(2, .5), la.shear(2), la.scaling(-2, .7)):
            ratio = la.polygon_area(circle @ matrix.T) / la.polygon_area(circle)
            self.assertLessEqual(abs(ratio / abs(np.linalg.det(matrix)) - 1), .01)

    def test_power_iteration(self):
        """음수 지배 고유값과 부호 불변 고유벡터 비교를 포함한다."""
        for matrix in (np.array([[4., 1.], [1., 3.]]), np.diag([-4., 2.])):
            value, vector, _, converged = la.power_iteration(matrix, initial=[1, 1])
            self.assertTrue(converged)
            result = la.verify_eigenpair(matrix, value, -vector)
            self.assertLessEqual(result["relative_error"], .05)
            self.assertGreater(result["alignment"], .999)
            self.assertLess(result["residual"], 1e-6)

    def test_svd(self):
        """유효 k, 전체 복원, 순위 제한과 상대 오차를 확인한다."""
        image = np.random.default_rng(42).random((64, 64))
        factors = la.compress_image(image, 100)
        self.assertEqual(len(factors[1]), 64)
        restored = la.restore_image(factors)
        self.assertEqual(restored.shape, image.shape)
        np.testing.assert_allclose(restored, image, atol=1e-12)
        self.assertLess(np.linalg.norm(image - la.restore_image(la.compress_image(image, 50))),
                        np.linalg.norm(image - la.restore_image(la.compress_image(image, 10))))
        self.assertEqual(len(la.compress_image(np.eye(128), 100)[1]), 100)
