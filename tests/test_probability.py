"""분포와 softmax 검증."""

import unittest
import numpy as np

from src.probability import bernoulli_pmf, normal_pdf, softmax


class ProbabilityTests(unittest.TestCase):
    """기준값과 수치 안정성을 확인한다."""

    def test_distributions(self):
        """밀도의 기준점과 확률질량의 합을 검증한다."""
        self.assertAlmostEqual(normal_pdf(2, 2, .5), 1/np.sqrt(np.pi))
        np.testing.assert_allclose(bernoulli_pmf(.3), [.7, .3])
        np.testing.assert_allclose(bernoulli_pmf(.7), [.3, .7])

    def test_softmax(self):
        """큰 로짓에서도 이동 불변성과 정규화가 유지된다."""
        result = softmax([10000, 10001, 10002])
        self.assertLessEqual(abs(result.sum()-1), 1e-6)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result, softmax([0, 1, 2]))
        np.testing.assert_array_equal(softmax([-1e308, 1e308]), [0, 1])
