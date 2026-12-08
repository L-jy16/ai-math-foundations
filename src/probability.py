"""확률분포와 안정적인 소프트맥스."""

import numpy as np


def normal_pdf(x, mean: float, variance: float):
    """평균과 분산으로 정규분포의 확률밀도를 계산한다."""
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("variance must be finite and positive")
    return np.exp(-(np.asarray(x) - mean)**2 / (2 * variance)) / np.sqrt(2 * np.pi * variance)


def bernoulli_pmf(p: float):
    """[P(0), P(1)]을 반환한다."""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    return np.array([1 - p, p])


def softmax(logits):
    """최대 로짓을 빼고 지수화하여 정규화한다."""
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 1 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("expected a finite nonempty vector")
    with np.errstate(over="ignore"):
        weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def plot_normal(axis):
    """두 정규분포의 밀도를 겹쳐 그린다."""
    x = np.linspace(-5, 6, 1000)
    for mean, variance in [(0, 1), (2, .5)]:
        axis.plot(x, normal_pdf(x, mean, variance), label=f"N({mean}, {variance})")
    axis.set(xlabel="x", ylabel="Density")
    axis.legend()


def plot_bernoulli(axis):
    """두 베르누이 분포의 확률질량을 비교한다."""
    x = np.arange(2)
    for p, offset in [(.3, -.18), (.7, .18)]:
        axis.bar(x + offset, bernoulli_pmf(p), width=.36, label=f"B({p})")
    axis.set(xlabel="Outcome", ylabel="Probability", xticks=x)
    axis.legend()
