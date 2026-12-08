"""Adam, Newton 및 이산 정보량의 추가 실험."""

import numpy as np


def adam(start, grad, steps, lr=.1, beta1=.9, beta2=.999, epsilon=1e-8):
    """편향 보정된 1차·2차 모멘트로 좌표별 학습률을 조절한다."""
    if steps < 0 or lr <= 0 or epsilon <= 0 or not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
        raise ValueError("invalid Adam settings")
    x = np.array(start, dtype=float)
    m, v = np.zeros_like(x), np.zeros_like(x)
    history = [x]
    for t in range(1, steps + 1):
        g = grad(x)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        x = x - lr * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + epsilon)
        history.append(x)
    return np.asarray(history)


def newton(start, grad, hessian, steps):
    """H Δx=∇f를 풀고 Δx를 빼서 Newton 경로를 계산한다."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    x = np.array(start, dtype=float)
    history = [x]
    for _ in range(steps):
        x = x - np.linalg.solve(hessian(x), grad(x))
        history.append(x)
    return np.asarray(history)


def distribution(values):
    """유한하고 정규화된 확률 벡터를 확인한다."""
    vector = np.asarray(values, dtype=float)
    if (vector.ndim != 1 or not vector.size or not np.isfinite(vector).all()
            or np.any(vector < 0) or not np.isclose(vector.sum(), 1, rtol=0, atol=1e-10)):
        raise ValueError("expected a normalized probability vector")
    return vector


def cross_entropy(p, q):
    """H(p,q)=-Σ p log q를 nat 단위로 계산한다."""
    p, q = distribution(p), distribution(q)
    if p.shape != q.shape:
        raise ValueError("distributions must have the same shape")
    positive = p > 0
    if np.any(q[positive] == 0):
        return float("inf")
    return float(-p[positive] @ np.log(q[positive]))


def entropy(p):
    """H(p)=-Σ p log p를 계산한다."""
    return cross_entropy(p, p)


def kl_divergence(p, q):
    """KL(p||q)=H(p,q)-H(p)를 계산한다."""
    return cross_entropy(p, q) - entropy(p)
