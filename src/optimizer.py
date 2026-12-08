"""경사하강법과 모멘텀 실험."""

import numpy as np


class VanillaGD:
    """현재 그래디언트로 위치를 갱신한다."""

    def __init__(self, lr: float):
        """양의 유한한 학습률을 받는다."""
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        self.lr = lr

    def optimize(self, start, weights, steps: int):
        """이차 함수의 위치와 손실 이력을 초기 상태부터 반환한다."""
        point = np.asarray(start, dtype=float).copy()
        weights = np.asarray(weights, dtype=float)
        if (point.shape != (2,) or weights.shape != point.shape or steps < 0
                or not np.isfinite(point).all() or not np.isfinite(weights).all()
                or np.any(weights <= 0)):
            raise ValueError("expected two finite coordinates, positive weights and nonnegative steps")
        velocity = np.zeros_like(point)
        path = [point.copy()]
        for _ in range(steps):
            velocity = self.accumulate(velocity, 2 * weights * point)
            point = point - self.lr * velocity
            path.append(point)
        path = np.asarray(path)
        return path, (path ** 2) @ weights

    def accumulate(self, velocity, gradient):
        """현재 그래디언트를 반환한다."""
        return gradient


class Momentum(VanillaGD):
    """이전 갱신 방향을 beta만큼 유지한다."""

    def __init__(self, lr: float, beta: float = .9):
        """학습률과 감쇠 계수를 설정한다."""
        super().__init__(lr)
        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")
        self.beta = beta

    def accumulate(self, velocity, gradient):
        """v(t+1)=beta*v(t)+gradient를 계산한다."""
        return self.beta * velocity + gradient


def plot_paths(figure, weights, histories):
    """등고선 경로와 반복별 손실을 나란히 그린다."""
    path_axis, loss_axis = figure.subplots(1, 2)
    x, y = np.meshgrid(np.linspace(-6, 6, 150), np.linspace(-6, 6, 150))
    path_axis.contour(x, y, weights[0]*x*x + weights[1]*y*y, levels=12, alpha=.5)
    for name, (path, losses) in histories.items():
        path_axis.plot(*path.T, "o--", markersize=2, label=name)
        loss_axis.semilogy(np.maximum(losses, 1e-32), label=name)
    path_axis.set(xlabel="x", ylabel="y", aspect="equal")
    loss_axis.set(xlabel="Iteration", ylabel="Loss (floor 1e-32)")
    for axis in (path_axis, loss_axis):
        axis.legend()
