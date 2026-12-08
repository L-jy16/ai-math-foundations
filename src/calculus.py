"""중심차분과 등고선 실험."""

import numpy as np


def central_difference(function, x: float, step: float = 1e-5) -> float:
    """[f(x+h)-f(x-h)]/(2h)로 1변수 도함수를 추정한다."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    return float((function(x + step) - function(x - step)) / (2 * step))


def gradient(function, point, step: float = 1e-5) -> np.ndarray:
    """각 좌표 방향의 중심차분으로 그래디언트를 계산한다."""
    point = np.asarray(point, dtype=float)
    if point.ndim != 1 or not point.size:
        raise ValueError("point must be a nonempty vector")
    return np.array([central_difference(lambda shift: function(point + shift * axis), 0, step)
                     for axis in np.eye(point.size)])


def plot_gradient(axis):
    """등고선 위의 여러 점에 그래디언트를 그린다."""
    x, y = np.meshgrid(np.linspace(-3, 3, 121), np.linspace(-3, 3, 121))
    axis.contour(x, y, x*x + y*y, levels=[1, 2, 4, 5, 8])
    points = np.array([[1, 0], [1, 1], [-1, 1], [-2, 0], [0, -2]])
    arrows = np.array([gradient(lambda p: p @ p, point) for point in points])
    axis.quiver(*points.T, *arrows.T, angles="xy", scale_units="xy", scale=5)
    axis.set(xlabel="x", ylabel="y", aspect="equal", title="Gradient and level curves")
