"""전체 실험을 실행하고 PNG 및 JSON 증거를 생성한다."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import backprop, bonus, calculus, linear_algebra, optimizer, probability


def save(figure, name):
    """PNG를 저장하고 피겨를 닫는다."""
    figure.tight_layout()
    figure.savefig(ROOT / "outputs" / f"{name}.png", dpi=150)
    plt.close(figure)


def synthetic_image(size):
    """파일과 외부 라이선스 없이 재생성 가능한 그레이스케일 이미지를 만든다."""
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    rng = np.random.default_rng(42)
    return np.clip(.42 + .23 * np.sin(12*x*y) + .22*(x*x+y*y < .42)
                   + .07*rng.normal(size=x.shape), 0, 1)


def summarize(history):
    """첫 반경 도달 시점과 최종 상태의 지표를 반환한다."""
    path, losses = history
    radii = np.linalg.norm(path, axis=1)
    crossings = np.flatnonzero(radii <= .1)
    return dict(iterations=len(path)-1, first_radius_hit=int(crossings[0]) if crossings.size else None,
                final_position=path[-1].tolist(), distance=float(radii[-1]), loss=float(losses[-1]))


def run_optimization():
    """동일 조건의 옵티마이저와 학습률 실험을 저장한다."""
    metrics = {}
    for name, weights, lr in [("sphere", [1, 1], .1), ("ellipse", [1, 10], .08),
                              ("ellipse_pdf", [1, 10], .05)]:
        histories = {type(method).__name__: method.optimize([5, 5], weights, 100)
                     for method in (optimizer.VanillaGD(lr), optimizer.Momentum(lr))}
        figure = plt.figure(figsize=(10, 4))
        optimizer.plot_paths(figure, weights, histories)
        save(figure, name)
        metrics[name] = dict(lr=lr, runs={key: summarize(value) for key, value in histories.items()})
    figure, (coord_axis, loss_axis) = plt.subplots(1, 2, figsize=(10, 4))
    metrics["rates"] = {}
    for lr in (.01, .1, .5, .9, 1., 1.1):
        path, losses = optimizer.VanillaGD(lr).optimize([5, 5], [1, 1], 100)
        metrics["rates"][str(lr)] = summarize((path, losses))
        coord_axis.plot(path[:21, 0], label=str(lr))
        loss_axis.semilogy(np.maximum(losses, 1e-32), label=str(lr))
    coord_axis.set(xlabel="Iteration", ylabel="Signed x", yscale="symlog")
    loss_axis.set(xlabel="Iteration", ylabel="Loss (floor 1e-32)")
    for axis in (coord_axis, loss_axis):
        axis.legend(title="lr")
    save(figure, "learning_rates")
    return metrics


def run_bonus():
    """타원형 함수의 추가 옵티마이저와 정보 이론 실험을 실행한다."""
    weights = np.array([1, 10])
    start, lr, steps = [5, 5], .08, 100

    def analytical_gradient(x):
        """타원형 함수의 해석적 그래디언트."""
        return 2 * weights * x

    def analytical_hessian(x):
        """타원형 함수의 상수 헤시안."""
        return np.diag(2 * weights)

    histories = {type(method).__name__: method.optimize(start, weights, steps)
                 for method in (optimizer.VanillaGD(lr), optimizer.Momentum(lr))}
    for name, path in [
        ("Adam", bonus.adam(start, analytical_gradient, steps, lr=lr)),
        ("Newton", bonus.newton(start, analytical_gradient, analytical_hessian, steps))
    ]:
        histories[name] = path, path**2 @ weights
    figure = plt.figure(figsize=(10, 4))
    optimizer.plot_paths(figure, weights, histories)
    save(figure, "bonus_optimizers")
    p, q = [.2, .8], [.6, .4]
    return dict(optimizers={name: summarize(history) for name, history in histories.items()},
                entropy=bonus.entropy(p), cross_entropy=bonus.cross_entropy(p, q),
                kl=bonus.kl_divergence(p, q))


def main():
    """전체 실험을 실행한다."""
    np.random.seed(42)
    (ROOT / "outputs").mkdir(exist_ok=True)
    figure = plt.figure(figsize=(10, 4))
    metrics = {"transforms": linear_algebra.plot_transforms(figure)}
    save(figure, "transforms")
    matrix = np.array([[4., 1.], [1., 3.]])
    value, vector, iterations, converged = linear_algebra.power_iteration(matrix)
    metrics["power"] = dict(value=value, vector=vector.tolist(), iterations=iterations,
                            converged=converged, **linear_algebra.verify_eigenpair(matrix, value, vector))
    for size in (64, 128):
        figure = plt.figure(figsize=(10, 3))
        metrics[f"svd_{size}"] = linear_algebra.plot_svd(figure, synthetic_image(size))
        save(figure, f"svd_{size}")
    figure, axis = plt.subplots()
    calculus.plot_gradient(axis)
    save(figure, "gradient")
    metrics["derivative"] = calculus.central_difference(lambda x: x*x, 3)
    values = backprop.forward(backprop.X, backprop.PARAMETERS, backprop.TARGET)
    derivatives = backprop.backward(backprop.X, backprop.PARAMETERS, backprop.TARGET, values)
    metrics["backprop"] = {key: np.asarray(value).tolist() for key, value in {**values, **derivatives}.items()}
    metrics["gradient_check"] = backprop.gradient_check(backprop.X, backprop.PARAMETERS, backprop.TARGET)
    metrics["optimization"] = run_optimization()
    metrics["bonus"] = run_bonus()
    for name, plot in [("normal", probability.plot_normal), ("bernoulli", probability.plot_bernoulli)]:
        figure, axis = plt.subplots()
        plot(axis)
        save(figure, name)
    sample = probability.softmax([10000, 10001, 10002])
    metrics["softmax"] = dict(values=sample.tolist(), sum_error=float(abs(sample.sum()-1)))
    (ROOT / "outputs" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("Saved figures and metrics to outputs/")


if __name__ == "__main__":
    main()
