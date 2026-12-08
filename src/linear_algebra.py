"""2차원 변환, 고유쌍과 저랭크 근사."""

import numpy as np


def unit_circle(samples: int = 100) -> np.ndarray:
    """단위 원의 꼭짓점을 반시계 방향으로 생성한다."""
    if samples < 3:
        raise ValueError("at least three samples are required")
    angles = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def rotation(theta: float) -> np.ndarray:
    """라디안 각도의 반시계 방향 회전 행렬을 반환한다."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def scaling(x: float, y: float) -> np.ndarray:
    """축별 스케일링 행렬을 반환한다."""
    return np.diag([x, y])


def shear(k: float) -> np.ndarray:
    """x 방향 전단 행렬을 반환한다."""
    return np.array([[1, k], [0, 1]])


def polygon_area(points: np.ndarray) -> float:
    """신발끈 공식으로 면적을 구한다."""
    x, y = np.asarray(points).T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def plot_transforms(figure):
    """한 Figure에 원과 각 변환 결과를 겹쳐 그리고 면적을 검증한다."""
    circle = unit_circle()
    metrics = {}
    for axis, (name, matrix) in zip(figure.subplots(1, 3), [
        ("Rotation", rotation(np.pi / 4)), ("Scaling", scaling(2, .5)),
        ("Shear", shear(1))
    ]):
        transformed = circle @ matrix.T
        for points, label in [(circle, "Original"), (transformed, "Transformed")]:
            axis.plot(*np.vstack((points, points[0])).T, label=label)
        axis.set(title=name, aspect="equal")
        axis.legend()
        determinant = float(np.linalg.det(matrix))
        ratio = polygon_area(transformed) / polygon_area(circle)
        metrics[name] = dict(determinant=determinant, area_ratio=ratio,
                             relative_error=abs(ratio / abs(determinant) - 1))
    return metrics


def power_iteration(matrix, tolerance: float = 1e-8, max_iterations: int = 1000,
                    initial=None):
    """실수 행렬의 지배 고유쌍을 Rayleigh 몫과 잔차로 추정한다."""
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or not matrix.size or not np.isfinite(matrix).all()
            or tolerance <= 0 or max_iterations < 1):
        raise ValueError("expected a finite square matrix and positive iteration limits")
    vector = np.random.normal(size=len(matrix)) if initial is None else np.asarray(initial, dtype=float)
    if vector.shape != (len(matrix),) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError("expected a finite nonzero initial vector")
    vector = vector / np.linalg.norm(vector)
    for count in range(1, max_iterations + 1):
        product = matrix @ vector
        norm = np.linalg.norm(product)
        if norm == 0:
            return 0., vector, count, not np.any(matrix)
        vector = product / norm
        product = matrix @ vector
        value = float(vector @ product)
        if np.linalg.norm(product - value * vector) <= tolerance * max(1., np.linalg.norm(matrix)):
            return value, vector, count, True
    return value, vector, count, False


def verify_eigenpair(matrix, value, vector):
    """eig 기준 상대 오차와 부호 불변 방향 유사도를 반환한다."""
    values, vectors = np.linalg.eig(matrix)
    index = np.argmax(np.abs(values))
    reference = values[index]
    return dict(relative_error=float(abs(value - reference) / (abs(reference) or 1)),
                alignment=float(abs(np.vdot(vectors[:, index], vector))),
                residual=float(np.linalg.norm(matrix @ vector - value * vector)))


def compress_image(image, k: int):
    """얇은 SVD의 상위 k 성분을 보관한다."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("expected a finite grayscale image")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    u, s, vt = np.linalg.svd(image, full_matrices=False)
    return u[:, :k], s[:k], vt[:k]


def restore_image(factors):
    """U, s, Vᵀ로 이미지를 복원한다."""
    u, s, vt = factors
    return (u * s) @ vt


def plot_svd(figure, image):
    """원본과 요청별 복원 결과, 실제 저장량과 RMSE를 비교한다."""
    axes = figure.subplots(1, 4)
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    metrics = {"original_values": int(image.size), "reconstructions": []}
    for axis, k in zip(axes[1:], (10, 50, 100)):
        factors = compress_image(image, k)
        reconstructed = restore_image(factors)
        effective = len(factors[1])
        axis.imshow(reconstructed, cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"k={k} (used {effective})")
        metrics["reconstructions"].append(dict(requested=k, effective=effective,
            values=sum(part.size for part in factors),
            rmse=float(np.sqrt(np.mean((image - reconstructed) ** 2)))))
    for axis in axes:
        axis.axis("off")
    return metrics
