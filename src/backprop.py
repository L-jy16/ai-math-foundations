"""고정 2층 신경망의 순전파, 손계산 검증과 역전파."""

import numpy as np

from .calculus import gradient

X = np.array([1., 0.])
TARGET = 1
PARAMETERS = {"w1": np.array([[.1, .2], [.3, .4]]), "b1": np.zeros(2),
              "w2": np.array([.5, .6]), "b2": np.array(0.)}


def sigmoid(z):
    """오버플로를 피하며 시그모이드를 계산한다."""
    return np.exp(-np.logaddexp(0, -np.asarray(z, dtype=float)))


def forward(x, parameters, target):
    """은닉층·출력층을 계산하고 BCE를 로짓에서 안정적으로 평가한다."""
    if target not in (0, 1):
        raise ValueError("target must be binary")
    z1 = parameters["w1"] @ x + parameters["b1"]
    a1 = sigmoid(z1)
    z2 = parameters["w2"] @ a1 + parameters["b2"]
    prediction = sigmoid(z2)
    loss = np.logaddexp(0, (1 - 2 * target) * z2)
    return dict(z1=z1, a1=a1, z2=z2, y_pred=prediction, loss=loss)


def backward(x, parameters, target, values):
    """시그모이드와 BCE에 연쇄 법칙을 적용한다."""
    prediction = values["y_pred"]
    a1 = values["a1"]
    dy_pred = -1 / prediction if target == 1 else 1 / (1 - prediction)
    dz2 = prediction - target
    da1 = dz2 * parameters["w2"]
    dz1 = da1 * a1 * (1 - a1)
    return dict(dy_pred=dy_pred, dz2=dz2, w2=dz2 * a1, da1=da1, dz1=dz1,
                w1=np.outer(dz1, x), b1=dz1, b2=dz2)


def gradient_check(x, parameters, target):
    """각 파라미터를 중심차분으로 검증하고 최대 절대 오차를 반환한다."""
    analytical = backward(x, parameters, target, forward(x, parameters, target))
    errors = {}
    for name, parameter in parameters.items():
        def perturbed_loss(flat):
            """현재 파라미터 하나만 바꿔 손실을 평가한다."""
            varied = dict(parameters, **{name: flat.reshape(parameter.shape)})
            return forward(x, varied, target)["loss"]

        numerical = gradient(perturbed_loss, parameter.ravel()).reshape(parameter.shape)
        errors[name] = float(np.max(np.abs(numerical - analytical[name])))
    return errors
