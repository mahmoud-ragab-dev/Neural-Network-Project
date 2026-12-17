
import numpy as np


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def tanh(x):
    return np.tanh(x)


def activation_function(x, name):
    if name == "relu":
        return relu(x)
    elif name == "sigmoid":
        return sigmoid(x)
    elif name == "tanh":
        return tanh(x)
    else:
        raise ValueError("Unknown activation function")


def forward_propagation(
    X, weights, biases,
    activation="relu",
    dropout_rate=0.0,
    training=False
):
    activations = [X]
    z_values = []
    dropout_masks = []

    A = X

    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be between 0 and 1")

    for i in range(len(weights)):

        Z = np.dot(A, weights[i]) + biases[i]
        z_values.append(Z)

        if i == len(weights) - 1:
            A = Z
            dropout_masks.append(None)

        else:
            A = activation_function(Z, activation)

            if training and dropout_rate > 0:
                keep_probability = 1 - dropout_rate

                mask = (
                    np.random.rand(*A.shape) < keep_probability
                )

                A = (A * mask) / keep_probability

                dropout_masks.append(mask)
            else:
                dropout_masks.append(None)

        activations.append(A)

    return activations, z_values, dropout_masks
