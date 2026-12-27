import numpy as np
from modules.forward import forward_propagation

X = np.array([[1.0, 2.0, 3.0]])

weights = [
    np.array([[0.1, 0.2],
              [0.3, 0.4],
              [0.5, 0.6]]),

    np.array([[0.2, 0.3],
              [0.4, 0.5]]),

    np.array([[0.6, 0.7],
              [0.8, 0.9]])
]

biases = [
    np.zeros((1, 2)),
    np.zeros((1, 2)),
    np.zeros((1, 2))
]

activations, z_values, dropout_masks = forward_propagation(
    X, weights, biases, activation="relu"
)

for i, layer in enumerate(activations):
    print(f"Layer {i}:")
    print(layer)
