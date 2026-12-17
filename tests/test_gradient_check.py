
import numpy as np

from modules.forward import forward_propagation

from modules.backpropagation import (
    mean_squared_error,
    backpropagation,
    numerical_gradient_check
)

X = np.array([[1.0, 2.0, 3.0]])

y = np.array([[2.5, 3.0]])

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

# Forward propagation
activations, z_values = forward_propagation(
    X, weights, biases, activation="relu"
)

# Analytical gradients
analytical_w, analytical_b = backpropagation(
    X, y, weights, biases, activations, z_values
)

# Numerical gradients
numerical_w = numerical_gradient_check(
    X, y, weights, biases
)

# Compare gradients
for i in range(len(weights)):

    difference = np.linalg.norm(
        analytical_w[i] - numerical_w[i]
    )

    print(f"Layer {i + 1} Difference:", difference)

print("Gradient Check Completed!")
