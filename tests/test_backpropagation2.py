import numpy as np

from modules.forward import forward_propagation

from modules.backpropagation import (
    mean_squared_error,
    backpropagation,
    update_parameters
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

# Forward
activations, z_values = forward_propagation(
    X, weights, biases, activation="relu"
)

# Calculate loss
loss_before = mean_squared_error(y, activations[-1])

# Backpropagation
gradients_w, gradients_b = backpropagation(
    X, y, weights, biases, activations, z_values
)

# Update parameters
weights, biases = update_parameters(
    weights, biases,
    gradients_w, gradients_b,
    learning_rate=0.01
)

# Forward again
new_activations, _ = forward_propagation(
    X, weights, biases, activation="relu"
)

loss_after = mean_squared_error(y, new_activations[-1])

print("Loss Before:", loss_before)
print("Loss After:", loss_after)
print("Gradients calculated successfully!")
