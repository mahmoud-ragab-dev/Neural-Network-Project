
import numpy as np
from modules.forward import forward_propagation

np.random.seed(42)

# Input
X = np.array([[1.0, 2.0]])

# Weights
weights = [
    np.array([[0.5, 0.2], [0.3, 0.4]]),
    np.array([[0.6], [0.8]])
]

biases = [
    np.zeros((1, 2)),
    np.zeros((1, 1))
]

# 1. Forward without Dropout
activations_normal, z_normal, masks_normal = forward_propagation(
    X, weights, biases,
    dropout_rate=0.0,
    training=True
)

# 2. Forward with Dropout
activations_dropout, z_dropout, masks_dropout = forward_propagation(
    X, weights, biases,
    dropout_rate=0.5,
    training=True
)

# 3. Forward in Evaluation Mode
activations_eval, z_eval, masks_eval = forward_propagation(
    X, weights, biases,
    dropout_rate=0.5,
    training=False
)

print("Normal Hidden Layer:")
print(activations_normal[1])

print("\nDropout Hidden Layer:")
print(activations_dropout[1])

print("\nDropout Mask:")
print(masks_dropout[0])

print("\nEvaluation Hidden Layer:")
print(activations_eval[1])

print("\nNormal Output:")
print(activations_normal[-1])

print("\nDropout Output:")
print(activations_dropout[-1])
