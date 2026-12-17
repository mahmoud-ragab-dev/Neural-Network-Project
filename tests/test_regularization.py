
import numpy as np

from modules.regularization import (
    l1_regularization,
    l2_regularization,
    weight_decay
)

weights = [
    np.array([[0.5, -0.3],
              [0.2, 0.8]]),

    np.array([[0.4, -0.6],
              [0.1, 0.7]])
]

lambda_value = 0.01

l1_loss = l1_regularization(weights, lambda_value)

l2_loss = l2_regularization(weights, lambda_value)

new_weights = weight_decay(
    weights,
    learning_rate=0.01,
    lambda_value=0.01
)

print("L1 Regularization:", l1_loss)

print("L2 Regularization:", l2_loss)

print("Original Weights:")
for W in weights:
    print(W)

print("Updated Weights:")
for W in new_weights:
    print(W)
