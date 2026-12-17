
import numpy as np


# L1 Regularization
def l1_regularization(weights, lambda_value):

    penalty = 0

    for W in weights:
        penalty += np.sum(np.abs(W))

    return lambda_value * penalty


# L2 Regularization
def l2_regularization(weights, lambda_value):

    penalty = 0

    for W in weights:
        penalty += np.sum(W ** 2)

    return (lambda_value / 2) * penalty


# Weight Decay
def weight_decay(weights, learning_rate, lambda_value):

    updated_weights = []

    for W in weights:

        new_W = W * (1 - learning_rate * lambda_value)

        updated_weights.append(new_W)

    return updated_weights
