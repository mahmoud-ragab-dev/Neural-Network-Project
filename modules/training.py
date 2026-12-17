
import numpy as np

from modules.forward import forward_propagation

from modules.backpropagation import (
    mean_squared_error,
    backpropagation,
    update_parameters
)

from modules.regularization import weight_decay


# Calculate Total Loss with L1 and L2
def calculate_total_loss(
    y_true, y_pred, weights,
    l1_lambda=0.0,
    l2_lambda=0.0
):
    original_loss = mean_squared_error(y_true, y_pred)

    l1_penalty = l1_lambda * sum(
        np.sum(np.abs(W)) for W in weights
    )

    l2_penalty = (l2_lambda / 2) * sum(
        np.sum(W ** 2) for W in weights
    )

    return original_loss + l1_penalty + l2_penalty


# Train Neural Network
def train_model(
    X, y, weights, biases,
    learning_rate=0.01,
    epochs=100,
    l1_lambda=0.0,
    l2_lambda=0.0,
    weight_decay_lambda=0.0,
    dropout_rate=0.0
):
    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be between 0 and 1")

    loss_history = []

    for epoch in range(epochs):

        # Forward Propagation
        activations, z_values, dropout_masks = forward_propagation(
            X, weights, biases,
            activation="relu",
            dropout_rate=dropout_rate,
            training=True
        )

        predictions = activations[-1]

        # Calculate Total Loss
        loss = calculate_total_loss(
            y, predictions, weights,
            l1_lambda, l2_lambda
        )

        # Backpropagation
        gradients_w, gradients_b = backpropagation(
            X, y, weights, biases,
            activations, z_values,
            l1_lambda=l1_lambda,
            l2_lambda=l2_lambda,
            dropout_masks=dropout_masks,
            dropout_rate=dropout_rate
        )

        # Update Parameters
        weights, biases = update_parameters(
            weights, biases,
            gradients_w, gradients_b,
            learning_rate
        )

        # Apply Weight Decay
        if weight_decay_lambda > 0:
            weights = weight_decay(
                weights,
                learning_rate,
                weight_decay_lambda
            )

        loss_history.append(loss)

    return weights, biases, loss_history
