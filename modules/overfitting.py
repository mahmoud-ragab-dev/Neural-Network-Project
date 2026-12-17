
import numpy as np

from modules.forward import forward_propagation

from modules.backpropagation import (
    mean_squared_error,
    backpropagation,
    update_parameters
)


# Calculate Loss
def calculate_loss(
    X, y, weights, biases,
    l1_lambda=0.0,
    l2_lambda=0.0
):
    activations, z_values, dropout_masks = forward_propagation(
        X, weights, biases,
        activation="relu",
        training=False
    )

    predictions = activations[-1]

    original_loss = mean_squared_error(y, predictions)

    l1_penalty = l1_lambda * sum(
        np.sum(np.abs(W)) for W in weights
    )

    l2_penalty = (l2_lambda / 2) * sum(
        np.sum(W ** 2) for W in weights
    )

    return original_loss + l1_penalty + l2_penalty


# Train with Validation
def train_with_validation(
    X_train, y_train,
    X_val, y_val,
    weights, biases,
    learning_rate=0.01,
    epochs=100,
    l1_lambda=0.0,
    l2_lambda=0.0,
    dropout_rate=0.0
):

    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be between 0 and 1")

    train_loss_history = []
    val_loss_history = []

    for epoch in range(epochs):

        # Forward Propagation
        activations, z_values, dropout_masks = forward_propagation(
            X_train, weights, biases,
            activation="relu",
            dropout_rate=dropout_rate,
            training=True
        )

        # Backpropagation
        gradients_w, gradients_b = backpropagation(
            X_train, y_train,
            weights, biases,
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

        # Calculate Training Loss
        train_loss = calculate_loss(
            X_train, y_train,
            weights, biases,
            l1_lambda, l2_lambda
        )

        # Calculate Validation Loss
        val_loss = calculate_loss(
            X_val, y_val,
            weights, biases
        )

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

    return weights, biases, train_loss_history, val_loss_history
