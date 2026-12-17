
import numpy as np


# ==========================================
# 1. Mean Squared Error
# ==========================================

def mean_squared_error(y_true, y_pred):

    error = y_true - y_pred

    loss = np.mean(error ** 2)

    return loss


# ==========================================
# 2. Binary Cross Entropy
# ==========================================

def binary_cross_entropy(y_true, y_pred):

    epsilon = 1e-15

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

    return loss


# ==========================================
# 3. ReLU Derivative
# ==========================================

def relu_derivative(z):

    return (z > 0).astype(float)


# ==========================================
# 4. Backpropagation
# ==========================================

def backpropagation(
    X, y, weights, biases, activations, z_values,
    l1_lambda=0.0,
    l2_lambda=0.0,
    dropout_masks=None,
    dropout_rate=0.0
):

    gradients_w = [None] * len(weights)

    gradients_b = [None] * len(biases)

    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be between 0 and 1")

    dZ = 2 * (activations[-1] - y) / activations[-1].size

    for i in reversed(range(len(weights))):

        gradients_w[i] = np.dot(
            activations[i].T,
            dZ
        )

        gradients_w[i] += (
            l1_lambda * np.sign(weights[i])
        )

        gradients_w[i] += (
            l2_lambda * weights[i]
        )

        gradients_b[i] = np.sum(
            dZ,
            axis=0,
            keepdims=True
        )

        if i > 0:

            dA = np.dot(
                dZ,
                weights[i].T
            )

            if dropout_masks is not None:

                mask = dropout_masks[i - 1]

                if mask is not None:

                    dA = (
                        dA * mask / (1.0 - dropout_rate)
                    )

            dZ = (
                dA * relu_derivative(z_values[i - 1])
            )

    return gradients_w, gradients_b


# ==========================================
# 5. Update Parameters
# ==========================================

def update_parameters(
    weights, biases,
    gradients_w, gradients_b,
    learning_rate
):

    for i in range(len(weights)):

        weights[i] -= (
            learning_rate * gradients_w[i]
        )

        biases[i] -= (
            learning_rate * gradients_b[i]
        )

    return weights, biases


# ==========================================
# 6. Calculate Total Loss
# ==========================================

def calculate_gradient_check_loss(
    y_true,
    y_pred,
    weights,
    l1_lambda=0.0,
    l2_lambda=0.0
):

    loss = mean_squared_error(
        y_true,
        y_pred
    )

    l1_penalty = l1_lambda * sum(
        np.sum(np.abs(W)) for W in weights
    )

    l2_penalty = (l2_lambda / 2) * sum(
        np.sum(W ** 2) for W in weights
    )

    return loss + l1_penalty + l2_penalty


# ==========================================
# 7. Numerical Gradient Check
# ==========================================

def numerical_gradient_check(
    X, y, weights, biases,
    epsilon=1e-5,
    l1_lambda=0.0,
    l2_lambda=0.0
):

    from modules.forward import forward_propagation

    numerical_gradients = []

    # Use copies to preserve original weights

    test_weights = [
        W.copy() for W in weights
    ]

    for layer in range(len(test_weights)):

        layer_gradients = np.zeros_like(
            test_weights[layer]
        )

        for i in range(test_weights[layer].shape[0]):

            for j in range(test_weights[layer].shape[1]):

                original_value = test_weights[layer][i, j]

                # Positive Perturbation

                test_weights[layer][i, j] = (
                    original_value + epsilon
                )

                activations_plus, _, _ = forward_propagation(
                    X,
                    test_weights,
                    biases,
                    activation="relu"
                )

                loss_plus = calculate_gradient_check_loss(
                    y,
                    activations_plus[-1],
                    test_weights,
                    l1_lambda,
                    l2_lambda
                )

                # Negative Perturbation

                test_weights[layer][i, j] = (
                    original_value - epsilon
                )

                activations_minus, _, _ = forward_propagation(
                    X,
                    test_weights,
                    biases,
                    activation="relu"
                )

                loss_minus = calculate_gradient_check_loss(
                    y,
                    activations_minus[-1],
                    test_weights,
                    l1_lambda,
                    l2_lambda
                )

                # Restore Original Weight

                test_weights[layer][i, j] = original_value

                # Numerical Gradient

                layer_gradients[i, j] = (
                    loss_plus - loss_minus
                ) / (2 * epsilon)

        numerical_gradients.append(layer_gradients)

    return numerical_gradients


# ==========================================
# 8. Complete Gradient Check
# ==========================================

def gradient_check(
    X, y, weights, biases,
    epsilon=1e-5,
    l1_lambda=0.0,
    l2_lambda=0.0
):

    from modules.forward import forward_propagation

    test_weights = [
        W.copy() for W in weights
    ]

    test_biases = [
        b.copy() for b in biases
    ]

    activations, z_values, _ = forward_propagation(
        X,
        test_weights,
        test_biases,
        activation="relu"
    )

    analytical_gradients, _ = backpropagation(
        X,
        y,
        test_weights,
        test_biases,
        activations,
        z_values,
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda
    )

    numerical_gradients = numerical_gradient_check(
        X,
        y,
        test_weights,
        test_biases,
        epsilon=epsilon,
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda
    )

    layer_differences = []

    for analytical, numerical in zip(
        analytical_gradients,
        numerical_gradients
    ):

        difference = np.max(
            np.abs(analytical - numerical)
        )

        layer_differences.append(
            float(difference)
        )

    max_difference = float(
        max(layer_differences)
    )

    return (
        analytical_gradients,
        numerical_gradients,
        layer_differences,
        max_difference
    )
