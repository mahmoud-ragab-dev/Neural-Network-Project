
import numpy as np

from modules.forward import forward_propagation

from modules.backpropagation import (
    mean_squared_error,
    backpropagation,
    numerical_gradient_check
)


# 1. Create Sample Data
X = np.array([
    [1.0, 2.0],
    [2.0, 1.0]
])

y = np.array([
    [1.0],
    [1.5]
])


# 2. Initialize Weights
weights = [
    np.array([
        [0.2, 0.1],
        [0.1, 0.3]
    ]),
    np.array([
        [0.3],
        [0.2]
    ])
]

biases = [
    np.array([[0.1, 0.1]]),
    np.array([[0.1]])
]


# 3. Test Different Regularization Types
regularization_cases = [
    ("No Regularization", 0.0, 0.0),
    ("L1 Only", 0.01, 0.0),
    ("L2 Only", 0.0, 0.1),
    ("L1 + L2", 0.01, 0.1)
]


for name, l1_lambda, l2_lambda in regularization_cases:

    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)

    # Create fresh copies of weights
    test_weights = [W.copy() for W in weights]

    # 4. Forward Propagation
    activations, z_values, dropout_masks = forward_propagation(
        X, test_weights, biases, activation="relu"
    )

    predictions = activations[-1]

    # 5. Original Loss
    original_loss = mean_squared_error(y, predictions)

    # 6. Calculate L1 and L2 Penalties
    l1_penalty = l1_lambda * sum(
        np.sum(np.abs(W)) for W in test_weights
    )

    l2_penalty = (l2_lambda / 2) * sum(
        np.sum(W ** 2) for W in test_weights
    )

    total_loss = original_loss + l1_penalty + l2_penalty

    # 7. Backpropagation
    gradients_w, gradients_b = backpropagation(
        X, y,
        test_weights, biases,
        activations, z_values,
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda
    )

    # 8. Numerical Gradient Check
    numerical_gradients = numerical_gradient_check(
        X, y,
        test_weights, biases,
        epsilon=1e-5,
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda
    )

    print("Original Loss:", original_loss)
    print("L1 Penalty:", l1_penalty)
    print("L2 Penalty:", l2_penalty)
    print("Total Loss:", total_loss)

    # 9. Compare Gradients
    for i in range(len(test_weights)):

        difference = np.max(
            np.abs(gradients_w[i] - numerical_gradients[i])
        )

        print("\nLayer", i + 1)
        print("Analytical Gradient:")
        print(gradients_w[i])

        print("Numerical Gradient:")
        print(numerical_gradients[i])

        print("Difference:", difference)

        if difference < 1e-5:
            print("Gradient Check Passed!")
        else:
            print("Gradient Check Failed!")
