
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 1. Load Wine Dataset
def load_wine_data():

    wine = load_wine()

    X = wine.data
    y = wine.target

    feature_names = wine.feature_names
    target_names = wine.target_names

    print("Dataset Loaded Successfully!")
    print("Number of Samples:", X.shape[0])
    print("Number of Features:", X.shape[1])
    print("Number of Classes:", len(target_names))

    # 2. Split Dataset
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    # 3. Feature Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print("\nDataset Split:")
    print("Training Samples:", X_train.shape[0])
    print("Validation Samples:", X_val.shape[0])
    print("Testing Samples:", X_test.shape[0])

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        scaler, feature_names, target_names
    )

# 4. Softmax Activation
def softmax(z):

    z = z - np.max(z, axis=1, keepdims=True)

    exp_values = np.exp(z)

    probabilities = exp_values / np.sum(
        exp_values,
        axis=1,
        keepdims=True
    )

    return probabilities



# 5. One-Hot Encoding
def one_hot_encode(y, number_of_classes):

    y = np.asarray(y, dtype=int)

    encoded = np.zeros(
        (len(y), number_of_classes)
    )

    encoded[np.arange(len(y)), y] = 1

    return encoded


# 6. Categorical Cross Entropy
def categorical_cross_entropy(y_true, y_pred):

    epsilon = 1e-15

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        np.sum(
            y_true * np.log(y_pred),
            axis=1
        )
    )

    return loss

# 7. Initialize Classification Network
def initialize_classifier(
    input_size=13,
    hidden1_size=16,
    hidden2_size=8,
    output_size=3
):

    np.random.seed(42)

    weights = [
        np.random.randn(input_size, hidden1_size) * np.sqrt(2 / input_size),
        np.random.randn(hidden1_size, hidden2_size) * np.sqrt(2 / hidden1_size),
        np.random.randn(hidden2_size, output_size) * np.sqrt(2 / hidden2_size)
    ]

    biases = [
        np.zeros((1, hidden1_size)),
        np.zeros((1, hidden2_size)),
        np.zeros((1, output_size))
    ]

    return weights, biases


# 8. ReLU Activation
def relu_classification(z):
    return np.maximum(0, z)


# 9. Forward Propagation
def classifier_forward(X, weights, biases):

    # First Hidden Layer
    Z1 = np.dot(X, weights[0]) + biases[0]
    A1 = relu_classification(Z1)

    # Second Hidden Layer
    Z2 = np.dot(A1, weights[1]) + biases[1]
    A2 = relu_classification(Z2)

    # Output Layer
    Z3 = np.dot(A2, weights[2]) + biases[2]
    A3 = softmax(Z3)

    activations = [X, A1, A2, A3]
    z_values = [Z1, Z2, Z3]

    return activations, z_values

# 10. Classification Backpropagation
def classifier_backpropagation(
    y_encoded, weights, activations, z_values
):

    m = y_encoded.shape[0]

    # Output Layer
    dZ3 = (activations[3] - y_encoded) / m

    dW3 = np.dot(activations[2].T, dZ3)
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    # Hidden Layer 2
    dA2 = np.dot(dZ3, weights[2].T)
    dZ2 = dA2 * (z_values[1] > 0)

    dW2 = np.dot(activations[1].T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Hidden Layer 1
    dA1 = np.dot(dZ2, weights[1].T)
    dZ1 = dA1 * (z_values[0] > 0)

    dW1 = np.dot(activations[0].T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    gradients_w = [dW1, dW2, dW3]
    gradients_b = [db1, db2, db3]

    return gradients_w, gradients_b

# 11. Update Classification Parameters
def update_classifier_parameters(
    weights, biases,
    gradients_w, gradients_b,
    learning_rate=0.01
):

    for i in range(len(weights)):

        weights[i] -= learning_rate * gradients_w[i]

        biases[i] -= learning_rate * gradients_b[i]

    return weights, biases


# 12. Train Classification Network with Early Stopping
def train_classifier(
    X_train, y_train,
    X_val, y_val,
    weights, biases,
    learning_rate=0.01,
    epochs=500,
    patience=30,
    min_delta=0.0001
):

    train_loss_history = []
    val_loss_history = []
    train_accuracy_history = []
    val_accuracy_history = []

    y_train_encoded = one_hot_encode(y_train, 3)
    y_val_encoded = one_hot_encode(y_val, 3)

    best_val_loss = float("inf")
    best_weights = None
    best_biases = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(epochs):

        # Forward Propagation
        activations, z_values = classifier_forward(
            X_train, weights, biases
        )

        # Backpropagation
        gradients_w, gradients_b = classifier_backpropagation(
            y_train_encoded, weights, activations, z_values
        )

        # Update Parameters
        weights, biases = update_classifier_parameters(
            weights, biases,
            gradients_w, gradients_b,
            learning_rate
        )

        # Training Evaluation
        train_activations, _ = classifier_forward(
            X_train, weights, biases
        )

        train_probabilities = train_activations[-1]

        train_loss = categorical_cross_entropy(
            y_train_encoded, train_probabilities
        )

        train_predictions = np.argmax(
            train_probabilities, axis=1
        )

        train_accuracy = np.mean(
            train_predictions == y_train
        )

        # Validation Evaluation
        val_activations, _ = classifier_forward(
            X_val, weights, biases
        )

        val_probabilities = val_activations[-1]

        val_loss = categorical_cross_entropy(
            y_val_encoded, val_probabilities
        )

        val_predictions = np.argmax(
            val_probabilities, axis=1
        )

        val_accuracy = np.mean(
            val_predictions == y_val
        )

        # Save History
        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        train_accuracy_history.append(train_accuracy)
        val_accuracy_history.append(val_accuracy)

        # Early Stopping Check
        if val_loss < best_val_loss - min_delta:

            best_val_loss = val_loss

            best_weights = [W.copy() for W in weights]
            best_biases = [b.copy() for b in biases]

            best_epoch = epoch + 1
            patience_counter = 0

        else:
            patience_counter += 1

        if (epoch + 1) % 50 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Val Loss: {val_loss:.4f} - "
                f"Train Accuracy: {train_accuracy:.4f} - "
                f"Val Accuracy: {val_accuracy:.4f}"
            )

        if patience_counter >= patience:
            print("\nEarly Stopping Triggered!")
            print("Best Epoch:", best_epoch)
            break

    # Restore Best Parameters
    weights = best_weights
    biases = best_biases

    history = {
        "train_loss": train_loss_history,
        "val_loss": val_loss_history,
        "train_accuracy": train_accuracy_history,
        "val_accuracy": val_accuracy_history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss
    }

    return weights, biases, history


# 13. Predict Wine Class
def predict_wine_class(
    input_values,
    scaler,
    weights,
    biases,
    target_names
):

    input_array = np.asarray(
        input_values, dtype=float
    ).reshape(1, -1)

    if input_array.shape[1] != weights[0].shape[0]:
        raise ValueError("Input must contain exactly 13 features")

    # Scale User Input
    scaled_input = scaler.transform(input_array)

    # Forward Propagation
    activations, _ = classifier_forward(
        scaled_input, weights, biases
    )

    probabilities = activations[-1][0]

    predicted_index = np.argmax(probabilities)

    predicted_class = target_names[predicted_index]

    return predicted_class, probabilities
