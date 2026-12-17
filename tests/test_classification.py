
import numpy as np

from sklearn.datasets import load_wine
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from modules.classification import (
    load_wine_data,
    initialize_classifier,
    train_classifier,
    classifier_forward,
    predict_wine_class
)


# =====================================
# 1. Load Wine Dataset
# =====================================

print("=" * 50)
print("WINE DATASET")
print("=" * 50)

(
    X_train, X_val, X_test,
    y_train, y_val, y_test,
    scaler, feature_names, target_names
) = load_wine_data()

wine = load_wine()

print("Dataset Samples:", len(wine.data))
print("Number of Features:", len(feature_names))
print("Number of Classes:", len(target_names))

print("\nClass Names:")

for i, name in enumerate(target_names):
    print(i, ":", name)


# =====================================
# 2. Dataset Split
# =====================================

print("\n" + "=" * 50)
print("DATASET SPLIT")
print("=" * 50)

print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Testing Samples:", len(X_test))


# =====================================
# 3. Initialize Neural Network
# =====================================

print("\n" + "=" * 50)
print("INITIALIZE NEURAL NETWORK")
print("=" * 50)

weights, biases = initialize_classifier()

print("Neural Network Initialized Successfully!")


# =====================================
# 4. Train Neural Network
# =====================================

print("\n" + "=" * 50)
print("MODEL TRAINING")
print("=" * 50)

weights, biases, history = train_classifier(
    X_train,
    y_train,
    X_val,
    y_val,
    weights,
    biases,
    learning_rate=0.01,
    epochs=500,
    patience=30
)

print("Training Completed Successfully!")


# =====================================
# 5. Training History
# =====================================

print("\n" + "=" * 50)
print("TRAINING HISTORY")
print("=" * 50)

print("Best Epoch:", history["best_epoch"])

print(
    "Best Validation Loss:",
    round(history["best_val_loss"], 6)
)

print(
    "Final Training Loss:",
    round(history["train_loss"][-1], 6)
)

print(
    "Final Validation Loss:",
    round(history["val_loss"][-1], 6)
)

print(
    "Final Training Accuracy:",
    round(history["train_accuracy"][-1] * 100, 2),
    "%"
)

print(
    "Final Validation Accuracy:",
    round(history["val_accuracy"][-1] * 100, 2),
    "%"
)


# =====================================
# 6. Test Model
# =====================================

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

activations, _ = classifier_forward(
    X_test,
    weights,
    biases
)

probabilities = activations[-1]

y_pred = np.argmax(probabilities, axis=1)

accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")


# =====================================
# 7. Confusion Matrix
# =====================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2]
)

print("\nConfusion Matrix:")

print(cm)


# =====================================
# 8. Classification Report
# =====================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=target_names,
        zero_division=0
    )
)


# =====================================
# 9. Automatic Prediction
# First Sample from Wine Dataset
# =====================================

print("\n" + "=" * 50)
print("AUTOMATIC WINE PREDICTION")
print("=" * 50)

new_input = wine.data[0]

actual_class = wine.target_names[wine.target[0]]

predicted_class, class_probabilities = predict_wine_class(
    new_input,
    scaler,
    weights,
    biases,
    target_names
)

print("\nFirst Wine Sample Features:")

for i in range(len(feature_names)):
    print(
        feature_names[i],
        ":",
        new_input[i]
    )


# =====================================
# 10. Display Prediction
# =====================================

print("\nActual Class:", actual_class)

print("Predicted Class:", predicted_class)

print("\nClass Probabilities:")

for i in range(len(target_names)):
    print(
        target_names[i],
        ":",
        round(class_probabilities[i] * 100, 2),
        "%"
    )


# =====================================
# 11. Compare Actual and Predicted
# =====================================

print("\n" + "=" * 50)
print("PREDICTION RESULT")
print("=" * 50)

if actual_class == predicted_class:
    print("Prediction is CORRECT!")
else:
    print("Prediction is INCORRECT!")

print("\nClassification Test Completed!")
