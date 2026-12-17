
import numpy as np
import matplotlib.pyplot as plt

from modules.overfitting import train_with_validation


# 1. Create Dataset
np.random.seed(42)

X_train = np.linspace(0, 1, 8).reshape(-1, 1)

y_train = np.sin(2 * np.pi * X_train)
y_train += np.random.normal(0, 0.8, y_train.shape)

X_val = np.linspace(0, 1, 100).reshape(-1, 1)

y_val = np.sin(2 * np.pi * X_val)


# 2. Initialize Neural Network
initial_weights = [
    np.random.randn(1, 64) * np.sqrt(2 / 1),
    np.random.randn(64, 64) * np.sqrt(2 / 64),
    np.random.randn(64, 1) * np.sqrt(2 / 64)
]

initial_biases = [
    np.zeros((1, 64)),
    np.zeros((1, 64)),
    np.zeros((1, 1))
]


# 3. Define Regularization Cases
cases = [
    ("Baseline", 0.0, 0.0, 0.0),
    ("L1", 0.01, 0.0, 0.0),
    ("L2", 0.0, 0.01, 0.0),
    ("Dropout", 0.0, 0.0, 0.2),
    ("L1 + L2 + Dropout", 0.01, 0.01, 0.2)
]

results = []


# 4. Train Each Model
for name, l1_lambda, l2_lambda, dropout_rate in cases:

    # Use the same initial parameters
    weights = [W.copy() for W in initial_weights]
    biases = [b.copy() for b in initial_biases]

    # Make dropout experiments reproducible
    np.random.seed(42)

    weights, biases, train_history, val_history = train_with_validation(
        X_train,
        y_train,
        X_val,
        y_val,
        weights,
        biases,
        learning_rate=0.01,
        epochs=5000,
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda,
        dropout_rate=dropout_rate
    )

    best_epoch = np.argmin(val_history)

    results.append({
        "name": name,
        "train_history": train_history,
        "val_history": val_history,
        "final_train": train_history[-1],
        "final_val": val_history[-1],
        "best_val": val_history[best_epoch],
        "best_epoch": best_epoch + 1
    })

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("L1 Lambda:", l1_lambda)
    print("L2 Lambda:", l2_lambda)
    print("Dropout Rate:", dropout_rate)

    print("Final Training Loss:", train_history[-1])
    print("Final Validation Loss:", val_history[-1])

    print("Best Validation Loss:", val_history[best_epoch])
    print("Best Epoch:", best_epoch + 1)


# 5. Plot Training Loss
plt.figure(figsize=(12, 5))

for result in results:
    plt.plot(
        result["train_history"],
        label=result["name"]
    )

plt.title("Training Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.legend()
plt.grid()
plt.show()


# 6. Plot Validation Loss
plt.figure(figsize=(12, 5))

for result in results:
    plt.plot(
        result["val_history"],
        label=result["name"]
    )

plt.title("Validation Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Validation Loss")
plt.legend()
plt.grid()
plt.show()
