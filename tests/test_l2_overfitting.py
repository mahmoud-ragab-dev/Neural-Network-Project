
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


# 2. Initialize Weights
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


# 3. Define Experiments
experiments = [
    {"name": "Baseline", "l2": 0.0, "dropout": 0.0},
    {"name": "Dropout", "l2": 0.0, "dropout": 0.2},
    {"name": "L2", "l2": 0.01, "dropout": 0.0},
    {"name": "L2 + Dropout", "l2": 0.01, "dropout": 0.2}
]

results = []


# 4. Train Models
for experiment in experiments:

    weights = [W.copy() for W in initial_weights]
    biases = [b.copy() for b in initial_biases]

    np.random.seed(42)

    weights, biases, train_loss, val_loss = train_with_validation(
        X_train, y_train,
        X_val, y_val,
        weights, biases,
        learning_rate=0.01,
        epochs=5000,
        l2_lambda=experiment["l2"],
        dropout_rate=experiment["dropout"]
    )

    results.append({
        "name": experiment["name"],
        "train": train_loss,
        "validation": val_loss
    })

    best_epoch = np.argmin(val_loss)

    print("\nExperiment:", experiment["name"])
    print("Final Training Loss:", train_loss[-1])
    print("Final Validation Loss:", val_loss[-1])
    print("Best Validation Loss:", val_loss[best_epoch])
    print("Best Epoch:", best_epoch + 1)


# 5. Plot Comparison
plt.figure(figsize=(12, 5))

for result in results:
    plt.plot(
        result["validation"],
        label=result["name"]
    )

plt.title("Validation Loss: L2 and Dropout Comparison")
plt.xlabel("Epochs")
plt.ylabel("Validation MSE")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
