
import numpy as np
import matplotlib.pyplot as plt
import importlib

# Reload Training Module
import modules.training as training

importlib.reload(training)


# 1. Create Dataset
np.random.seed(42)

X = np.linspace(0, 1, 20).reshape(-1, 1)
y = np.sin(2 * np.pi * X)


# 2. Initialize Weights
initial_weights = [
    np.random.randn(1, 16) * np.sqrt(2 / 1),
    np.random.randn(16, 16) * np.sqrt(2 / 16),
    np.random.randn(16, 1) * np.sqrt(2 / 16)
]

initial_biases = [
    np.zeros((1, 16)),
    np.zeros((1, 16)),
    np.zeros((1, 1))
]


# 3. Compare Dropout Rates
dropout_values = [0.0, 0.2, 0.5]

histories = []

for rate in dropout_values:

    # Copy Initial Parameters
    weights = [W.copy() for W in initial_weights]
    biases = [b.copy() for b in initial_biases]

    # Train Model
    weights, biases, loss_history = training.train_model(
        X, y,
        weights, biases,
        learning_rate=0.01,
        epochs=500,
        dropout_rate=rate
    )

    histories.append(loss_history)

    print("\nDropout Rate:", rate)
    print("Initial Loss:", loss_history[0])
    print("Final Loss:", loss_history[-1])


# 4. Plot Results
plt.figure(figsize=(10, 5))

for i in range(len(dropout_values)):

    plt.plot(
        histories[i],
        label="Dropout Rate = " + str(dropout_values[i])
    )

plt.title("Dropout Training Comparison")
plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.legend()
plt.grid()

plt.show()
