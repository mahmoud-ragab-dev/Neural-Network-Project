
import numpy as np
import matplotlib.pyplot as plt
from modules.training import train_model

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

# 3. Compare Models
decay_values = [0.0, 0.01, 0.1]
histories = []

for decay in decay_values:

    weights = [W.copy() for W in initial_weights]
    biases = [b.copy() for b in initial_biases]

    weights, biases, loss_history = train_model(
        X, y,
        weights, biases,
        learning_rate=0.01,
        epochs=500,
        weight_decay_lambda=decay
    )

    histories.append(loss_history)

    print("\nWeight Decay:", decay)
    print("Initial Loss:", loss_history[0])
    print("Final Loss:", loss_history[-1])

# 4. Plot Results
plt.figure(figsize=(10, 5))

for i in range(len(decay_values)):
    plt.plot(
        histories[i],
        label="Weight Decay = " + str(decay_values[i])
    )

plt.title("Weight Decay Comparison")
plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.legend()
plt.grid()
plt.show()
