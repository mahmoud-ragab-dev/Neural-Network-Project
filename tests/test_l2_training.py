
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


# 3. Define Regularization Cases
cases = [
    ("No Regularization", 0.0, 0.0),
    ("L1 Only", 0.01, 0.0),
    ("L2 Only", 0.0, 0.01),
    ("L1 + L2", 0.01, 0.01)
]

histories = []
final_weights_list = []


# 4. Train Models
for name, l1_lambda, l2_lambda in cases:

    weights = [W.copy() for W in initial_weights]
    biases = [b.copy() for b in initial_biases]

    weights, biases, loss_history = train_model(
        X,
        y,
        weights,
        biases,
        learning_rate=0.01,
        epochs=500,
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda
    )

    histories.append(loss_history)
    final_weights_list.append(weights)

    total_weight_size = sum(
        np.sum(np.abs(W)) for W in weights
    )

    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)

    print("L1 Lambda:", l1_lambda)
    print("L2 Lambda:", l2_lambda)
    print("Initial Loss:", loss_history[0])
    print("Final Loss:", loss_history[-1])
    print("Total Absolute Weights:", total_weight_size)


# 5. Plot Results
plt.figure(figsize=(10, 5))

for i in range(len(cases)):

    plt.plot(
        histories[i],
        label=cases[i][0]
    )

plt.title("L1 and L2 Regularization Comparison")
plt.xlabel("Epochs")
plt.ylabel("Total Loss")

plt.legend()
plt.grid()

plt.show()
