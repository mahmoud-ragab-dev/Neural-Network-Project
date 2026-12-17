
import numpy as np
import matplotlib.pyplot as plt

from modules.training import train_model

X = np.array([[1.0, 2.0, 3.0]])
y = np.array([[2.5, 3.0]])

# Initial weights
initial_weights = [
    np.array([[0.1, 0.2],
              [0.3, 0.4],
              [0.5, 0.6]]),

    np.array([[0.2, 0.3],
              [0.4, 0.5]]),

    np.array([[0.6, 0.7],
              [0.8, 0.9]])
]

initial_biases = [
    np.zeros((1, 2)),
    np.zeros((1, 2)),
    np.zeros((1, 2))
]

learning_rates = [0.001, 0.01, 0.1]

plt.figure(figsize=(8, 5))

for lr in learning_rates:

    # Create fresh copies for each experiment
    weights = [W.copy() for W in initial_weights]
    biases = [b.copy() for b in initial_biases]

    weights, biases, loss_history = train_model(
        X, y, weights, biases,
        learning_rate=lr,
        epochs=100
    )

    print("Learning Rate:", lr)
    print("Final Loss:", loss_history[-1])
    print("----------------------")

    plt.plot(loss_history, label=f"LR = {lr}")

plt.title("Learning Rate Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.show()
