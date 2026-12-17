
import numpy as np
from modules.regularization import weight_decay

# 1. Initialize Weights
weights = [
    np.array([[0.5, -0.3], [0.2, 0.8]]),
    np.array([[0.4, -0.6], [0.1, 0.7]])
]

# 2. Set Parameters
learning_rate = 0.01
lambda_value = 0.1

# 3. Apply Weight Decay
updated_weights = weight_decay(
    weights,
    learning_rate,
    lambda_value
)

# 4. Display Results
print("Original Weights:")

for W in weights:
    print(W)

print("\nWeights After Weight Decay:")

for W in updated_weights:
    print(W)

# 5. Compare Weight Magnitudes
for i in range(len(weights)):
    original_norm = np.linalg.norm(weights[i])
    updated_norm = np.linalg.norm(updated_weights[i])

    print("\nLayer", i + 1)
    print("Original Weight Norm:", original_norm)
    print("Updated Weight Norm:", updated_norm)
