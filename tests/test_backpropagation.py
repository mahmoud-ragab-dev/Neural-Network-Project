
import numpy as np

from modules.backpropagation import (
    mean_squared_error,
    binary_cross_entropy
)

y_true = np.array([1, 0, 1, 1])

y_pred_mse = np.array([0.9, 0.2, 0.8, 0.7])

y_pred_bce = np.array([0.9, 0.2, 0.8, 0.7])

mse = mean_squared_error(y_true, y_pred_mse)

bce = binary_cross_entropy(y_true, y_pred_bce)

print("MSE Loss:", mse)
print("Binary Cross Entropy:", bce)

