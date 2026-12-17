
import numpy as np

from modules.dropout import dropout

# Input values
A = np.array([
    [1.0, 2.0, 3.0, 4.0],
    [5.0, 6.0, 7.0, 8.0]
])

# Apply Dropout
result = dropout(
    A,
    dropout_rate=0.5,
    training=True
)

print("Original Values:")
print(A)

print("\nAfter Dropout:")
print(result)

# Test without Dropout
result_test = dropout(
    A,
    dropout_rate=0.5,
    training=False
)

print("\nWithout Dropout:")
print(result_test)
