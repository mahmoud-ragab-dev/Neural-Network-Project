
import numpy as np

def dropout(A, dropout_rate=0.5, training=True):

    # Check dropout rate
    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be between 0 and 1")

    # If we are not training, return original values
    if not training or dropout_rate == 0:
        return A

    # Calculate keep probability
    keep_probability = 1 - dropout_rate

    # Generate random mask
    mask = np.random.rand(*A.shape) < keep_probability

    # Apply dropout
    A_dropout = (A * mask) / keep_probability

    return A_dropout
