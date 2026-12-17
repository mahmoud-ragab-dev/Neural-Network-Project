
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from sklearn.datasets import load_wine

from modules.forward import forward_propagation
from modules.training import train_model
from modules.backpropagation import mean_squared_error, gradient_check

from modules.regularization import (
    l1_regularization,
    l2_regularization,
    weight_decay
)

from modules.dropout import dropout
from modules.overfitting import train_with_validation

from modules.classification import (
    load_wine_data,
    initialize_classifier,
    train_classifier,
    classifier_forward,
    predict_wine_class
)


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Neural Network Project",
    page_icon="🧠",
    layout="wide"
)


# ==========================================
# 2. Sidebar Navigation
# ==========================================

st.sidebar.title("🧠 Neural Network")
st.sidebar.write("Interactive Learning System")

section = st.sidebar.radio(
    "Choose a Section:",
    [
        "Home",
        "Forward Propagation",
        "Training & Backpropagation",
        "Regularization",
        "Overfitting",
        "Classification"
    ]
)


# ==========================================
# 3. Home
# ==========================================

if section == "Home":

    st.title("🧠 Neural Network Project")

    st.write(
        "Welcome to our Interactive Neural Network Application!"
    )

    st.success("Application is running successfully!")

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Hidden Layers", "2+")
    col2.metric("Dataset", "Wine")
    col3.metric("Framework", "NumPy")

    st.markdown("---")

    st.subheader("Project Sections")

    st.write("1. Forward Propagation")
    st.write("2. Training & Backpropagation")
    st.write("3. Regularization")
    st.write("4. Overfitting")
    st.write("5. Classification")


# ==========================================
# 4. Forward Propagation
# ==========================================

elif section == "Forward Propagation":

    st.title("Forward Propagation")

    st.write(
        "Explore how data moves through a Neural Network."
    )

    st.markdown("---")

    st.subheader("1. Network Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        input_size = st.number_input(
            "Number of Inputs",
            min_value=1,
            max_value=20,
            value=3
        )

    with col2:
        hidden1_size = st.number_input(
            "First Hidden Layer Neurons",
            min_value=1,
            max_value=32,
            value=4
        )

    with col3:
        hidden2_size = st.number_input(
            "Second Hidden Layer Neurons",
            min_value=1,
            max_value=32,
            value=3
        )

    activation = st.selectbox(
        "Choose Activation Function",
        ["relu", "sigmoid", "tanh"]
    )

    st.markdown("---")

    st.subheader("2. Network Architecture")

    col1, col2, col3, col4 = st.columns(4)

    col1.info(f"Input Layer\n\n{input_size} Neurons")
    col2.success(f"Hidden Layer 1\n\n{hidden1_size} Neurons")
    col3.success(f"Hidden Layer 2\n\n{hidden2_size} Neurons")
    col4.warning("Output Layer\n\n1 Neuron")

    st.caption(f"Activation Function: {activation.upper()}")

    st.markdown("---")

    st.subheader("3. Input Values")

    input_text = st.text_input(
        "Enter input values separated by commas",
        value="1, 2, 3"
    )

    if st.button("Run Forward Propagation"):

        try:

            input_values = [
                float(value.strip())
                for value in input_text.split(",")
            ]

            if len(input_values) != input_size:

                st.error(
                    f"Please enter exactly {input_size} input values."
                )

            else:

                X_forward = np.array(
                    [input_values],
                    dtype=float
                )

                rng = np.random.default_rng(42)

                weights = [
                    rng.normal(0, 0.5, (input_size, hidden1_size)),
                    rng.normal(0, 0.5, (hidden1_size, hidden2_size)),
                    rng.normal(0, 0.5, (hidden2_size, 1))
                ]

                biases = [
                    np.zeros((1, hidden1_size)),
                    np.zeros((1, hidden2_size)),
                    np.zeros((1, 1))
                ]

                activations, z_values, dropout_masks = (
                    forward_propagation(
                        X_forward,
                        weights,
                        biases,
                        activation=activation
                    )
                )

                st.success(
                    "Forward Propagation Completed Successfully!"
                )

                st.subheader("4. Layer Outputs")

                layer_names = [
                    "Input Layer",
                    "Hidden Layer 1",
                    "Hidden Layer 2",
                    "Output Layer"
                ]

                for name, layer_output in zip(
                    layer_names,
                    activations
                ):

                    st.write(f"**{name}**")

                    st.code(
                        np.array2string(
                            layer_output,
                            precision=4
                        )
                    )

                st.markdown("---")

                st.subheader("5. Final Prediction")

                st.metric(
                    "Output Value",
                    f"{activations[-1][0][0]:.4f}"
                )

        except ValueError:

            st.error(
                "Please enter valid numerical input values."
            )


# ==========================================
# 5. Training & Backpropagation
# ==========================================

elif section == "Training & Backpropagation":

    st.title("Training & Backpropagation")

    st.write(
        "Train a Neural Network and observe how the loss changes."
    )

    st.markdown("---")

    st.subheader("1. Training Dataset")

    col1, col2 = st.columns(2)

    with col1:
        samples = st.number_input(
            "Training Samples",
            min_value=5,
            max_value=200,
            value=10
        )

    with col2:
        features = st.number_input(
            "Input Features",
            min_value=1,
            max_value=10,
            value=2
        )

    rng = np.random.default_rng(42)

    X = rng.uniform(
        -1,
        1,
        size=(int(samples), int(features))
    )

    coefficients = np.arange(
        1,
        int(features) + 1
    ).reshape(-1, 1) / int(features)

    y = X @ coefficients + 0.1

    st.write("**Sample Input Data:**")
    st.dataframe(X[:5])

    st.write("**Target Values:**")
    st.dataframe(y[:5])

    st.markdown("---")

    st.subheader("2. Training Configuration")

    col1, col2 = st.columns(2)

    with col1:
        learning_rate = st.number_input(
            "Learning Rate",
            min_value=0.0001,
            max_value=0.5,
            value=0.01,
            step=0.001,
            format="%.4f"
        )

    with col2:
        epochs = st.number_input(
            "Number of Epochs",
            min_value=10,
            max_value=2000,
            value=500,
            step=50
        )

    st.markdown("---")

    st.subheader("3. Regularization Settings")

    col1, col2, col3 = st.columns(3)

    with col1:
        l1_lambda = st.number_input(
            "L1 Lambda",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.001,
            format="%.3f"
        )

    with col2:
        l2_lambda = st.number_input(
            "L2 Lambda",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.001,
            format="%.3f"
        )

    with col3:
        dropout_rate = st.slider(
            "Dropout Rate",
            min_value=0.0,
            max_value=0.8,
            value=0.0,
            step=0.05
        )

    rng = np.random.default_rng(42)

    base_weights = [
        rng.normal(0, 0.3, (int(features), 4)),
        rng.normal(0, 0.3, (4, 3)),
        rng.normal(0, 0.3, (3, 1))
    ]

    base_biases = [
        np.zeros((1, 4)),
        np.zeros((1, 3)),
        np.zeros((1, 1))
    ]

    st.markdown("---")

    st.subheader("4. Train Neural Network")

    if st.button("Start Training"):

        weights = [W.copy() for W in base_weights]
        biases = [b.copy() for b in base_biases]

        initial_activations, _, _ = forward_propagation(
            X, weights, biases, activation="relu"
        )

        initial_loss = mean_squared_error(
            y,
            initial_activations[-1]
        )

        weights, biases, loss_history = train_model(
            X,
            y,
            weights,
            biases,
            learning_rate=learning_rate,
            epochs=int(epochs),
            l1_lambda=l1_lambda,
            l2_lambda=l2_lambda,
            dropout_rate=dropout_rate
        )

        final_activations, _, _ = forward_propagation(
            X, weights, biases, activation="relu"
        )

        final_loss = mean_squared_error(
            y,
            final_activations[-1]
        )

        st.success("Training Completed Successfully!")

        col1, col2 = st.columns(2)

        col1.metric("Initial Loss", f"{initial_loss:.6f}")
        col2.metric("Final Loss", f"{final_loss:.6f}")

        st.subheader("Training Loss Curve")
        st.line_chart(loss_history)

        st.write("**Final Predictions:**")

        predictions_table = np.column_stack((
            y[:5].flatten(),
            final_activations[-1][:5].flatten()
        ))

        st.dataframe(predictions_table)

    st.markdown("---")

    st.subheader("5. Compare Learning Rates")

    if st.button("Compare Learning Rates"):

        learning_rates = [0.001, 0.01, 0.1]
        comparison_results = []

        for rate in learning_rates:

            weights = [W.copy() for W in base_weights]
            biases = [b.copy() for b in base_biases]

            np.random.seed(42)

            weights, biases, history = train_model(
                X,
                y,
                weights,
                biases,
                learning_rate=rate,
                epochs=int(epochs),
                l1_lambda=l1_lambda,
                l2_lambda=l2_lambda,
                dropout_rate=dropout_rate
            )

            final_activations, _, _ = forward_propagation(
                X, weights, biases, activation="relu"
            )

            final_loss = mean_squared_error(
                y,
                final_activations[-1]
            )

            comparison_results.append({
                "Learning Rate": rate,
                "Final Loss": round(float(final_loss), 6)
            })

        st.table(comparison_results)

        st.success("Learning Rate Comparison Completed!")

    st.markdown("---")

    st.subheader("6. Numerical Gradient Check")

    if st.button("Run Gradient Check"):

        check_X = X[:min(3, len(X))]
        check_y = y[:min(3, len(y))]

        check_weights = [W.copy() for W in base_weights]
        check_biases = [b.copy() for b in base_biases]

        (
            analytical_gradients,
            numerical_gradients,
            layer_differences,
            max_difference
        ) = gradient_check(
            check_X,
            check_y,
            check_weights,
            check_biases,
            l1_lambda=l1_lambda,
            l2_lambda=l2_lambda
        )

        st.metric(
            "Maximum Gradient Difference",
            f"{max_difference:.10f}"
        )

        for i, difference in enumerate(layer_differences):
            st.write(
                f"Layer {i + 1}: {difference:.10f}"
            )

        if max_difference < 1e-5:
            st.success("Gradient Check Passed!")
        else:
            st.warning("Gradient Check Failed.")


# ==========================================
# 6. Regularization
# ==========================================

elif section == "Regularization":

    st.title("Regularization")

    st.write(
        "Explore how Regularization techniques help control "
        "model complexity and reduce overfitting."
    )

    rng = np.random.default_rng(42)

    sample_weights = [
        rng.normal(0, 0.5, (3, 4)),
        rng.normal(0, 0.5, (4, 3)),
        rng.normal(0, 0.5, (3, 1))
    ]

    st.markdown("---")

    st.subheader("1. L1 Regularization")

    l1_value = st.slider(
        "L1 Lambda",
        0.0,
        1.0,
        0.01,
        step=0.01
    )

    l1_penalty = l1_regularization(
        sample_weights,
        l1_value
    )

    st.metric("L1 Penalty", f"{l1_penalty:.6f}")

    st.write("Original Weights:")

    for i, W in enumerate(sample_weights):
        st.write(f"Layer {i + 1}")
        st.dataframe(W)

    st.markdown("---")

    st.subheader("2. L2 Regularization")

    l2_value = st.slider(
        "L2 Lambda",
        0.0,
        1.0,
        0.01,
        step=0.01
    )

    l2_penalty = l2_regularization(
        sample_weights,
        l2_value
    )

    st.metric("L2 Penalty", f"{l2_penalty:.6f}")

    st.markdown("---")

    st.subheader("3. Weight Decay")

    col1, col2 = st.columns(2)

    with col1:
        decay_learning_rate = st.number_input(
            "Weight Decay Learning Rate",
            min_value=0.0001,
            max_value=0.5,
            value=0.01,
            key="decay_lr"
        )

    with col2:
        decay_lambda = st.number_input(
            "Weight Decay Lambda",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            key="decay_lambda"
        )

    if st.button("Apply Weight Decay"):

        updated_weights = weight_decay(
            [W.copy() for W in sample_weights],
            decay_learning_rate,
            decay_lambda
        )

        st.success("Weight Decay Applied Successfully!")

        for i in range(len(sample_weights)):

            col1, col2 = st.columns(2)

            with col1:
                st.write(f"Original Layer {i + 1}")
                st.dataframe(sample_weights[i])

            with col2:
                st.write(f"Updated Layer {i + 1}")
                st.dataframe(updated_weights[i])

    st.markdown("---")

    st.subheader("4. Dropout")

    dropout_value = st.slider(
        "Dropout Rate",
        0.0,
        0.8,
        0.5,
        step=0.05
    )

    sample_activations = np.array([
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ])

    st.write("Original Activations:")
    st.dataframe(sample_activations)

    if st.button("Apply Dropout"):

        np.random.seed(42)

        dropped_activations = dropout(
            sample_activations,
            dropout_rate=dropout_value,
            training=True
        )

        st.write("Activations After Dropout:")
        st.dataframe(dropped_activations)

        st.metric(
            "Disabled Neurons",
            int(np.sum(dropped_activations == 0))
        )

        st.success("Dropout Applied Successfully!")

    st.markdown("---")

    st.subheader("5. Compare Training With Regularization")

    comparison_l1 = st.number_input(
        "Comparison L1 Lambda",
        min_value=0.0,
        max_value=1.0,
        value=0.01,
        key="comparison_l1"
    )

    comparison_l2 = st.number_input(
        "Comparison L2 Lambda",
        min_value=0.0,
        max_value=1.0,
        value=0.01,
        key="comparison_l2"
    )

    comparison_epochs = st.number_input(
        "Training Epochs",
        min_value=10,
        max_value=1000,
        value=300,
        key="comparison_epochs"
    )

    X_reg = rng.uniform(-1, 1, (20, 3))
    y_reg = X_reg @ np.array([[0.5], [0.3], [0.2]]) + 0.1

    sample_biases = [
        np.zeros((1, 4)),
        np.zeros((1, 3)),
        np.zeros((1, 1))
    ]

    if st.button("Compare Regularization"):

        weights_without = [W.copy() for W in sample_weights]
        biases_without = [b.copy() for b in sample_biases]

        weights_without, biases_without, history_without = train_model(
            X_reg,
            y_reg,
            weights_without,
            biases_without,
            learning_rate=0.01,
            epochs=int(comparison_epochs)
        )

        weights_with = [W.copy() for W in sample_weights]
        biases_with = [b.copy() for b in sample_biases]

        weights_with, biases_with, history_with = train_model(
            X_reg,
            y_reg,
            weights_with,
            biases_with,
            learning_rate=0.01,
            epochs=int(comparison_epochs),
            l1_lambda=comparison_l1,
            l2_lambda=comparison_l2
        )

        predictions_without, _, _ = forward_propagation(
            X_reg,
            weights_without,
            biases_without
        )

        predictions_with, _, _ = forward_propagation(
            X_reg,
            weights_with,
            biases_with
        )

        final_loss_without = mean_squared_error(
            y_reg,
            predictions_without[-1]
        )

        final_loss_with = mean_squared_error(
            y_reg,
            predictions_with[-1]
        )

        st.success("Regularization Comparison Completed!")

        col1, col2 = st.columns(2)

        col1.metric(
            "Loss Without Regularization",
            f"{final_loss_without:.6f}"
        )

        col2.metric(
            "Loss With Regularization",
            f"{final_loss_with:.6f}"
        )

        st.line_chart({
            "Without Regularization": history_without,
            "With Regularization": history_with
        })

    st.info(
        "Regularization helps control model complexity. "
        "Its effect should be evaluated using validation data."
    )


# ==========================================
# 7. Overfitting
# ==========================================

elif section == "Overfitting":

    st.title("Overfitting")

    st.write(
        "Understand how a Neural Network can perform well on "
        "training data but poorly on unseen validation data."
    )

    st.markdown("---")

    st.subheader("1. Generate Dataset")

    col1, col2 = st.columns(2)

    with col1:
        number_of_samples = st.slider(
            "Number of Training Samples",
            20,
            200,
            40,
            step=10,
            key="overfit_samples"
        )

    with col2:
        noise_level = st.slider(
            "Noise Level",
            0.0,
            0.5,
            0.15,
            step=0.05,
            key="overfit_noise"
        )

    rng = np.random.default_rng(42)

    X_all = rng.uniform(
        -1,
        1,
        size=(number_of_samples + 40, 2)
    )

    y_all = (
        np.sin(3 * X_all[:, 0:1])
        + 0.5 * (X_all[:, 1:2] ** 2)
        + rng.normal(
            0,
            noise_level,
            size=(number_of_samples + 40, 1)
        )
    )

    X_train = X_all[:number_of_samples]
    y_train = y_all[:number_of_samples]

    X_val = X_all[number_of_samples:]
    y_val = y_all[number_of_samples:]

    st.write("Training samples:", len(X_train))
    st.write("Validation samples:", len(X_val))

    st.markdown("---")

    st.subheader("2. Training Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        overfit_learning_rate = st.number_input(
            "Learning Rate",
            min_value=0.0001,
            max_value=0.2,
            value=0.01,
            step=0.001,
            format="%.4f",
            key="overfit_lr"
        )

    with col2:
        overfit_epochs = st.slider(
            "Number of Epochs",
            100,
            3000,
            1000,
            step=100
        )

    with col3:
        overfit_dropout = st.slider(
            "Dropout Rate",
            0.0,
            0.8,
            0.0,
            step=0.05,
            key="overfit_dropout"
        )

    col1, col2 = st.columns(2)

    with col1:
        overfit_l1 = st.number_input(
            "L1 Lambda",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.001,
            key="overfit_l1"
        )

    with col2:
        overfit_l2 = st.number_input(
            "L2 Lambda",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.001,
            key="overfit_l2"
        )

    st.markdown("---")

    st.subheader("3. Run Overfitting Experiment")

    if st.button("Run Overfitting Experiment"):

        rng_weights = np.random.default_rng(7)

        overfit_weights = [
            rng_weights.normal(0, 0.5, (2, 16)),
            rng_weights.normal(0, 0.5, (16, 12)),
            rng_weights.normal(0, 0.5, (12, 1))
        ]

        overfit_biases = [
            np.zeros((1, 16)),
            np.zeros((1, 12)),
            np.zeros((1, 1))
        ]

        with st.spinner("Training the neural network..."):

            (
                trained_weights,
                trained_biases,
                train_history,
                validation_history
            ) = train_with_validation(
                X_train,
                y_train,
                X_val,
                y_val,
                overfit_weights,
                overfit_biases,
                learning_rate=overfit_learning_rate,
                epochs=int(overfit_epochs),
                l1_lambda=overfit_l1,
                l2_lambda=overfit_l2,
                dropout_rate=overfit_dropout
            )

        final_train_loss = train_history[-1]
        final_validation_loss = validation_history[-1]

        st.success("Overfitting Experiment Completed!")

        col1, col2 = st.columns(2)

        col1.metric(
            "Final Training Loss",
            f"{final_train_loss:.6f}"
        )

        col2.metric(
            "Final Validation Loss",
            f"{final_validation_loss:.6f}"
        )

        st.subheader("Training vs Validation Loss")

        st.line_chart({
            "Training Loss": train_history,
            "Validation Loss": validation_history
        })

        difference = final_validation_loss - final_train_loss

        st.write(
            f"Difference (Validation - Training): {difference:.6f}"
        )

        if difference > 0.01:
            st.warning(
                "The validation loss is higher than the training loss. "
                "This may indicate overfitting."
            )
        else:
            st.info(
                "The training and validation losses are relatively close. "
                "Clear overfitting was not observed in this run."
            )


# ==========================================
# 8. Classification
# ==========================================

elif section == "Classification":

    st.title("Classification")

    st.write(
        "Explore how a Neural Network can classify data "
        "into different categories."
    )

    st.markdown("---")

    # 1. Load Dataset

    st.subheader("1. Load Wine Dataset")

    wine = load_wine()

    st.write("Dataset: Wine Dataset")
    st.write("Number of Samples:", wine.data.shape[0])
    st.write("Number of Features:", wine.data.shape[1])
    st.write("Number of Classes:", len(wine.target_names))

    st.write("Feature Names:")
    st.write(list(wine.feature_names))

    st.write("Class Names:")
    st.write(list(wine.target_names))

    if st.checkbox("Show Dataset Sample"):

        wine_df = pd.DataFrame(
            wine.data,
            columns=wine.feature_names
        )

        wine_df["Target"] = wine.target
        st.dataframe(wine_df.head(10))

    st.markdown("---")

    # 2. Split Dataset

    st.subheader("2. Split Dataset")

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        scaler, feature_names, target_names
    ) = load_wine_data()

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Samples", len(X_train))
    col2.metric("Validation Samples", len(X_val))
    col3.metric("Testing Samples", len(X_test))

    st.markdown("---")

    # 3. Training Configuration

    st.subheader("3. Training Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        classification_lr = st.number_input(
            "Learning Rate",
            min_value=0.0001,
            max_value=0.5,
            value=0.01,
            step=0.001,
            format="%.4f",
            key="classification_lr"
        )

    with col2:
        classification_epochs = st.number_input(
            "Number of Epochs",
            min_value=50,
            max_value=2000,
            value=500,
            step=50,
            key="classification_epochs"
        )

    with col3:
        classification_patience = st.number_input(
            "Early Stopping Patience",
            min_value=5,
            max_value=200,
            value=30,
            step=5,
            key="classification_patience"
        )

    st.markdown("---")

    # 4. Train Model

    st.subheader("4. Train Classification Model")

    if st.button("Train Classification Model"):

        weights, biases = initialize_classifier(
            input_size=13,
            hidden1_size=16,
            hidden2_size=8,
            output_size=3
        )

        with st.spinner("Training Classification Neural Network..."):

            weights, biases, history = train_classifier(
                X_train,
                y_train,
                X_val,
                y_val,
                weights,
                biases,
                learning_rate=classification_lr,
                epochs=int(classification_epochs),
                patience=int(classification_patience)
            )

        # Evaluate Test Dataset

        test_activations, _ = classifier_forward(
            X_test,
            weights,
            biases
        )

        test_probabilities = test_activations[-1]

        y_pred = np.argmax(
            test_probabilities,
            axis=1
        )

        test_accuracy = accuracy_score(
            y_test,
            y_pred
        )

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1, 2]
        )

        report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2],
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )

        # Save trained model

        st.session_state["classification_weights"] = weights
        st.session_state["classification_biases"] = biases
        st.session_state["classification_scaler"] = scaler
        st.session_state["classification_target_names"] = target_names
        st.session_state["classification_feature_names"] = feature_names
        st.session_state["classification_history"] = history
        st.session_state["classification_accuracy"] = test_accuracy
        st.session_state["classification_cm"] = cm
        st.session_state["classification_report"] = report

        st.success("Classification Training Completed Successfully!")

    # Display Results

    if "classification_weights" in st.session_state:

        st.markdown("---")

        st.subheader("5. Model Evaluation")

        accuracy = st.session_state["classification_accuracy"]

        st.metric(
            "Test Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        st.write("Confusion Matrix")

        cm = st.session_state["classification_cm"]

        cm_df = pd.DataFrame(
            cm,
            index=target_names,
            columns=target_names
        )

        st.dataframe(cm_df)

        st.write("Confusion Matrix Visualization")

        fig, ax = plt.subplots()

        image = ax.imshow(cm, interpolation="nearest")

        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        ax.set_xticks(range(len(target_names)))
        ax.set_yticks(range(len(target_names)))

        ax.set_xticklabels(target_names)
        ax.set_yticklabels(target_names)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center"
                )

        fig.colorbar(image, ax=ax)

        st.pyplot(fig)
        plt.close(fig)

        st.write("Classification Report")

        report_df = pd.DataFrame(
            st.session_state["classification_report"]
        ).transpose()

        st.dataframe(report_df)

        # 6. Training History

        st.markdown("---")

        st.subheader("6. Training History")

        history = st.session_state["classification_history"]

        col1, col2 = st.columns(2)

        with col1:
            st.write("Training and Validation Loss")

            st.line_chart({
                "Training Loss": history["train_loss"],
                "Validation Loss": history["val_loss"]
            })

        with col2:
            st.write("Training and Validation Accuracy")

            st.line_chart({
                "Training Accuracy": history["train_accuracy"],
                "Validation Accuracy": history["val_accuracy"]
            })

        st.write(
            "Best Epoch:",
            history["best_epoch"]
        )

        st.write(
            "Best Validation Loss:",
            f"{history['best_val_loss']:.6f}"
        )

        # 7. Prediction

        st.markdown("---")

        st.subheader("7. Predict New Wine Class")

        st.write(
            "Choose a Wine Dataset sample or enter your own feature values."
        )

        feature_names = st.session_state[
            "classification_feature_names"
        ]

        target_names = st.session_state[
            "classification_target_names"
        ]

        # Select Dataset Sample

        selected_sample_index = st.selectbox(
            "Choose a Wine Dataset Sample",
            options=list(range(len(wine.data))),
            index=0,
            format_func=lambda i: (
                f"Sample {i + 1} - "
                f"{wine.target_names[wine.target[i]]}"
            ),
            key="selected_wine_sample"
        )

        # Get selected sample

        selected_sample = wine.data[selected_sample_index]

        actual_class = wine.target_names[
            wine.target[selected_sample_index]
        ]

        st.write("Selected Sample Actual Class:", actual_class)

        st.caption(
            "The feature fields are filled automatically using "
            "the selected dataset sample."
        )

        input_values = []

        col1, col2 = st.columns(2)

        for i, feature in enumerate(feature_names):

            if i < 7:

                with col1:

                    value = st.number_input(
                        feature,
                        value=float(selected_sample[i]),
                        key=f"wine_feature_{selected_sample_index}_{i}"
                    )

            else:

                with col2:

                    value = st.number_input(
                        feature,
                        value=float(selected_sample[i]),
                        key=f"wine_feature_{selected_sample_index}_{i}"
                    )

            input_values.append(value)

        st.markdown("---")

        # Predict Button

        if st.button("Predict Wine Class"):

            try:

                predicted_class, probabilities = predict_wine_class(
                    input_values,
                    st.session_state["classification_scaler"],
                    st.session_state["classification_weights"],
                    st.session_state["classification_biases"],
                    target_names
                )

                st.success("Prediction Completed!")

                # Predicted Class

                st.subheader("Predicted Class")

                st.title(predicted_class)

                # Class Probabilities

                st.write("Class Probabilities")

                probability_df = pd.DataFrame({
                    "Class": target_names,
                    "Probability": probabilities
                })

                st.dataframe(probability_df)

                st.bar_chart(
                    probability_df.set_index("Class")
                )

                # Actual vs Predicted Comparison

                st.markdown("---")

                st.subheader("8. Actual vs Predicted Class")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Actual Class",
                        actual_class
                    )

                with col2:

                    st.metric(
                        "Predicted Class",
                        predicted_class
                    )

                # Check whether the user changed the original values

                same_sample = np.allclose(
                    np.array(input_values, dtype=float),
                    selected_sample
                )

                if same_sample:

                    if actual_class == predicted_class:

                        st.success(
                            "Correct Prediction! "
                            "The predicted class matches the actual class."
                        )

                        st.balloons()

                    else:

                        st.error(
                            "Incorrect Prediction! "
                            "The predicted class does not match the actual class."
                        )

                else:

                    st.warning(
                        "You changed one or more feature values. "
                        "The actual class shown belongs to the original "
                        "dataset sample, so it cannot be used to verify "
                        "the modified input."
                    )

            except ValueError as error:

                st.error(str(error))

    else:

        st.info(
            "Click 'Train Classification Model' to train the model "
            "and display evaluation results and prediction."
        )
