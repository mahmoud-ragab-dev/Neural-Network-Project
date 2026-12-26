# 🧠 Neural Network Project
## Interactive Neural Network Learning System Using Python and Streamlit

## 🚀 Live Demo

Try the application online:

[**Open Neural Network Project**](https://uhu6k6ngfk9fcqpfvab7jy.streamlit.app/)

---

## 📌 Project Overview

The Neural Network Project is an interactive educational application developed using Python and Streamlit.

The main goal of this project is to help students understand the fundamental concepts of Artificial Neural Networks through practical examples and interactive experiments.

The application allows users to change parameters, perform experiments, observe calculations, and visualize results through a simple and interactive interface.

The project covers different stages of neural network learning, from forward propagation to classification.

## 🎯 Project Objectives

- Understand the basic structure of Artificial Neural Networks.
- Learn how data moves through neural network layers.
- Understand forward propagation and activation functions.
- Learn about loss functions and backpropagation.
- Explore the effect of different learning rates.
- Understand regularization techniques.
- Demonstrate overfitting and its effects.
- Build and evaluate a neural network classification model.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Mathematical operations and neural network calculations |
| Pandas | Data handling |
| Matplotlib | Data visualization |
| Scikit-learn | Dataset loading, preprocessing, and evaluation |
| Streamlit | Interactive web application interface |

## 📂 Project Structure

```text
Neural-Network-Project/
│
├── app.py
│
├── modules/
│   ├── __init__.py
│   ├── forward.py
│   ├── backpropagation.py
│   ├── training.py
│   ├── regularization.py
│   ├── dropout.py
│   ├── overfitting.py
│   └── classification.py
│
├── tests/
│   └── test_classification.py
│
├── README.md
└── requirements.txt
```

### Main Files Description

- **app.py:** The main application file. It creates the Streamlit interface and connects the different project sections.
- **forward.py:** Contains functions related to forward propagation.
- **backpropagation.py:** Contains backpropagation calculations.
- **training.py:** Handles neural network training operations.
- **regularization.py:** Contains regularization-related functionality.
- **dropout.py:** Demonstrates the dropout technique.
- **overfitting.py:** Contains functionality for the overfitting experiment.
- **classification.py:** Contains the classification model, training, and prediction functions.
- **test_classification.py:** Used to test the classification functionality.
- **requirements.txt:** Contains the Python packages required to run the application.

## 📚 Application Sections

The application consists of six main sections:

### 1. Home

The Home page provides an overview of the project and introduces its main features.

It displays general information about the application, including the dataset and the neural network framework.

### 2. Forward Propagation

This section explains how input data moves through the layers of a neural network.

Users can:
- Select the number of input features.
- Change the hidden layer sizes.
- Choose an activation function.
- Enter input values.
- Observe the calculated values of the network layers.

Supported activation functions:
- ReLU
- Sigmoid
- Tanh

### 3. Training & Backpropagation

This section demonstrates how a neural network learns by calculating errors and updating its parameters.

It includes:
- Mean Squared Error (MSE).
- Backpropagation.
- Numerical gradient checking.
- Weight updates.
- Learning rate comparison.
- Cost versus iterations visualization.

Users can compare different learning rates and observe their effects on training.

### 4. Regularization

This section explains how regularization techniques help control model complexity and reduce overfitting.

It demonstrates:
- L1 Regularization.
- L2 Regularization.
- Weight Decay.
- Dropout.

The application allows users to compare training results with and without regularization.

### 5. Overfitting

This section demonstrates the difference between training performance and validation performance.

It includes:
- Training and validation datasets.
- Training loss curves.
- Validation loss curves.
- Comparison between training and validation errors.

The experiment helps users understand how overfitting occurs when a model performs well on training data but does not generalize as well to unseen data.

### 6. Classification

This section demonstrates a complete classification task using the Wine Dataset.

The application includes:
- Dataset loading.
- Data preprocessing and feature scaling.
- Training, validation, and testing datasets.
- A neural network with two hidden layers.
- Model training.
- Early stopping.
- Training and validation accuracy.
- Test accuracy.
- Confusion matrix.
- Classification report.
- Prediction of input samples.

## 🍷 Dataset

The classification section uses the **Wine Dataset** provided by Scikit-learn.

### Dataset Information

| Property | Value |
|---|---|
| Total Samples | 178 |
| Number of Features | 13 |
| Number of Classes | 3 |
| Training Samples | 124 |
| Validation Samples | 27 |
| Testing Samples | 27 |

The dataset is divided into training, validation, and testing sets.

Feature scaling is performed using StandardScaler.

## 📊 Model Evaluation

The classification model is evaluated using several performance metrics:

- **Accuracy:** Measures the percentage of correct predictions.
- **Confusion Matrix:** Shows the relationship between actual and predicted classes.
- **Precision:** Measures how many positive predictions are correct for each class.
- **Recall:** Measures how many actual samples are correctly identified.
- **F1-score:** Combines precision and recall into one metric.

The displayed results depend on the dataset split and training configuration.

## ⚙️ Installation and Running

Follow these steps to run the application locally.

### 1. Clone the Repository

```bash
git clone https://github.com/mahmoud-ragab-dev/Neural-Network-Project.git
```

### 2. Open the Project Folder

```bash
cd Neural-Network-Project
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 🌐 Project Links

- **GitHub Repository:** [Neural Network Project](https://github.com/mahmoud-ragab-dev/Neural-Network-Project)
- **Live Application:** [Try the Project](https://uhu6k6ngfk9fcqpfvab7jy.streamlit.app/)

## 👨‍💻 Project Information

| Information | Details |
|---|---|
| Project Name | Neural Network Project |
| Project Type | Educational Interactive Application |
| Programming Language | Python |
| Framework | Streamlit |
| Main Dataset | Wine Dataset |

## 📝 Conclusion

This project provides an interactive way to understand the fundamental concepts of Artificial Neural Networks.

By combining mathematical calculations, practical experiments, visualizations, and a classification task, the application helps students connect theoretical knowledge with practical implementation.

The project aims to make learning neural networks easier through experimentation and interactive visualization.
