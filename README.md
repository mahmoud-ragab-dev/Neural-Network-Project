# 🧠 Neural Network Project
## Interactive Neural Network Learning System Using Python and Streamlit

## 🚀 Live Demo
Try the application online:

[**Open Neural Network Project**](https://uhuh6k6ngfk9fcqpfvab7jy.streamlit.app)

---

## 📌 Project Overview

The Neural Network Project is an interactive educational application developed using Python and Streamlit.

The main purpose of this project is to help students understand how Artificial Neural Networks work through practical examples and interactive experiments.

Instead of only explaining neural network concepts theoretically, the application allows users to change parameters, run experiments, observe calculations, and visualize results.

The project covers the main stages of neural network learning, from forward propagation to classification.

## 🎯 Project Objectives

- Understand the structure of Artificial Neural Networks.
- Learn how forward propagation works.
- Understand loss functions and backpropagation.
- Explore different learning rates and their effects.
- Understand regularization techniques.
- Demonstrate overfitting and how to reduce it.
- Build and evaluate a neural network classification model.

## 🛠️ Technologies Used

- **Python:** Main programming language.
- **NumPy:** Mathematical operations and neural network calculations.
- **Pandas:** Data handling.
- **Matplotlib:** Data visualization and plotting.
- **Scikit-learn:** Dataset loading, preprocessing, and evaluation.
- **Streamlit:** Interactive web application interface.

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

### Main Files

- **app.py:** The main application file. It displays the interface and connects the different project modules.
- **forward.py:** Contains forward propagation calculations.
- **backpropagation.py:** Contains backpropagation-related calculations.
- **training.py:** Handles neural network training.
- **regularization.py:** Implements regularization techniques.
- **dropout.py:** Demonstrates the dropout technique.
- **overfitting.py:** Provides experiments related to overfitting.
- **classification.py:** Contains the classification model and its functions.
- **test_classification.py:** Tests the classification functionality.
- **requirements.txt:** Contains the required Python packages.

## 📚 Project Sections

### 1. Forward Propagation

This section explains how input data moves through a neural network.

Users can:
- Select the number of input features.
- Change hidden layer sizes.
- Choose an activation function.
- Enter input values.
- View the calculated outputs of the network layers.

Supported activation functions:
- ReLU
- Sigmoid
- Tanh

### 2. Training & Backpropagation

This section demonstrates how a neural network learns by calculating errors and updating its parameters.

It includes:
- Loss calculation using Mean Squared Error (MSE).
- Backpropagation.
- Numerical gradient checking.
- Weight updates.
- Comparison between different learning rates.
- Cost versus iterations visualization.

### 3. Regularization

This section explains how regularization helps control model complexity and reduce overfitting.

It demonstrates:
- L1 Regularization.
- L2 Regularization.
- Weight Decay.
- Dropout.

Users can compare model training results with and without regularization.

### 4. Overfitting

This section demonstrates the difference between training performance and validation performance.

It provides:
- Training and validation datasets.
- Training and validation loss curves.
- An experiment showing how overfitting can occur.
- A comparison between training loss and validation loss.

### 5. Classification

This section uses the Wine Dataset to demonstrate a complete classification task.

The application includes:
- Dataset loading and preprocessing.
- Training, validation, and testing data.
- A neural network with two hidden layers.
- Model training with early stopping.
- Training and validation accuracy.
- Test accuracy.
- Confusion matrix.
- Classification report.
- Prediction of new input samples.

### 6. Home

The Home page provides an overview of the application and its main features.

## 🍷 Dataset

The classification section uses the **Wine Dataset** from Scikit-learn.

Dataset information:
- Total samples: 178
- Features: 13
- Classes: 3

The dataset is divided into:
- Training set: 124 samples.
- Validation set: 27 samples.
- Testing set: 27 samples.

Feature scaling is performed using StandardScaler.

## 📊 Model Evaluation

The classification model is evaluated using:
- Accuracy.
- Confusion Matrix.
- Precision.
- Recall.
- F1-score.

The test results depend on the dataset split and training configuration.

## ⚙️ Installation and Running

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

The application will open in your web browser.

## 👨‍💻 Project Information

**Project Name:** Neural Network Project

**Type:** Educational Interactive Application

**Framework:** Streamlit

**Language:** Python

**GitHub Repository:** [Neural-Network-Project](https://github.com/mahmoud-ragab-dev/Neural-Network-Project)

**Live Application:** [Open Project](https://uhuh6k6ngfk9fcqpfvab7jy.streamlit.app)

---

## 📝 Conclusion

This project provides a practical way to understand the fundamental concepts of Artificial Neural Networks.

By combining mathematical calculations, interactive experiments, visualizations, and a classification task, the application helps students connect theoretical concepts with practical implementation.
