# Handwritten Digit Recognition using Neural Networks (MNIST Dataset)

## 🧾 Project Overview
This project implements an end-to-end **handwritten digit recognition system** using **Neural Networks** with **TensorFlow/Keras**. It aims to classify images of digits (0-9) from the MNIST dataset with high accuracy and visualizes model predictions for verification.

Before starting this project, I explored the following:
- Introduction to **Deep Learning (DL)** and **Neural Networks (NN)**
- Perceptron: the simplest neural network
- Common deep learning terminology
- Training a perceptron using **scikit-learn**
- Differences between **TensorFlow**, **Keras**, and **PyTorch**

## 🛠 Features
- Loading and exploring the **MNIST dataset**
- Visualizing sample handwritten digits
- Preprocessing data for neural network input
- Building a **neural network** architecture
- Compiling the model with appropriate optimizer and loss function
- Training the model on the training set
- Evaluating performance with **accuracy metrics** and **confusion matrix**
- Visualizing predictions on test samples
- Exporting the trained model in **.h5 format** for deployment readiness

## 🧠 Tech Stack
- **Python**
- **TensorFlow**
- **Keras**
- **Deep Learning**
- **Neural Networks**
- **MNIST Dataset**
- **Data Visualization**
- **Model Evaluation**
- **Confusion Matrix**

## 📈 Results
- Model achieved [add your accuracy]% test accuracy
- Confusion matrix visualized to understand prediction distribution
- Predictions can be tested on new handwritten digit images

## 📝 Usage
```python
# Load trained model
from tensorflow.keras.models import load_model
model = load_model("mnist_nn_model.h5")

# Predict a single image
import numpy as np
prediction = model.predict(np.expand_dims(test_image, axis=0))
predicted_digit = np.argmax(prediction)
print("Predicted Digit:", predicted_digit)

