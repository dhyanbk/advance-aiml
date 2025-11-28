import numpy as np
import matplotlib.pyplot as plt

# Define activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

# Input range
x = np.linspace(-10, 10, 400)

# Compute outputs
y_sigmoid = sigmoid(x)
y_tanh = tanh(x)
y_relu = relu(x)
y_leaky_relu = leaky_relu(x)

# Plot
plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.plot(x, y_sigmoid, color='blue')
plt.title('Sigmoid Function')
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(x, y_tanh, color='orange')
plt.title('Tanh Function')
plt.grid(True)

plt.subplot(2, 2, 3)
plt.plot(x, y_relu, color='green')
plt.title('ReLU Function')
plt.grid(True)

plt.subplot(2, 2, 4)
plt.plot(x, y_leaky_relu, color='red')
plt.title('Leaky ReLU Function')
plt.grid(True)

plt.tight_layout()
plt.show()
