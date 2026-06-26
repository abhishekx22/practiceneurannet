import numpy as np

# Values
inputs  = np.array([[1], [2.2], [3.6]])

weights = np.array([[0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6],
                    [0.7, 0.8, 0.9]])

biases  = np.array([[1], [-0.6], [-1]])

# Sigmoid function
def sigmoid(z):
    return 1/(1 + np.exp(-z))

print("=== Equation 1.4 ===")
for i in range(3):
    z = np.dot(weights[i], inputs.flatten()) + biases[i][0]
    output = sigmoid(z)
    print(f"Neuron {i+1}: {output:.4f}")

# Equation 1.22 — Matrix form
print("\n=== Equation 1.22 ===")
a = sigmoid(np.dot(weights, inputs) + biases)
for i in range(3):
    print(f"Neuron {i+1}: {a[i][0]:.4f}")
