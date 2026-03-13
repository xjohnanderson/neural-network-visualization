# neural_network.py

import numpy as np

def sigmoid(x):
    """Calculates the sigmoid activation function: $$ \sigma(x) = \frac{1}{1 + e^{-x}} $$"""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Calculates the derivative of the sigmoid function: $$ f'(x) = x(1-x) $$"""
    return x * (1 - x)

class NeuralNetwork:
    """A simple feedforward neural network with one hidden layer."""
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.initialize_weights()

    def initialize_weights(self):
        """Initializes weights and biases for the neural network."""
        self.weights_input_hidden = np.random.uniform(size=(self.input_size, self.hidden_size))
        self.bias_hidden = np.zeros((1, self.hidden_size))

        self.weights_hidden_output = np.random.uniform(size=(self.hidden_size, self.output_size))
        self.bias_output = np.zeros((1, self.output_size))
        print("Weights and biases initialized.")

    def forward_pass(self, inputs):
        """Performs a forward pass and stores the result as an instance attribute."""
        self.hidden_layer_input = np.dot(inputs, self.weights_input_hidden) + self.bias_hidden
        self.hidden_layer_output = sigmoid(self.hidden_layer_input)

        self.output_layer_input = np.dot(self.hidden_layer_output, self.weights_hidden_output) + self.bias_output
        
        # Store as self.predictions for downstream access by the visualizer
        self.predictions = sigmoid(self.output_layer_input)
        
        return self.predictions

    def backward_pass(self, inputs, targets, predictions, learning_rate):
        """Performs backpropagation to update weights and biases."""
        self.output_error = targets - predictions
        self.output_delta = self.output_error * sigmoid_derivative(predictions)

        self.hidden_error = self.output_delta.dot(self.weights_hidden_output.T)
        self.hidden_delta = self.hidden_error * sigmoid_derivative(self.hidden_layer_output)

        # Weight/Bias updates
        self.weights_hidden_output += self.hidden_layer_output.T.dot(self.output_delta) * learning_rate
        self.bias_output += np.sum(self.output_delta, axis=0, keepdims=True) * learning_rate
        self.weights_input_hidden += inputs.T.dot(self.hidden_delta) * learning_rate
        self.bias_hidden += np.sum(self.hidden_delta, axis=0, keepdims=True) * learning_rate
        print("Weights and biases updated via backward pass.")