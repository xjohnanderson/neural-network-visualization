import numpy as np
from neural_network import NeuralNetwork
import visualizer
from cleanup import remove_graphs

def run_simulation():
    remove_graphs()
    input_example = np.array([[0, 1]])
    target_output = np.array([[1]])
    learning_rate = 0.5
    nn = NeuralNetwork(input_size=2, hidden_size=2, output_size=1)

    for step in range(100):
        predictions = nn.forward_pass(input_example)
        nn.backward_pass(input_example, target_output, predictions, learning_rate)

        # Visualize only every 10 steps to save space and time
        if step % 10 == 0:
            print(f"Step {step} - Prediction: {predictions[0,0]:.4f}")
            visualizer.plot_network_snapshot(nn, step)
            visualizer.plot_activation_curve(nn.hidden_layer_input, nn.hidden_layer_output, step, "Hidden")
            visualizer.plot_error_analysis(predictions, target_output, nn.output_error, step)
            visualizer.plot_output_delta(nn, step)
            visualizer.plot_hidden_error_propagation(nn, step)

if __name__ == "__main__":
    run_simulation()