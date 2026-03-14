# main.py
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
    history = [] 

    for step in range(101):
        predictions = nn.forward_pass(input_example)
        nn.backward_pass(input_example, target_output, predictions, learning_rate)

        if step % 10 == 0:
            state = {'Step': step}
            # Weights
            state.update({f'WIH_{i}': w for i, w in enumerate(nn.weights_input_hidden.flatten())})
            state.update({f'WHO_{i}': w for i, w in enumerate(nn.weights_hidden_output.flatten())})
            # Activations
            state.update({f'Act_H{i}': a for i, a in enumerate(nn.hidden_layer_output.flatten())})
            state.update({f'Act_O{i}': a for i, a in enumerate(predictions.flatten())})
            # Error Signaling (New: Hidden Deltas)
            state.update({f'Δ_H{i}': d for i, d in enumerate(nn.hidden_delta.flatten())})
            
            history.append(state)
            
            print(f"Step {step} - Generating diagnostic plots...")
            visualizer.plot_error_analysis(predictions, target_output, nn.output_error, step)
            visualizer.plot_output_delta(nn, step)

    visualizer.plot_final_summary(nn, history)
    
if __name__ == "__main__":
    run_simulation()