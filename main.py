# main.py

import numpy as np
from neural_network import NeuralNetwork
import visualizer
from cleanup import remove_graphs

OUTPUT_DIR = "outputs"

def run_simulation():
    remove_graphs()
    
    input_example = np.array([[0, 1]])
    target_output = np.array([[1]])
    learning_rate = 0.5
    
    nn = NeuralNetwork(input_size=2, hidden_size=2, output_size=1)
    history = [] 

    # Use 101 to include step 100
    for step in range(101):
        predictions = nn.forward_pass(input_example)
        nn.backward_pass(input_example, target_output, predictions, learning_rate)

        # This will now capture 0, 10, 20... up to 100
        if step % 10 == 0:
            state = {'Step': step}
            # Ensure these match the flattened order of your NN weights
            state.update({f'WIH_{i}': w for i, w in enumerate(nn.weights_input_hidden.flatten())})
            state.update({f'WHO_{i}': w for i, w in enumerate(nn.weights_hidden_output.flatten())})
            history.append(state)
            print(f"Step {step} - Recorded state.")

    # 4. Generate final dashboard
    visualizer.plot_final_summary(nn, history)

if __name__ == "__main__":
    run_simulation()