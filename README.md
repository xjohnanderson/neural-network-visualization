
```markdown
# Neural Network Visualization

A research-oriented tool designed to visualize the internal mechanics of a feedforward neural network as it learns. By generating sequential snapshot artifacts during the training process, it allows for deep inspection of activation patterns and gradient propagation without requiring a GUI.



---

## Project Structure

```text
neural-network-visualization/
├── main.py                # Entry point: runs the simulation loop
├── neural_network.py      # Core logic: Feedforward and Backprop
├── visualizer.py          # Visualization engine (headless compatible)
├── cleanup.py             # Utility to purge stale experiment artifacts
└── requirements.txt       # Dependencies

```

---

## Features

* **Headless-Compatible Architecture**: Configured with the `Agg` backend to run in remote containers (GitHub Codespaces, SSH servers) without needing a GUI display.
* **Dynamic Visual Telemetry**:
* **Network Graphs**: Maps topology and node activations.
* **Activation Curves**: Plots node inputs against the sigmoid function.
* **Error Propagation**: Visualizes output deltas and hidden neuron contributions.


* **Experiment Tracking**: Generates indexed filenames (e.g., `step_10_network.png`), preventing overwrites and enabling timelapse analysis.

---

## Usage

1. **Install dependencies**:
```bash
pip install -r requirements.txt

```


2. **Run the Simulation**:
Executes the training loop for 100 iterations, capturing logs every 10 steps.
```bash
python3 main.py

```


3. **Cleanup Artifacts**:
Purge all generated `.png` graphs to reset your workspace.
```bash
python3 cleanup.py

```



---

## Technical Notes

* **Backpropagation Logic**: Calculates `output_delta` and `hidden_delta` to perform gradient descent updates on weight and bias matrices.
* **Visualization Strategy**: The `visualizer` functions as an *observer*, performing state inspection on the `NeuralNetwork` instance attributes (`self.weights`, `self.hidden_layer_output`) to render the current "knowledge" of the network.

```

