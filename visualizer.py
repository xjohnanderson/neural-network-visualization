import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from neural_network import sigmoid, sigmoid_derivative

def plot_network_graph(nn, step, title="Architecture"):
    G = nx.DiGraph()
    input_nodes = [f'I{i}' for i in range(nn.input_size)]
    hidden_nodes = [f'H{i}' for i in range(nn.hidden_size)]
    output_nodes = [f'O{i}' for i in range(nn.output_size)]
    
    G.add_nodes_from(input_nodes + hidden_nodes + output_nodes)
    for i in input_nodes:
        for h in hidden_nodes: G.add_edge(i, h)
    for h in hidden_nodes:
        for o in output_nodes: G.add_edge(h, o)
    
    # Define the layout
    pos = {**{n: (0, i) for i, n in enumerate(input_nodes)},
           **{n: (1, i) for i, n in enumerate(hidden_nodes)},
           **{n: (2, i) for i, n in enumerate(output_nodes)}}
    
    # Calculate activation-based colors
    node_colors = []
    for node in G.nodes():
        if node.startswith('H'):
            activation = nn.hidden_layer_output[0, int(node[1:])]
            node_colors.append(plt.cm.viridis(activation))
        elif node.startswith('I'): node_colors.append('lightgray')
        else: node_colors.append('salmon')
            
    plt.figure(figsize=(10, 6))
    # Corrected: Explicitly passing 'pos'
    nx.draw(G, pos, with_labels=True, node_size=1500, node_color=node_colors, edge_color='gray')
    plt.title(f"{title} (Step {step})")
    plt.savefig(f"step_{step}_network.png")
    plt.close()

def plot_activation_curve(weighted_sums, activations, step, layer_name):
    x = np.linspace(-5, 5, 100)
    plt.figure(figsize=(8, 5))
    plt.plot(x, sigmoid(x), label='Sigmoid')
    ws_flat, act_flat = weighted_sums.flatten(), activations.flatten()
    for i, (ws, act) in enumerate(zip(ws_flat, act_flat)):
        plt.plot(ws, act, 'ro')
    plt.title(f'Step {step}: Activation {layer_name}')
    plt.savefig(f"step_{step}_activation.png")
    plt.close()

def plot_error_analysis(predictions, targets, error, step):
    plt.figure(figsize=(6, 4))
    plt.bar(['Pred', 'Target'], [predictions.flatten()[0], targets.flatten()[0]])
    plt.title(f'Step {step} Error: {error.flatten()[0]:.4f}')
    plt.savefig(f"step_{step}_error.png")
    plt.close()

def plot_output_delta(nn, step):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    x_range = np.linspace(-0.1, 1.1, 100)
    ax1.plot(x_range, sigmoid_derivative(x_range))
    pred = nn.predictions[0, 0]
    ax1.plot(pred, sigmoid_derivative(pred), 'ro')
    ax2.bar(['Error', 'Deriv', 'Delta'], [nn.output_error[0,0], sigmoid_derivative(pred), nn.output_delta[0,0]])
    plt.savefig(f"step_{step}_delta.png")
    plt.close()

def plot_hidden_error_propagation(nn, step):
    fig, axes = plt.subplots(1, nn.hidden_size, figsize=(12, 4))
    if nn.hidden_size == 1: axes = [axes]
    for i in range(nn.hidden_size):
        err = nn.output_delta[0, 0] * nn.weights_hidden_output[i, 0]
        axes[i].bar(['Contrib'], [err])
        axes[i].set_title(f'Neuron H{i} Error')
    plt.savefig(f"step_{step}_hidden_error.png")
    plt.close()