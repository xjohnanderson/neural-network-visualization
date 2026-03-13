import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from neural_network import sigmoid, sigmoid_derivative
import pandas as pd
import os

OUTPUT_DIR = "outputs"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def plot_network_snapshot(nn, step, title="Neural Network State"):
    """
    Consolidated dashboard: Left = Graph (Topology + Weights), Right = Weight Value Table.
    """
    fig = plt.figure(figsize=(18, 7))
    ax_graph = fig.add_subplot(1, 2, 1)
    ax_table = fig.add_subplot(1, 2, 2)
    
    # 1. Graph Visualization (Left)
    G = nx.DiGraph()
    input_nodes = [f'I{i}' for i in range(nn.input_size)]
    hidden_nodes = [f'H{i}' for i in range(nn.hidden_size)]
    output_nodes = [f'O{i}' for i in range(nn.output_size)]
    G.add_nodes_from(input_nodes + hidden_nodes + output_nodes)
    
    for i in range(nn.input_size):
        for h in range(nn.hidden_size):
            G.add_edge(f'I{i}', f'H{h}', weight=nn.weights_input_hidden[i, h])
    for h in range(nn.hidden_size):
        for o in range(nn.output_size):
            G.add_edge(f'H{h}', f'O{o}', weight=nn.weights_hidden_output[h, o])
    
    pos = {**{n: (0, i) for i, n in enumerate(input_nodes)},
           **{n: (1, i) for i, n in enumerate(hidden_nodes)},
           **{n: (2, i) for i, n in enumerate(output_nodes)}}
    
    node_colors = ['lightgray' if n.startswith('I') else 
                   plt.cm.viridis(nn.hidden_layer_output[0, int(n[1:])]) if n.startswith('H') 
                   else 'salmon' for n in G.nodes()]
    
    nx.draw(G, pos, ax=ax_graph, with_labels=True, node_size=1500, node_color=node_colors, edge_color='gray')
    edge_labels = { (u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True) }
    nx.draw_networkx_edge_labels(G, pos, ax=ax_graph, edge_labels=edge_labels)
    ax_graph.set_title(f"Topology at Step {step}")
    
    # 2. Weight Table (Right)
    weights_ih = nn.weights_input_hidden.flatten()
    weights_ho = nn.weights_hidden_output.flatten()
    df = pd.DataFrame({
        'Parameter': [f'W_IH_{i}' for i in range(len(weights_ih))] + [f'W_HO_{i}' for i in range(len(weights_ho))],
        'Value': np.concatenate([weights_ih, weights_ho])
    })
    
    ax_table.axis('off')
    table = ax_table.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    plt.suptitle(f"{title} - Step {step}")
    plt.savefig(os.path.join(OUTPUT_DIR, f"step_{step}_summary.png"))
    plt.close()

def plot_activation_curve(weighted_sums, activations, step, layer_name):
    x = np.linspace(-5, 5, 100)
    plt.figure(figsize=(8, 5))
    plt.plot(x, sigmoid(x), label='Sigmoid')
    ws_flat, act_flat = weighted_sums.flatten(), activations.flatten()
    for i, (ws, act) in enumerate(zip(ws_flat, act_flat)):
        plt.plot(ws, act, 'ro')
    plt.title(f'Step {step}: Activation {layer_name}')
    plt.savefig(os.path.join(OUTPUT_DIR, f"step_{step}_activation.png"))
    plt.close()

def plot_error_analysis(predictions, targets, error, step):
    plt.figure(figsize=(6, 4))
    plt.bar(['Pred', 'Target'], [predictions.flatten()[0], targets.flatten()[0]])
    plt.title(f'Step {step} Error: {error.flatten()[0]:.4f}')
    plt.savefig(os.path.join(OUTPUT_DIR, f"step_{step}_error.png"))

    plt.close()

def plot_output_delta(nn, step):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    x_range = np.linspace(-0.1, 1.1, 100)
    ax1.plot(x_range, sigmoid_derivative(x_range))
    pred = nn.predictions[0, 0]
    ax1.plot(pred, sigmoid_derivative(pred), 'ro')
    ax2.bar(['Error', 'Deriv', 'Delta'], [nn.output_error[0,0], sigmoid_derivative(pred), nn.output_delta[0,0]])
    plt.savefig(os.path.join(OUTPUT_DIR, f"step_{step}_delta.png"))

    plt.close()

def plot_hidden_error_propagation(nn, step):
    fig, axes = plt.subplots(1, nn.hidden_size, figsize=(12, 4))
    if nn.hidden_size == 1: axes = [axes]
    for i in range(nn.hidden_size):
        err = nn.output_delta[0, 0] * nn.weights_hidden_output[i, 0]
        axes[i].bar(['Contrib'], [err])
        axes[i].set_title(f'Neuron H{i} Error')
    plt.savefig(os.path.join(OUTPUT_DIR, f"step_{step}_hidden_error.png"))

    plt.close()

    