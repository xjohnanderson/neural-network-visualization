# visualizer.py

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

def plot_final_summary(nn, history):
    fig = plt.figure(figsize=(24, 10))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2])
    ax_graph = fig.add_subplot(gs[0])
    ax_table = fig.add_subplot(gs[1])
    
    # 1. Topology with all edges
    G = nx.DiGraph()
    # Input to Hidden
    for i in range(nn.input_size):
        for h in range(nn.hidden_size):
            G.add_edge(f'I{i}', f'H{h}', weight=nn.weights_input_hidden[i, h])
    # Hidden to Output (Added this loop to complete the topology)
    for h in range(nn.hidden_size):
        for o in range(nn.output_size):
            G.add_edge(f'H{h}', f'O{o}', weight=nn.weights_hidden_output[h, o])
    
    pos = {**{f'I{i}': (0, i) for i in range(nn.input_size)},
           **{f'H{i}': (1, i) for i in range(nn.hidden_size)},
           **{f'O{i}': (2, i) for i in range(nn.output_size)}}
    
    nx.draw(G, pos, ax=ax_graph, with_labels=True, node_size=1500, node_color='skyblue')
    
    # Edge Labels (3 decimal places)
    edge_labels = {(u, v): f"{d['weight']:.3f}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, ax=ax_graph, edge_labels=edge_labels)
    ax_graph.set_title("Network Topology (Final State)")
    
    # 2. Table with step 100 included
    df = pd.DataFrame(history)
    df_rounded = df.round(3)
    
    ax_table.axis('off')
    table = ax_table.table(cellText=df_rounded.values, colLabels=df_rounded.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.5)
    
    plt.suptitle("Neural Network Training Dashboard (Steps 0-100)", fontsize=16)
    plt.savefig(os.path.join(OUTPUT_DIR, "final_summary.png"), dpi=300)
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

    