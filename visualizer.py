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
    # Expanded canvas for four distinct research panels
    fig = plt.figure(figsize=(32, 12))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1.2, 0.8, 0.8])
    ax_graph = fig.add_subplot(gs[0])
    ax_weights = fig.add_subplot(gs[1])
    ax_acts = fig.add_subplot(gs[2])
    ax_errs = fig.add_subplot(gs[3])
    
    # 1. Topology
    G = nx.DiGraph()
    for i in range(nn.input_size):
        for h in range(nn.hidden_size):
            G.add_edge(f'I{i}', f'H{h}', weight=nn.weights_input_hidden[i, h])
    for h in range(nn.hidden_size):
        for o in range(nn.output_size):
            G.add_edge(f'H{h}', f'O{o}', weight=nn.weights_hidden_output[h, o])
    
    pos = {**{f'I{i}': (0, i) for i in range(nn.input_size)},
           **{f'H{i}': (1, i) for i in range(nn.hidden_size)},
           **{f'O{i}': (2, i) for i in range(nn.output_size)}}
    
    nx.draw(G, pos, ax=ax_graph, with_labels=True, node_size=1500, node_color='skyblue', font_weight='bold')
    edge_labels = {(u, v): f"{d['weight']:.3f}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, ax=ax_graph, edge_labels=edge_labels, font_size=9)
    ax_graph.set_title("Final Network Topology", fontsize=14, pad=20)
    
    # 2. Data Processing
    df = pd.DataFrame(history).round(4) # Increased precision for deltas
    
    w_cols = [c for c in df.columns if 'W' in c or c == 'Step']
    a_cols = [c for c in df.columns if 'Act' in c or c == 'Step']
    e_cols = [c for c in df.columns if 'Δ' in c or c == 'Step']
    
    # 3. Weight Table
    ax_weights.axis('off')
    ax_weights.set_title("Weight Evolution", fontsize=14, pad=20)
    t_w = ax_weights.table(cellText=df[w_cols].values, colLabels=w_cols, loc='center', cellLoc='center')
    t_w.auto_set_font_size(False); t_w.set_fontsize(9); t_w.scale(1, 2.2)

    # 4. Activation Table
    ax_acts.axis('off')
    ax_acts.set_title("Activation Evolution", fontsize=14, pad=20)
    t_a = ax_acts.table(cellText=df[a_cols].values, colLabels=a_cols, loc='center', cellLoc='center')
    t_a.auto_set_font_size(False); t_a.set_fontsize(9); t_a.scale(1, 2.2)

    # 5. Error Signal Table (Replacing the propagation graphs)
    ax_errs.axis('off')
    ax_errs.set_title("Hidden Δ (Error Signals)", fontsize=14, pad=20)
    t_e = ax_errs.table(cellText=df[e_cols].values, colLabels=e_cols, loc='center', cellLoc='center')
    t_e.auto_set_font_size(False); t_e.set_fontsize(9); t_e.scale(1, 2.2)
    
    plt.suptitle("Neural Network Research Dashboard: Full Audit Trail", fontsize=20, y=0.98)
    plt.savefig(os.path.join(OUTPUT_DIR, "final_summary.png"), dpi=300, bbox_inches='tight')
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

