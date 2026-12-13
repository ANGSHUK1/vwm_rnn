"""
Utility functions for the visual working memory RNN.

This module provides essential utility functions for data generation, visualization,
model saving/loading, and result analysis. It includes functions for generating
input stimuli, target representations, plotting training history, and managing
model checkpoints.

Author: Derek Jinyu Dong
Date: 2024-2025
"""

import torch
import matplotlib.pyplot as plt
import json
import numpy as np
import math
import os, gc, yaml

from rnn import *
from config import *

def generate_target(presence, theta, stimuli_present=True):
    """Generate target output vectors from orientations and presence masks."""
    max_item_num = presence.shape[1]
    device = presence.device
    u_0 = torch.zeros(presence.size(0), 2 * max_item_num, device=device)
    
    # Convert orientations to cosine/sine pairs for each item
    for i in range(max_item_num):
        u_0[:, 2 * i] = presence[:, i] * ( torch.cos(theta[:, i]) )
        u_0[:, 2 * i + 1] = presence[:, i] * ( torch.sin(theta[:, i]) )
    u_t = u_0 * (1 if stimuli_present else 0) 
    return u_t



def compute_projection(cos_theta, sin_theta, presence):
    u_0 = torch.stack((
        1 + cos_theta / math.sqrt(2) + sin_theta / math.sqrt(6),
        1 - cos_theta / math.sqrt(2) + sin_theta / math.sqrt(6),
        1 - 2 * sin_theta / math.sqrt(6),
    ), dim=-1) * presence.unsqueeze(-1)  # (num_trials, max_item_num, 3)
    return u_0

def wrap(x, period):
    return (x + period / 2) % period - period / 2


def generate_input(presence, theta_colour, theta_orient,
                   probe_idx=None, cue_type=None,
                   noise_level_color=0.0, noise_level_orient=0.0,
                   T_init=20, T_stimi=500, T_delay=1000, T_decode=500, dt=10):
    """
    Builds the per-time-step inputs for VonMisesPopulation.

    presence     : (N, M) bool/0-1, which item slots are shown
    theta_colour : (N, M) colour in [-pi, pi)
    theta_orient : (N, M) orientation in [-pi/2, pi/2)
    cue_type     : 0 = cue colour -> report orient, 1 = cue orient -> report colour

    Phases:
        init   p = [0, 0], random angles, present items
        stim   p = [1, 1], true angles,   present items
        delay  p = [0, 0], true angles,   present items
        decode p = [1, 0] (cue colour) or [0, 1] (cue orient), probed item only

    Returns:
        theta   (N, steps, M)  colour fed in at each step
        Phi     (N, steps, M)  orientation fed in at each step
        p       (N, steps, 2)  gates [p1 colour, p2 orient]
        mask    (N, steps, M)  bool, items fed in at each step
        target_model  (N, 4)   [cos col, sin col, cos ori, sin ori] of probed item
        target_thetas (N,)     angle of the feature to report
        report_mask   (N, 4)   1 on the feature to report
        dec_mask      (steps,) 1 during decode
        probe_idx, cue_type (N,)
    """
    num_trials, max_item_num = presence.shape
    device = presence.device
    ar = torch.arange(num_trials, device=device)
    presence = presence.bool()

    # ---- time steps per phase ----
    n_init, n_stim = int(T_init / dt), int(T_stimi / dt)
    n_delay, n_dec = int(T_delay / dt), int(T_decode / dt)
    steps = n_init + n_stim + n_delay + n_dec
    init = slice(0, n_init)
    stim = slice(n_init, n_init + n_stim)
    dec = slice(n_init + n_stim + n_delay, steps)

    if probe_idx is None:
        probe_idx = torch.multinomial(presence.float(), 1).squeeze(-1)          # (N,)
    if cue_type is None:
        cue_type = torch.randint(0, 2, (num_trials,), device=device)            # (N,)

    col = wrap(theta_colour + noise_level_color * torch.randn_like(theta_colour), 2 * torch.pi)
    ori = wrap(theta_orient + noise_level_orient * torch.randn_like(theta_orient), 2 * torch.pi)

    theta = col[:, None, :].repeat(1, steps, 1)      
    Phi = ori[:, None, :].repeat(1, steps, 1)
    p = torch.zeros(num_trials, steps, 2, device=device)
    
    phase_matrix = torch.zeros(num_trials, steps, device = device)
    phase_matrix[:, stim] = 1; phase_matrix[:, dec] = 1
    
    #keeps track of which probe id (item num) per time 
    mask = presence[:, None, :].repeat(1, steps, 1)

    theta[:, init] = wrap(torch.zeros(num_trials, n_init, max_item_num, device=device) * 2 * torch.pi, 2 * torch.pi)
    Phi[:, init] = wrap(torch.zeros(num_trials, n_init, max_item_num, device=device) * 2*torch.pi, 2*torch.pi)

    p[:, stim] = 1.0

    p[:, dec] = F.one_hot(cue_type, 2).float()[:, None, :]
    mask[:, dec] = F.one_hot(probe_idx, max_item_num).bool()[:, None, :]

    dec_mask = torch.zeros(steps, device=device)
    dec_mask[dec] = 1.0

    th_c = theta_colour[ar, probe_idx]
    th_o = theta_orient[ar, probe_idx]
    
    phi_vec_for_model   = torch.stack([th_o.cos(),   th_o.sin()],   dim=-1)  # (3, 2)
    theta_vec_for_model = torch.stack([th_c.cos(), th_c.sin()], dim=-1)  # (3, 2)

    target_model = torch.where((cue_type == 0).unsqueeze(-1), phi_vec_for_model, theta_vec_for_model)
    target_thetas = torch.where(cue_type == 0, th_o, th_c)                                 # (N,)

    # report_ori = (cue_type == 0).float()[:, None]                 
    # report_mask = torch.cat([(1 - report_ori).expand(-1, 2), report_ori.expand(-1, 2)], dim=-1)

    return theta, Phi, p, phase_matrix, mask, target_model, target_thetas, cue_type

def plot_results(decoded_orientations_dict):
    """Plot decoded orientations over time with target references."""
    plt.figure(figsize=(5,4))
    time_steps = torch.tensor([step * dt for step in range(simul_steps)], device=device)

    # Plot response trajectories and target horizontal lines
    for angle_target, decoded_orientations in decoded_orientations_dict.items():
        line, = plt.plot(time_steps.cpu(), decoded_orientations, marker='o', linestyle='-', markersize=3)
        plt.axhline(y=angle_target, color=line.get_color(), linestyle='--')

    # Create legend elements
    response_legend = plt.Line2D([0], [0], color='blue', marker='o', linestyle='-', markersize=4, label='Response')
    target_legend = plt.Line2D([0], [0], color='blue', linestyle='--', label='Target')
    stimulus_period_legend = plt.Line2D([0], [0], color='orange', lw=5, alpha=0.4, label="Stimulus period")
    decode_period_legend = plt.Line2D([0], [0], color='green', lw=5, alpha=0.3, label="Decoding period")

    # Highlight task periods
    plt.axvspan(T_init, T_stimi + T_init, color='orange', alpha=0.15)        # Stimulus
    plt.axvspan(T_stimi + T_init + T_delay, T_simul, color='green', alpha=0.1)  # Decode
    plt.title('Decoded Memory Orientations vs. Time')
    plt.xlabel('Time Steps')
    plt.ylabel('Orientation (radians)')
    plt.grid(True)
    plt.legend(handles=[stimulus_period_legend, decode_period_legend, response_legend, target_legend], loc='upper right')
    # plt.show()

def plot_overall_training_history(iterations, overall_errors, overall_std, overall_activ, stage_switches, ):
    """Plot training curves for error (with std) and average firing rate. X轴为真实iteration号。"""
    fig, ax1 = plt.subplots(figsize=(8, 4))

    # Stage shading
    if stage_switches is not None and len(stage_switches) > 0:
        switches = [0] + list(stage_switches) + [iterations[-1]]
        for i in range(len(switches)-1):
            ax1.axvspan(switches[i]+1, switches[i+1], color='gray', alpha=0.12*(i%2+1), zorder=0)

    colormap = plt.cm.tab10
    err_color = colormap(1 % 10)    # Blue for errors
    activ_color = colormap(4 % 10)  # Orange for activations

    # Plot error curve with confidence bands
    line_error, = ax1.plot(
        iterations, overall_errors, label="Error", color=err_color, marker='o', markersize=2
    )
    ax1.fill_between(
        iterations,
        np.array(overall_errors) - np.array(overall_std),
        np.array(overall_errors) + np.array(overall_std),
        color=err_color,
        alpha=0.2,
        label="Error ± std"
    )
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Error Loss', color=err_color)
    ax1.tick_params(axis='y', labelcolor=err_color)
    ax1.grid(True)
    ax1.set_ylim(0, 2)

    # Annotate final error value with background box
    ax1.annotate(
        f"{overall_errors[-1]:.3f} rad",
        xy=(iterations[-1], overall_errors[-1]),
        xytext=(-20, -15), textcoords="offset points",
        color=err_color, fontsize=10, fontweight="bold",
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, boxstyle='round,pad=0.3')
    )

    # Plot activation on secondary y-axis
    ax2 = ax1.twinx()
    line_activ, = ax2.plot(
        iterations, overall_activ, label="Activation", color=activ_color, marker='o', markersize=2
    )
    ax2.set_ylabel('Ave Firing Rate (Hz)', color=activ_color)
    ax2.tick_params(axis='y', labelcolor=activ_color)

    # Annotate final activation value with background box
    ax2.annotate(
        f"{overall_activ[-1]:.3f} Hz",
        xy=(iterations[-1], overall_activ[-1]),
        xytext=(-20, -20), textcoords="offset points",
        color=activ_color, fontsize=10, fontweight="bold",
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, boxstyle='round,pad=0.3')
    )

    # Create global legend at bottom
    fig.legend(
        handles=[
            line_error,
            plt.Line2D([0], [0], color=err_color, alpha=0.2, lw=10, label="Error ± std"),
            line_activ,
        ],
        labels=["Error", "Error ± std", "Activation"],
        loc='lower center',
        ncol=3
    )

    plt.title('Training Error and Activation vs Iteration')
    fig.tight_layout()

    # Save training history plot
    file_path = os.path.join(model_dir, f'overall_training_history.png')
    plt.savefig(file_path, dpi=300)
    # plt.show()

def plot_group_training_history(iterations, group_errors, group_stds, group_activ, item_num):
    """Plot training history separately for each set size with dual y-axes."""
    num_groups = len(group_errors)

    fig, axes = plt.subplots(num_groups, 1, figsize=(8,2*num_groups), sharex=True)
    if num_groups == 1:  # Handle single group case
        axes = [axes]

    colormap = plt.cm.tab10
    err_color = colormap(1 % 10)    # Blue for errors
    activ_color = colormap(4 % 10)  # Orange for activations

    # Plot each set size in separate subplot
    for i, (errors, stds, activ) in enumerate(zip(group_errors, group_stds, group_activ)):
        errors = np.array(errors)
        stds = np.array(stds)

        # Plot error with confidence bands
        line_error, = axes[i].plot(
            iterations, errors, 
            label="Error",
            color=err_color,
        )
        axes[i].fill_between(
            iterations,
            errors - stds,
            errors + stds,
            color=err_color,
            alpha=0.2,
            label="Error ± std"
        )

        axes[i].set_ylabel("Absolute Error (rad)",color=err_color)
        axes[i].set_title(f"{item_num[i]} item. Loss and Activation vs Iteration")
        axes[i].tick_params(axis='y', labelcolor=err_color)
        axes[i].grid(True)
        axes[i].set_ylim(0, 2)

        # Plot firing rates on secondary axis
        ax2 = axes[i].twinx()
        line_activ, = ax2.plot(
            iterations, activ,
            label="Activation",
            color=activ_color,
        )
        ax2.set_ylabel('Ave Firing Rate (Hz)', color=activ_color)
        ax2.tick_params(axis='y', labelcolor=activ_color)

        # Annotate final values with background boxes
        ax2.annotate(
            f"{activ[-1]:.3f} Hz",
            xy=(iterations[-1], activ[-1]),
            xytext=(-20, -20), textcoords="offset points",
            color=activ_color, fontsize=10, fontweight="bold",
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, boxstyle='round,pad=0.3')
        )
        axes[i].annotate(
            f"{errors[-1]:.3f} rad",
            xy=(iterations[-1], errors[-1]),
            xytext=(-20, -15), textcoords="offset points",
            color=err_color, fontsize=10, fontweight="bold",
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, boxstyle='round,pad=0.3')
        )


    # Create global legend at bottom
    fig.legend(
        handles=[
            line_error,  # Line for Error
            plt.Line2D([0], [0], color=err_color, alpha=0.2, lw=10, label="Error ± std"),  # Legend for Error ± std
            line_activ,  # Line for Activation
        ],
        labels=["Error",  "Error ± std", "Activation"],
        loc='lower center',
        ncol=3
    )

    # Set x-axis label for bottom subplot
    axes[-1].set_xlabel("Iterations")

    # Save training history plot
    file_path = os.path.join(model_dir, f'group_training_history.png')
    plt.savefig(file_path, dpi=300)

    def plot_error_activ_vs_itemnum(errors, activs, plot_path):
        """Helper function to plot final values vs set size."""
        fig, ax1 = plt.subplots(figsize=(8, 6))
        
        # Plot error on primary y-axis
        line1, = ax1.plot(item_num, errors, marker='o', color=err_color, label='Error (rad)')
        ax1.set_xlabel('Item Number')
        ax1.set_ylabel('Error (rad)', color=err_color)
        ax1.tick_params(axis='y', labelcolor=err_color)
        ax1.grid(True)
        ax1.set_ylim(bottom=0)

        # Plot activation on secondary y-axis
        ax2 = ax1.twinx()
        line2, = ax2.plot(item_num, activs, marker='s', color=activ_color, label='Activation (Hz)')
        ax2.set_ylabel('Activation (Hz)', color=activ_color)
        ax2.tick_params(axis='y', labelcolor=activ_color)
        ax2.set_ylim(bottom=0)

        # Combined legend
        lines = [line1, line2]
        labels = [line.get_label() for line in lines]
        fig.legend(lines, labels, loc='lower center', ncol=2)
        
        plt.title('Error and Activation vs. Item Number')
        plt.savefig(plot_path, dpi=300)
        plt.close()
    
    # Generate comparison plots for first and final training states
    final_errors = [errors[-1] for errors in group_errors]
    final_activations = [activ[-1] for activ in group_activ]
    final_plot_path = os.path.join(model_dir, 'Final_error_activ_vs_itemnum.png')
    plot_error_activ_vs_itemnum(final_errors, final_activations, final_plot_path)
    
    first_errors = [errors[0] for errors in group_errors]
    first_activations = [activ[0] for activ in group_activ]
    first_plot_path = os.path.join(model_dir, 'First_error_activ_vs_itemnum.png')
    plot_error_activ_vs_itemnum(first_errors, first_activations, first_plot_path)
    

def save_model_and_history(model, history, model_dir, model_name="model", history_name="training_history.yaml"):
    """Save model state dict and training history to specified directory."""
    os.makedirs(model_dir, exist_ok=True)

    # Save model checkpoint
    if use_scripted_model:
        model_path = f'{model_dir}/models/scripted_{model_name}.pt'
        model.save(model_path)
    else:
        model_path = f'{model_dir}/models/{model_name}.pth'
        torch.save(model.state_dict(), model_path)

    # Save training metrics as YAML
    history_path = f'{model_dir}/{history_name}'
    with open(history_path, 'w') as f:
        yaml.dump(history, f, default_flow_style=False)

def load_model_and_history(model, model_dir, model_name="model", history_name="training_history.yaml", device = None):
    """Load model checkpoint and training history from directory."""
    history_path = f'{model_dir}/{history_name}'

    if os.path.exists(history_path):
        # Load training history to get latest iteration
        with open(history_path, 'r') as f:
            history = yaml.safe_load(f)
        # Determine if training is completed, if so, load the best model
        load_best = False
        if history.get("training_completed", False) and history.get("best_model_iter") is not None:
            model_name = "model_best"
            load_best = True
        else:
            iteration = history['iterations'][-1]
            model_name = f'model_iteration{iteration}'
        # Load model checkpoint
        if use_scripted_model:
            model_path = f'{model_dir}/models/scripted_{model_name}.pt'
            if os.path.exists(model_path):
                model = torch.jit.load(model_path, map_location=device)
                model.device = device
        else:
            model_path = f'{model_dir}/models/{model_name}.pth'
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, weights_only=False, map_location=device))
                model.device = device
    else:
        history = None

    return model, history

def plot_weights(model):
    """
    Plots the weight matrices B (input to neurons), W (recurrent), and F (neurons to output) side by side.

    Args:
        model (torch.nn.Module): RNN model containing weight matrices B, W, and F.
    """
    os.makedirs(model_dir, exist_ok=True)

    # Convert tensors to NumPy
    B_np = model.B.detach().cpu().numpy()
    F_np = model.F.detach().cpu().numpy()

    effective_W = model.W * model.dales_sign.view(1, -1)
    effective_W_np = effective_W.detach().cpu().numpy()

    # fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), gridspec_kw={'width_ratios': [1, 2.5, 1]})

    # Plot B (Input to Neurons)
    im0 = axes[0].imshow(B_np, cmap="seismic", vmin=-np.max(np.abs(B_np)), vmax=np.max(np.abs(B_np)))
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=-0.04)
    axes[0].set_title("Input-to-Neurons (B)", fontsize=14)
    axes[0].set_xlabel(f"Inputs ({B_np.shape[1]})", fontsize=12)
    axes[0].set_ylabel(f"Neurons ({B_np.shape[0]})", fontsize=12)

    # Plot W (Recurrent Weights)
    im1 = axes[1].imshow(effective_W_np, cmap="seismic", vmin=-np.max(np.abs(effective_W_np)), vmax=np.max(np.abs(effective_W_np)))
    fig.colorbar(im1, ax=axes[1], fraction=0.023, pad=0.04)
    axes[1].set_title("Recurrent Weights (W)", fontsize=14)
    axes[1].set_xlabel(f"Neurons ({effective_W_np.shape[1]})", fontsize=12)
    axes[1].set_ylabel(f"Neurons ({effective_W_np.shape[0]})", fontsize=12)

    # Plot F (Neurons to Output)
    im2 = axes[2].imshow(F_np.T, cmap="seismic", vmin=-np.max(np.abs(F_np)), vmax=np.max(np.abs(F_np)))
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=-0.04)
    axes[2].set_title("Neurons-to-Output (F.T)", fontsize=14)
    axes[2].set_xlabel(f"Outputs ({F_np.shape[0]})", fontsize=12)
    axes[2].set_ylabel(f"Neurons ({F_np.shape[1]})", fontsize=12)

    # Remove ticks
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_anchor("C")

    # Save figure
    save_path = os.path.join(model_dir, f"weights.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"All weight matrices plot saved at: {save_path}")
