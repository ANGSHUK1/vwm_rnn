"""
Training module for the visual working memory RNN.

This module contains training loops, loss functions, and evaluation metrics
for the biologically plausible RNN model. It implements multiple loss functions
including L2, sqrt-L2, and exponential similarity losses.

Author: Derek Jinyu Dong
Date: 2024-2025
"""

from xml.parsers.expat import model

import torch
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from early_stopping_pytorch.early_stopping import EarlyStopping
import yaml
import copy

from rnn import *
from config import *
from utils import save_model_and_history, generate_target, generate_input, load_model_and_history


def calc_eval_error(decoded_thetas: torch.Tensor, target_thetas: torch.Tensor, 
                   mask_color: torch.Tensor, mask_orient: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate evaluation-specific angular error between decoded and target orientations.
    
    Handles the wraparound at ±π properly.
    
    Args:
        decoded_thetas (torch.Tensor): Decoded orientations [trials, max_items]
        target_thetas (torch.Tensor): Ground truth angles [trials, max_items] 
        presence (torch.Tensor): Binary mask indicating item presence [trials, max_items]
        
    Returns:
        tuple: (mean_angular_error, variance_angular_error)
            - mean_angular_error (torch.Tensor): Scalar mean angular error
            - variance_angular_error (torch.Tensor): Scalar variance of angular errors
    """
    # Compute angular difference with proper wraparound handling
    angular_diff = ((target_thetas - decoded_thetas) + torch.pi) % (2 * torch.pi) - torch.pi

    err = angular_diff.abs()                        # (trials,), already per trial

    error_orient = err[mask_orient.bool()].mean()
    error_color  = err[mask_color.bool()].mean()

    var_orient = err[mask_orient.bool()].var()
    var_color = err[mask_color.bool()].var()

    # Compute statistics across trials
    return error_color, var_color, error_orient, var_orient


def _train_error_l2(u_hat: torch.Tensor, u_0: torch.Tensor, 
                   presence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate L2 training error.
    
    Computes squared L2 error between the time-averaged model output and
    the ground truth cosine/sine representations.
    
    Args:
        u_hat (torch.Tensor): Model readout [steps, trials, max_items*2]
        u_0 (torch.Tensor): Ground truth target [trials, max_items*2]
        presence (torch.Tensor): Binary mask [trials, max_items]
        
    Returns:
        tuple: (mean_error, variance_error) - scalar training error statistics
    """
    # Expand presence mask to cover both cos and sin components
    expanded_presence = presence.repeat_interleave(2, dim=1)
    
    # Calculate per-trial error with presence masking
    error_per_trial = ((u_0 - u_hat.mean(dim=0))**2 * expanded_presence).sum(dim=1) / presence.sum(dim=1)
    
    return error_per_trial.mean(), error_per_trial.var()


def _train_error_sqrtl2(u_hat: torch.Tensor, u_0: torch.Tensor, 
                       presence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate square-root L2 training error (more robust to outliers).
    
    Computes the square root of L2 norm between predicted and target
    2D vectors for each item.
    
    Args:
        u_hat (torch.Tensor): Model readout [steps, trials, max_items*2]
        u_0 (torch.Tensor): Ground truth target [trials, max_items*2]
        presence (torch.Tensor): Binary mask [trials, max_items]
        
    Returns:
        tuple: (mean_error, variance_error) - scalar training error statistics
    """
    steps, trials, _ = u_hat.shape
    
    # Reshape to separate items and their cos/sin components
    u_hat_reshaped = u_hat.reshape(steps, trials, -1, 2).mean(dim=0)  # [trials, max_items, 2]
    u_0_reshaped = u_0.reshape(trials, -1, 2)  # [trials, max_items, 2]
    
    # Calculate sqrt of L2 norm per item
    error_per_item = 10 * torch.linalg.norm(u_0_reshaped - u_hat_reshaped, dim=-1).sqrt()
    
    # Average over items with presence masking
    error_per_trial = (error_per_item * presence).sum(dim=1) / presence.sum(dim=1)
    
    return error_per_trial.mean(), error_per_trial.var()


def _train_error_exp(u_hat: torch.Tensor, u_0: torch.Tensor, 
                    presence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate exponential similarity-based training error.
    
    Uses angular distance and exponential decay to create a similarity-based
    loss function that emphasizes angular precision.
    
    Args:
        u_hat (torch.Tensor): Model readout [steps, trials, max_items*2]
        u_0 (torch.Tensor): Ground truth target [trials, max_items*2]
        presence (torch.Tensor): Binary mask [trials, max_items]
        
    Returns:
        tuple: (mean_error, variance_error) - scalar training error statistics
    """
    steps, trials, _ = u_hat.shape
    
    # Reshape to separate cos/sin components
    u_hat_reshaped = u_hat.reshape(steps, trials, -1, 2)  # [steps, trials, max_items, 2]
    u_0_reshaped = u_0.reshape(trials, -1, 2)  # [trials, max_items, 2]

    # Normalize predictions to unit length (project onto unit circle)
    u_hat_norm = F.normalize(u_hat_reshaped, dim=-1)
    
    # Average over time steps
    u_hat_reshaped_norm_mean = u_hat_norm.mean(dim=0)  # [trials, max_items, 2]

    # Compute cosine of angular error via dot product
    dot = torch.sum(u_0_reshaped * u_hat_reshaped_norm_mean, dim=-1)  # [trials, max_items]
    
    # Convert to angular distance and similarity score
    delta = torch.acos(torch.clamp(dot, -1, 1))  # Angular distance in [0, π]
    similarity = 10 * torch.exp(-3 * delta / torch.pi)  # Exponential similarity

    # Calculate negative similarity as loss
    error_per_trial = (-similarity * presence).sum(dim=1) / presence.sum(dim=1)
    
    return error_per_trial.mean(), error_per_trial.var()


def _train_error_rad(u_hat: torch.Tensor, u_0: torch.Tensor, 
                    presence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate angular (radian) training error.
    
    Directly computes angular error in radians between predicted and target
    orientations, similar to evaluation metric but used for training.
    
    Args:
        u_hat (torch.Tensor): Model readout [steps, trials, max_items*2]
        u_0 (torch.Tensor): Ground truth target [trials, max_items*2]
        presence (torch.Tensor): Binary mask [trials, max_items]
        
    Returns:
        tuple: (mean_error, variance_error) - scalar training error statistics
    """
    steps, trials, _ = u_hat.shape
    
    # Reshape to separate cos/sin components
    u_hat_reshaped = u_hat.reshape(steps, trials, -1, 2)  # [steps, trials, max_items, 2]
    u_0_reshaped = u_0.reshape(trials, -1, 2)  # [trials, max_items, 2]

    # Normalize predictions to unit length
    u_hat_norm = F.normalize(u_hat_reshaped, dim=-1)   # [steps, trials, items, 2]

    # Average over time steps
    u_hat_reshaped_norm_mean = u_hat_norm.mean(dim=0)  # [trials, max_items, 2]

    # 3) Compute cosine of the angular error 
    dot = torch.sum(u_0_reshaped * u_hat_reshaped_norm_mean, dim=-1)  # (trials, items)

    # 4) Recover Δθ and similarity S(Δθ)
    delta = torch.acos(dot)                    # in radians. [0, pi]

    # 5) Final loss =  delta
    error_per_trial = (delta*presence).sum(dim=1) / presence.sum(dim=1)   # -> (trials,)

    return error_per_trial.mean(), error_per_trial.var()


def _train_error_norml2(u_hat: torch.Tensor, u_0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate normalized L2 training error.

    Computes L2 error between normalized model output and normalized target
    cosine/sine representations of the probed item. Colour (dims 0:2) and
    orientation (dims 2:4) are each normalized to unit length at every time
    step, then averaged over steps before computing the L2 distance. Only the
    masked (reported) feature is scored.

    Args:
        u_hat (torch.Tensor): Model readout [steps, trials, 4]
                              (cos colour, sin colour, cos 2*orient, sin 2*orient)
        u_0 (torch.Tensor): Ground truth target of the probed item [trials, 4]
        mask (torch.Tensor): Binary loss mask [trials, 4], 1 on the reported feature's dims

    Returns:
        tuple: (mean_error, variance_error) - scalar training error statistics
    """
    # steps, trials, _ = u_hat.shape

    # # # Split into features: [..., features, (cos, sin)]
    # # u_hat_reshaped = u_hat.reshape(steps, trials, -1)  # [steps, trials, 2, 2]
    # # u_0_reshaped = u_0.reshape(trials, -1)              # [trials, 2, 2]

    u_hat_norm = F.normalize(u_hat, dim=-1)     
    # u_0_norm = F.normalize(u_0, dim=-1)         

    u_hat_norm_mean = u_hat_norm.mean(dim=0)          

    # Masked L2 error per trial (only the reported feature contributes)
    # error_per_trial = torch.sqrt(
    #     (((u_0 - u_hat_norm_mean) ** 2)).sum(dim=(-2, -1))
    # ) 
    error_per_trial = torch.linalg.norm(u_0 - u_hat_norm_mean, dim=-1)                                                     # [trials]

    return error_per_trial.mean(), error_per_trial.var()


_ERROR_FN = {
    "sqrtl2":   _train_error_sqrtl2,
    "l2":       _train_error_l2,
    "norml2":   _train_error_norml2,
    "exp":      _train_error_exp,
    "rad":      _train_error_rad,
}

def error_calc(model, target_train, r_stack, target_thetas, mask_coord, mask_color, mask_orient, train_err=True):
    """
    Calculates training error, evaluation error, and activation penalty.

    Args:
        F (torch.Tensor): Decoding matrix of shape (neurons, output_dim).
        r_stack (torch.Tensor): Neural activity tensor of shape (steps, trials, neurons).
        target_thetas (torch.Tensor): Ground truth angles of shape (trials, max_items).
        presence (torch.Tensor): Binary mask of shape (trials, max_items) indicating item presence.
        train_err (bool, optional): If True, compute training error. Defaults to True.

    Returns:
        dict: Dictionary containing:
            - 'mean_train_error' (torch.Tensor): Mean training error.
            - 'variance_train_error' (torch.Tensor): Variance of training error.
            - 'mean_eval_error' (torch.Tensor): Mean evaluation error.
            - 'variance_eval_error' (torch.Tensor): Variance of evaluation error.
            - 'activation_penalty' (torch.Tensor): Activation penalty term.
    """
    # slice r_stack and reshape for decoding and recover its original shape
    step_threshold = int((T_init + T_stimi + T_delay) / dt)
    stim_threshold = int((T_init + T_stimi)/dt)

    step_init = int(T_init/dt)

    r_delay = r_stack[stim_threshold:step_threshold, :, :]
    r_init = r_stack[:step_init, :, :]
    r_stim = r_stack[step_init:stim_threshold, :, :]
    r_decode = r_stack[step_threshold:, :, :]

    num_steps, num_trials, num_neurons = r_decode.shape
    u_hat = model.readout(r_decode.reshape(-1, num_neurons)).reshape(num_steps, num_trials, -1) # (steps, trial, max_items*2)
    

    if train_err:
        try:
            calc_train_error = _ERROR_FN[error_def.lower()]
        except KeyError:
            raise ValueError(
                f"Unknown error_def '{error_def}'. "
                f"Valid options: {list(_ERROR_FN.keys())}"
            )
        mean_train_error, var_train_error = calc_train_error(u_hat, target_train)
    else:
        mean_train_error, var_train_error = torch.nan, torch.nan

    # Calculate evaluation error (angular)
    decoded_thetas = model.decode(u_hat.mean(dim = 0)) # -> (trial, max_items)
    error_color, var_color, error_orient, var_orient = calc_eval_error(decoded_thetas, target_thetas, mask_color, mask_orient)

    # Calculate activation penalty (using all time steps)
    activ_penalty = r_stack.abs().mean()
    activ_penalty_probe = r_decode.abs().mean()
    activ_penalty_delay = r_delay.abs().mean()

    activ_pen_probe_ts = r_decode.abs().mean(dim=(1, 2))
    activ_pen_stim_ts  = r_stim.abs().mean(dim=(1, 2))
    activ_pen_init_ts  = r_init.abs().mean(dim=(1, 2))
    activ_pen_delay_ts = r_delay.abs().mean(dim=(1, 2))



    # return mean_train_error, var_train_error, mean_eval_error, var_eval_error, activ_penalty
    return mean_train_error, var_train_error, error_color, var_color, error_orient, var_orient, activ_penalty, activ_penalty_probe, activ_penalty_delay, activ_pen_probe_ts, activ_pen_init_ts, activ_pen_stim_ts, activ_pen_delay_ts

def _avg(buf):
        return sum(buf) / len(buf) if len(buf) > 0 else float('nan')


def train(model, model_dir, history=None, rank=0, world_size=1):
    # import torch.distributed as dist
    # distributed = (world_size > 1)
    best_model = None
    # real_model = model.module if hasattr(model, 'module') else model

    # Multi-stage training setup: stage switching is triggered by early stopping
    num_stages = len(multi_stage_training_noise_levels)

    # If no history is provided, initialize empty history
    if history is None:
        history = {
            "overall_errors_color": [],
            "overall_errors_orient": [],
            "overall_std_color": [],
            "overall_std_orient": [],
            "overall_activ": [],
            "overall_activ_probe": [], 
            "overall_activ_delay": [], 
            "group_errors_color": [[] for _ in item_num],
            "group_errors_orient": [[] for _ in item_num],
            "group_std_color": [[] for _ in item_num],
            "group_std_orient": [[] for _ in item_num],
            "group_activ": [[] for _ in item_num],
            "iterations": [],
            "lr": [],
            "stage_switch_iters": [],
            "stage_noise_levels": multi_stage_training_noise_levels.copy(),
            "current_stage": 0,
            "early_stopping_state": None,
            "best_model_iter": None,
            "best_model_loss": None,
            "training_completed": False,
        }
        start_iteration = 0
        start_lr = eta
    else:
        # If history exists, restore training iteration number
        start_iteration = history['iterations'][-1]
        start_lr = history["lr"][-1]
        if "stage_switch_iters" not in history:
            history["stage_switch_iters"] = []
        if "stage_noise_levels" not in history:
            history["stage_noise_levels"] = multi_stage_training_noise_levels.copy()
        if "current_stage" not in history:
            history["current_stage"] = 0
        if "early_stopping_state" not in history:
            history["early_stopping_state"] = None
        if "best_model_iter" not in history:
            history["best_model_iter"] = None
        if "best_model_loss" not in history:
            history["best_model_loss"] = None
        if "training_completed" not in history:
            history["training_completed"] = False

    # if history["best_model_loss"] is not None and best_model is None:
    #     best_model = copy.deepcopy(model)

    device = model.device
    optimizer = optim.Adam(model.parameters(), lr=start_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,patience=adaptive_lr_patience)
    early_stopping = EarlyStopping(patience=early_stop_patience, verbose=False)
    # Restore early stopping state
    if history.get("early_stopping_state") is not None:
        early_stopping.set_state(history["early_stopping_state"])

    # Initialize buffers to store recent history
    error_color_buffer, error_orient_buffer = [], []
    std_color_buffer, std_orient_buffer = [], []
    activation_buffer = []
    activation_probe = []
    activation_delay = []
    group_error_color_buffers = [[] for _ in item_num]  # Buffers for each group
    group_error_orient_buffers = [[] for _ in item_num]  # Buffers for each group
    group_std_orient_buffers = [[] for _ in item_num]
    group_std_color_buffers = [[] for _ in item_num]
    group_activ_buffers = [[] for _ in item_num]

    group_activ_init = []
    group_activ_stim = []
    group_activ_delay = []
    group_activ_probe = []


    # Split num_trials into len(num_item) groups
    trial_counts = [int(num_trials * tr_ratio) for tr_ratio in trial_ratios]

    # trials_per_group = num_trials // len(item_num)  # Ensure equal split
    # remaining_trials = num_trials % len(item_num)  # Handle leftover trials
    # Adjust trials count for each group (distribute leftovers)
    # trial_counts = [trials_per_group + (1 if i < remaining_trials else 0) for i in range(len(item_num))]

    # Only display progress bar in the main process (rank 0).
    pbar = tqdm(total=num_iterations, initial=start_iteration, desc="Training:", unit="iter", smoothing=0.0, dynamic_ncols=True) if rank == 0 else None 

    # Stage switching logic: switch when early stopping is triggered
    stage = history["current_stage"]
    for iteration in range(start_iteration, num_iterations):
        noise_level = history["stage_noise_levels"][stage]
        # Set the spike noise for the current stage
        model.spike_noise_factor = noise_level

        # Generate presence for each group
        input_presence = torch.zeros(num_trials, max_item_num, device=device, requires_grad=True)
        start_index = 0
        for i, count in enumerate(trial_counts):
            end_index = start_index + count 
            one_hot_indices = torch.stack([
                torch.randperm(max_item_num, device=device)[:item_num[i]] for _ in range(count)
            ])
            input_presence_temp = input_presence.clone()
            input_presence_temp[start_index:end_index] = input_presence_temp[start_index:end_index].scatter(1, one_hot_indices, 1)
            input_presence = input_presence_temp
            start_index = end_index


        # Update input_thetas every grad step
        input_thetas_color  = (torch.rand(num_trials, max_item_num, device=device) * 2 * torch.pi - torch.pi) # [-π, π)
        input_thetas_orient = (torch.rand(num_trials, max_item_num, device=device) * 2*torch.pi - torch.pi)        

        # Generate input tensor for all trials and time steps. (num_trials, steps, 2 * max_item_num)
        u_t = generate_input(
            presence=input_presence,
            theta_colour=input_thetas_color,
            theta_orient = input_thetas_orient,
            noise_level_color=ILC_noise,
            noise_level_orient = ILC_noise, 
            T_init=T_init,
            T_stimi=T_stimi,
            T_delay=T_delay, 
            T_decode=T_decode,
            dt=dt,
        )

        # print(u_t[0][220, -50, :])

        #mask for sine and cosine coordinates 
        color_theta = u_t[0]; ori_theta = u_t[1]; p =u_t[2]; mask_over_trials_for_num_item = u_t[4]; phase_matrix = u_t[3]
        cue_type = u_t[-1]; target_train = u_t[5]; target_eval = u_t[-2]
        # mask for color trials
        mask_color  = cue_type
        mask_orient = ~mask_color 

        r_output, _ = model(color_theta, ori_theta, p, mask_over_trials_for_num_item, phase_matrix, r0=None) # (trial, steps, neuron)
        r_output_T = r_output.transpose(0, 1)  # (steps, trial, neuron)


        #     # Calculate total loss
        mean_train_error, variance_train_error, mean_error_col, var_error_col, mean_error_orient, var_error_orient, activ_penalty, activ_penalty_probe, activ_penalty_delay, _, _, _, _ = error_calc(model, target_train, r_output_T, target_eval, None , mask_color, mask_orient, train_err = True)
        total_loss = lambda_err * mean_train_error + lambda_reg * activ_penalty
        
        # print(f'col:{mean_error_col}, var_col:{var_error_col}, orient:{mean_error_orient}, var_orient:{var_error_orient}')

        # print('this is total_loss: ', total_loss.item())
        
        optimizer.zero_grad()
        total_loss.backward()
        # for n, p in model.named_parameters():
        #     print(n, p.grad.norm().item())

        optimizer.step()
        scheduler.step(total_loss)
        earlystop_counter = early_stopping(total_loss.detach().cpu(), model)
        # If best loss is updated, record best model info and save a full model copy in memory
        if (history["best_model_loss"] is None) or (early_stopping.best_val_loss < history["best_model_loss"]):
            history["best_model_loss"] = float(early_stopping.best_val_loss)
            history["best_model_iter"] = iteration
            history['best_model_spike_noise_factor'] = noise_level
            history['best_model_num_rec_neurons'] = num_neurons
            history['sensory_neurons'] = num_sensory_neurons
            # Save a full copy of the best model in memory
            best_model = copy.deepcopy(model)
            path_best_model = f'{model_dir}/models'
            os.makedirs(path_best_model, exist_ok=True)
            torch.save(best_model.state_dict(), f'{path_best_model}/model_best_sofar.pth')

        model.sensory_model.clamp_kappa()
        if model.positive_input:
            model.B.data = F.relu(model.B.data)  # Ensure B is non-negative
        if model.dales_law:
            model.W.data = F.relu(model.W.data)  # Ensure raw W is non-negative if dales law is applied.



    #     # Append errors and activations to the history buffers
        error_color_buffer.append(mean_error_col.item())
        error_orient_buffer.append(mean_error_orient.item())
        std_color_buffer.append(var_error_col.sqrt().item())
        std_orient_buffer.append(var_error_orient.sqrt().item())
        activation_buffer.append(activ_penalty.item())
        activation_probe.append(activ_penalty_probe.item())
        activation_delay.append(activ_penalty_delay.item())


        start_index = 0
        for i, count in enumerate(trial_counts):
            end_index = start_index + count
            _, _,  gp_mean_error_col, gp_var_error_col, gp_mean_error_orient, gp_var_error_orient, gp_activ_penalty, _, _, gp_r_probe, gp_r_init, gp_r_stim, gp_r_delay = error_calc(model, 
                                target_train[start_index:end_index], 
                                r_output_T[:, start_index:end_index], 
                                target_eval[start_index:end_index], 
                                None, 
                                mask_color[start_index:end_index], 
                                mask_orient[start_index:end_index],
                                train_err=False)

            # print(f'grp_col:{gp_mean_error_col}, grp_var_col:{gp_var_error_col}, grp_mean_orient:{gp_mean_error_orient}, grp_var_orient:{gp_var_error_orient}')
            group_error_color_buffers[i].append(gp_mean_error_col.item())
            group_std_color_buffers[i].append(gp_var_error_col.sqrt().item())

            group_error_orient_buffers[i].append(gp_mean_error_orient.item())
            group_std_orient_buffers[i].append(gp_var_error_orient.sqrt().item())

            group_activ_buffers[i].append(gp_activ_penalty.item())
            start_index = end_index


        if iteration % logging_period == 0:
                    history["overall_errors_color"].append(_avg(error_color_buffer))
                    history["overall_errors_orient"].append(_avg(error_orient_buffer))
                    history["overall_std_color"].append(_avg(std_color_buffer))
                    history["overall_std_orient"].append(_avg(std_orient_buffer))
                    history["overall_activ"].append(_avg(activation_buffer))
                    history["overall_activ_probe"].append(_avg(activation_probe))
                    history["overall_activ_delay"].append(_avg(activation_delay))
                    history["iterations"].append(iteration)
                    history["lr"].append(optimizer.param_groups[0]['lr'])
                    history["current_stage"] = stage
                    history["early_stopping_state"] = early_stopping.get_state()            
                    
                    for i in range(len(item_num)):
                        history["group_errors_color"][i].append(_avg(group_error_color_buffers[i]))
                        history["group_errors_orient"][i].append(_avg(group_error_orient_buffers[i]))
                        history["group_std_color"][i].append(_avg(group_std_color_buffers[i]))
                        history["group_std_orient"][i].append(_avg(group_std_orient_buffers[i]))
                        history["group_activ"][i].append(_avg(group_activ_buffers[i])) 
                    
                    for buf in (error_color_buffer, error_orient_buffer, std_color_buffer,
                                std_orient_buffer, activation_buffer):
                        buf.clear()
                    
                    for bufs in (group_error_color_buffers, group_error_orient_buffers,
                                group_std_color_buffers, group_std_orient_buffers, group_activ_buffers):
                        for b in bufs:
                            b.clear()
        
                    pbar.set_postfix({
                        "Stage": f"{stage+1}/{num_stages}",
                        "Noise": f"{history['stage_noise_levels'][stage]:.3g}",
                        "ErrCol": f"{history['overall_errors_color'][-1]:.3g}rad",
                        "ErrOri": f"{history['overall_errors_orient'][-1]:.3g}rad",
                        "Activ": f"{history['overall_activ'][-1]:.2g}Hz",
                        "Activ Probe": f"{history['overall_activ_probe'][-1]:.2g}Hz",
                        "Activ Delay": f"{history['overall_activ_delay'][-1]:.2g}Hz",
                        "lr": f"{optimizer.param_groups[0]['lr']:.0e}",
                    })
                    pbar.update(logging_period)

    #         # Save model and history every logging_period iterations
                    if model_dir is not None:
                        os.makedirs(f'{model_dir}/models', exist_ok=True)
                        save_model_and_history(model, history, model_dir,
                                            model_name=f'model_iteration{iteration}')

                         
    #     # Distributed synchronization of early stop flag: only use rank 0's early stop, other ranks synchronize this flag every iteration
        if early_stopping.early_stop:
            if stage + 1 < num_stages:
                # Plateaued at this noise level -> move to the next stage
                print(f"Early stopping at iter {iteration}, stage {stage}")
                stage += 1
                history["current_stage"] = stage
                history["stage_switch_iters"].append(iteration)
                early_stopping = EarlyStopping(patience=early_stop_patience, verbose=False)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = eta
                # Fresh LR scheduler so it does not compare against the previous stage's best loss
                history["early_stopping_state"] = None
            else:
                pbar.close()
                print(f"Early stopping at iter {iteration}, stage {stage}")
                print("Training completed. Saving best model...")
                history["training_completed"] = True
                history["early_stopping_state"] = early_stopping.get_state()
                if model_dir is not None:
                    os.makedirs(f'{model_dir}/models', exist_ok=True)
                    save_model_and_history(best_model, history, model_dir, model_name='model_best')
                return history
 
    pbar.close()
    return history


if __name__ == "__main__":
    num_neurons_list = [512]
    num_sensory_neurons_list = [12]
    kappa_list = [[5, 6, 7],  [7, 8, 9]]
    kappa_comb = [(a,b) for a in kappa_list[0] for b in kappa_list[1]]

    proj_dir = r"C:\Users\65826\Desktop\VWM_RNN_results"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for num_neurons in num_neurons_list:
        for num_sensory_neurons in num_sensory_neurons_list:
            for k1, k2 in kappa_comb:
                print(f'Training model with {num_neurons} neurons, num_sensory_neurons: {num_sensory_neurons}, k1: {k1} and k2: {k2}')
                model_dir = os.path.join(proj_dir, f'{max_item_num}_items', f'{num_neurons}_{num_sensory_neurons}_sens_neurons_squared_kappa_col_{k1}_kappa_ori_{k2}')
                model = RNNMemoryModel(max_item_num, num_neurons, num_sensory_neurons, input_strength, 
                                        dt, tau_min, tau_max, spike_noise_type,
                                        final_spike_noise_factor, saturation_firing_rate, device, 
                                        positive_input, dales_law, kappa_1_init=k1, kappa_2_init=k2)
                
                if os.path.isdir(model_dir) and os.path.isfile(os.path.join(model_dir, 'training_history.yaml')):
                    model, history = load_model_and_history(model, model_dir, device = device)

                else:
                    os.makedirs(model_dir, exist_ok=True)
                    history = None
            
                model = model.to(device)
                history = train(model=model, model_dir=model_dir, history = history)