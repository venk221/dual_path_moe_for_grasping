# File: engine.py
import os
import time
import argparse
import logging
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import optuna
import wandb
import sys
from torch.utils.tensorboard import SummaryWriter
import signal
import random

# Add project root to path for local imports.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
    
# Local imports
from train_main.models.factory import create_model
from train_main.utils.data_handling import get_model_input_details, get_ground_truth_grasps
from train_main.utils.evaluation_helpers import _metric_containers, _update_metric_dict
from train_main.utils.sanity_checks import apply_sanity_check
from train_main.utils.visualization import visualize_all_networks_composite

# Other project-specific utilities
from utils.dataset_processing import evaluation
from utils_giou import calculate_giou
from eval_utils import post_process_output
from Ensembles.feature_ensemble.feature_ensembles_v6 import setup_training_curriculum
from Ensembles.feature_ensemble.feature_ensembles_v2_rgbd import EnsembleTrainingScheduler

logger = logging.getLogger(__name__)


def get_optimizer_params(net, epoch_idx, base_lr, warmup_epochs=3):
    """Set different learning rates for router vs. rest of model during warmup."""
    if epoch_idx < warmup_epochs:
        # Isolate the router parameters, which need a higher learning rate.
        router_params = []
        for name, module in net.named_modules():
            if 'router' in name.lower():
                router_params.extend(list(module.parameters()))
        
        # All other parameters.
        other_params = [
            p for name, p in net.named_parameters()
            if not any('router' in inner_name.lower() for inner_name, _ in net.named_parameters())
        ]

        # Give the router a boost to learn faster initially.
        return [
            {'params': router_params, 'lr': base_lr * 2.0},
            {'params': other_params, 'lr': base_lr}
        ]
    # After warmup, use a single learning rate for all parameters.
    return [{'params': net.parameters(), 'lr': base_lr}]

def train_epoch(
        epoch_idx: int,
        total_epochs: int,
        net: nn.Module,
        train_loader,
        optimizer,
        scheduler,
        adapted_experts: dict,
        all_loaded_experts: dict,
        device,
        scaler: torch.cuda.amp.GradScaler, 
        use_amp: bool,
        args: argparse.Namespace,
        hyperparams_for_pass: dict, 
        batches_per_epoch=None,
        metric_freq: int = None
    ):
    """
    Training epoch for OptimizedFrozenExpertsEnsemble.
    Experts stay frozen, only ensemble components are trained.
    """
    net.train()
    model_instance = net.module if isinstance(net, nn.DataParallel) else net
    expert_order = model_instance.expert_order

    for name, expert in adapted_experts.items():
        expert.eval()
        for p in expert.parameters(): 
            p.requires_grad = False
    logger.info(f"✅ Epoch {epoch_idx+1}: All experts confirmed frozen and in eval mode")

    metrics = _metric_containers()
    total_samples = 0
    max_batches = batches_per_epoch if batches_per_epoch else len(train_loader)
    start_step = epoch_idx * len(train_loader)
    if metric_freq is None or metric_freq <= 0:
        metric_freq = max(1, max_batches // 10)
    
    pbar = tqdm(enumerate(train_loader), total=max_batches,
                desc=f"Epoch {epoch_idx+1} ‖ train", leave=False)

    for batch_id, batch_data in pbar:
        try:
            x, y, didx, *_ = batch_data
        except ValueError:
            continue

        x = x.to(device, non_blocking=True)
        y = [t.to(device, non_blocking=True) for t in y]
        optimizer.zero_grad(set_to_none=True)
        batch_size = x.size(0)

        expert_outputs = {}
        with torch.no_grad():
            for name in expert_order:
                model = all_loaded_experts.get(name)
                if model is None: continue
                try:
                    expert_loss = model.compute_loss(x, y)
                    q_out_e, ang_out_e, w_out_e = post_process_output(
                        expert_loss['pred']['pos'].detach(), expert_loss['pred']['cos'].detach(),
                        expert_loss['pred']['sin'].detach(), expert_loss['pred']['width'].detach()
                    )
                    expert_outputs[name] = {'q': q_out_e, 'ang': ang_out_e, 'width': w_out_e}
                except Exception as e:
                    logger.error(f"E{epoch_idx+1} B{batch_id}: Error in '{name}' expert forward pass: {e}")
                    continue

        with torch.amp.autocast(device_type='cuda', enabled=use_amp):
            current_step = start_step + batch_id
            model_instance.set_training_step(current_step) 
            expert_features_dict = {name: expert.get_features(x) for name, expert in adapted_experts.items()}
            
            # logger.info("expert_features_dict keys: " + str(list(expert_features_dict.keys())))
            loss_dict = model_instance.compute_loss(
                x_rgbd=x, y_true=y, adapted_experts=adapted_experts,
                expert_features_dict=expert_features_dict, epoch=epoch_idx, 
                total_epochs=total_epochs, **hyperparams_for_pass
            )
            loss = loss_dict['loss']

        if not torch.isfinite(loss): continue

        if use_amp:
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        else:
            loss.backward(); optimizer.step()
        scheduler.step()

        metrics['loss'] += loss.item() * batch_size
        total_samples += batch_size

        if batch_id % metric_freq == 0:
            with torch.no_grad():
                q_out, ang_out, w_out = post_process_output(
                    loss_dict['pred']['pos'].detach(), loss_dict['pred']['cos'].detach(),
                    loss_dict['pred']['sin'].detach(), loss_dict['pred']['width'].detach()
                )
                
                for i in range(batch_size):
                    img_id = didx[i].item()
                    grasps = get_ground_truth_grasps(train_loader.dataset, img_id)
                    
                    # Experts Outputs 
                    for expert_name in expert_order:
                        if expert_name not in expert_outputs: continue
                        q_e = expert_outputs[expert_name]['q'][i]
                        ang_e = expert_outputs[expert_name]['ang'][i]
                        width_e = expert_outputs[expert_name]['width'][i]

                        iou_expert_025 = evaluation.calculate_iou_match(q_e, ang_e, grasps, no_grasps=2, grasp_width=width_e, iou=0.25)
                        iou_expert_050 = evaluation.calculate_iou_match(q_e, ang_e, grasps, no_grasps=2, grasp_width=width_e, iou=0.50)
                        
                        # Use memory-efficient batch creation for GIOU helper
                        ang_batch = np.expand_dims(ang_e, 0)
                        q_batch = np.expand_dims(q_e, 0)
                        w_batch = np.expand_dims(width_e, 0)
                        
                        giou_dict_expert = calculate_giou(
                            img_id, 0, ang_batch, q_batch, w_batch, grasps, device, giou_thresholds=[0.25, 0.50]
                        )
                        giou_expert_025 = giou_dict_expert.get(0.25, False)
                        giou_expert_050 = giou_dict_expert.get(0.50, False)
                        
                        # THE FIX IS HERE: The two lines that caused the NameError are removed.
                        logger.info(f"[Expert {expert_name} for image {img_id}] IOU@0.25: {iou_expert_025}, IOU@0.50: {iou_expert_050}")
                        logger.info(f"[Expert {expert_name} for image {img_id}] GIOU@0.25: {giou_expert_025}, GIOU@0.50: {giou_expert_050}")
                    
                    # IOU calculations for Ensemble
                    iou025 = evaluation.calculate_iou_match(q_out[i], ang_out[i], grasps, no_grasps=2, grasp_width=w_out[i], iou=0.25)
                    iou050 = evaluation.calculate_iou_match(q_out[i], ang_out[i], grasps, no_grasps=2, grasp_width=w_out[i], iou=0.50)
                    giou_dict = calculate_giou(img_id, i, ang_out, q_out, w_out, grasps, device, giou_thresholds=[0.25, 0.50])
                    _update_metric_dict(metrics, 'iou_025_correct' if iou025 else 'iou_025_failed')
                    _update_metric_dict(metrics, 'iou_050_correct' if iou050 else 'iou_050_failed')
                    _update_metric_dict(metrics, 'giou_025_correct' if giou_dict.get(0.25, False) else 'giou_025_failed')
                    _update_metric_dict(metrics, 'giou_050_correct' if giou_dict.get(0.50, False) else 'giou_050_failed')
                    logger.info(f"[Ensemble for image {img_id}] IOU@0.25: {iou025}, IOU@0.50: {iou050}")
                    logger.info(f"[Ensemble for image {img_id}] GIOU@0.25: {giou_dict.get(0.25, False)}, GIOU@0.50: {giou_dict.get(0.50, False)}")

                    # Visualization
                    save_dir_ = os.path.join(args.out_dir, "saved_images") if hasattr(args, 'out_dir') else "./composite_visualizations"
                    os.makedirs(save_dir_, exist_ok=True)
                    pred_maps_for_viz = {}
                    for name, outputs in expert_outputs.items():
                        pred_maps_for_viz[name] = {'q': outputs['q'][i], 'ang': outputs['ang'][i], 'width': outputs['width'][i]}
                    pred_maps_for_viz['ensemble'] = {'q': q_out[i], 'ang': ang_out[i], 'width': w_out[i]}
                    visualize_all_networks_composite(
                        image_tensor=x[i], pred_maps_dict=pred_maps_for_viz, gt_grasps=grasps, 
                        img_id=didx[i].item(), epoch=epoch_idx + 1, batch_id=batch_id, 
                        device=device, save_dir=save_dir_
                    )

        avg_loss = metrics['loss'] / total_samples if total_samples else 0.
        pbar.set_postfix(loss=f"{avg_loss:.4f}")

        if wandb.run and batch_id % 50 == 0:
            # Get the raw metrics and losses dictionaries from the model's output
            batch_metrics = loss_dict.get('metrics', {})
            batch_losses = loss_dict.get('losses', {})

            # --- 1. Log All Loss Components to WandB ---
            # This gives a complete picture of the training dynamics.
            wandb.log({
                "loss_components/main": batch_losses.get('main', -1.0),
                "loss_components/router": batch_losses.get('router', -1.0),
                "loss_components/balance": batch_losses.get('balance', -1.0),
                "loss_components/entropy": batch_losses.get('entropy', -1.0),
                "loss_components/consistency": batch_losses.get('consistency', -1.0), # New SOTA loss
            })

            # --- 2. Log Router Health & Behavior to WandB ---
            usage_tensor = batch_metrics.get('expert_usage', torch.tensor([-1.0] * 3))
            usage_list = usage_tensor.cpu().tolist() # Ensure it's on CPU
            
            # Get the learnable global/local routing weights
            routing_weights = F.softmax(model_instance.routing_combination, dim=0).detach().cpu().tolist()

            wandb.log({
                "train_batch/loss": loss.item(),
                "train_batch/avg_loss_epoch": avg_loss,
                "hyper/learning_rate": optimizer.param_groups[0]['lr'],
                "router_health/usage_gr": usage_list[0],
                "router_health/usage_gg": usage_list[1],
                "router_health/usage_gp": usage_list[2],
                "router_health/gate_entropy": batch_losses.get('entropy', -1.0),
                "router_health/global_route_weight": routing_weights[0],
                "router_health/local_route_weight": routing_weights[1],
            })

            # --- 3. Log a Clean, Informative Message to the Console ---
            usage_str = f"[{usage_list[0]:.2f}, {usage_list[1]:.2f}, {usage_list[2]:.2f}]"
            route_weights_str = f"[G:{routing_weights[0]:.2f}, L:{routing_weights[1]:.2f}]"
            
            logger.info(
                f"\n  └── 📈 Health (E{epoch_idx+1} B{batch_id}):\n"
                f"      ├── Losses: Main={batch_losses.get('main', -1):.3f} | Rtr={batch_losses.get('router', -1):.3f} | Bal={batch_losses.get('balance', -1):.3f} | Cons={batch_losses.get('consistency', -1):.4f}\n"
                f"      └── Router: Usage={usage_str} | Weights(G/L)={route_weights_str} | Entropy={batch_losses.get('entropy', -1):.3f}"
            )


        if batches_per_epoch and batch_id >= batches_per_epoch:
            break

    # Calculate final epoch metrics
    avg_loss_epoch = metrics['loss'] / total_samples if total_samples else float('inf')
    
    def _ratio(correct, failed): 
        return correct / (correct + failed) if (correct + failed) else 0.
    
    iou_025 = _ratio(metrics['iou_025_correct'], metrics['iou_025_failed'])
    iou_050 = _ratio(metrics['iou_050_correct'], metrics['iou_050_failed'])
    giou_025 = _ratio(metrics['giou_025_correct'], metrics['giou_025_failed'])
    giou_050 = _ratio(metrics['giou_050_correct'], metrics['giou_050_failed'])

    logger.info(f"E{epoch_idx+1} Train Summary: Loss={avg_loss_epoch:.4f}")
    logger.info(f"  IOU@0.25: {iou_025:.4f}, IOU@0.50: {iou_050:.4f}")
    logger.info(f"  GIOU@0.25: {giou_025:.4f}, GIOU@0.50: {giou_050:.4f}")

    return {
        'loss': avg_loss_epoch,
        'iou_025': iou_025,
        'iou_050': iou_050,
        'giou_025': giou_025,
        'giou_050': giou_050,
        'iou': iou_025,  # For compatibility
        'giou': giou_025  # For compatibility
    }


@torch.no_grad()
def evaluate(
        net: nn.Module,
        epoch_idx: int,
        total_epochs: int,
        data_loader,
        adapted_experts: dict,
        all_loaded_experts: dict,
        device,
        split_name: str = "validation",
        use_amp: bool = False,
        args: argparse.Namespace = None 
    ):
    """Runs evaluation on a dataset split (e.g., validation or test)."""
    net.eval()
    for expert in adapted_experts.values(): expert.eval()
    
    model_instance = net.module if isinstance(net, nn.DataParallel) else net
    expert_order = model_instance.expert_order

    metrics = _metric_containers()
    total_samples = 0
    per_image_eval_data = []

    logger.info(f"Starting evaluation on {split_name} set")
    pbar = tqdm(enumerate(data_loader), total=len(data_loader), desc=f"Eval {split_name}", leave=False)

    for batch_id, batch_data in pbar:
        try:
            x, y, didx, *_ = batch_data
        except ValueError:
            continue

        x = x.to(device, non_blocking=True)
        y = [t.to(device, non_blocking=True) for t in y]
        batch_size = x.size(0)
        
        expert_outputs = {}
        for name in expert_order:
            model = all_loaded_experts.get(name)
            if model is None: continue
            try:
                expert_loss = model.compute_loss(x, y)
                q_e, ang_e, w_e = post_process_output(
                    expert_loss['pred']['pos'].detach(), expert_loss['pred']['cos'].detach(),
                    expert_loss['pred']['sin'].detach(), expert_loss['pred']['width'].detach()
                )
                expert_outputs[name] = {'q': q_e, 'ang': ang_e, 'width': w_e}
            except Exception as e:
                logger.error(f"EVAL B{batch_id}: Error in '{name}' expert forward pass: {e}")

        with torch.amp.autocast(device_type='cuda', enabled=use_amp):
            expert_features_dict = {name: expert.get_features(x) for name, expert in adapted_experts.items()}
            loss_dict = model_instance.compute_loss(
                x_rgbd=x, y_true=y, adapted_experts=adapted_experts, 
                expert_features_dict=expert_features_dict,
                epoch=epoch_idx, total_epochs=total_epochs,
            )
        
        if 'loss' not in loss_dict or not torch.isfinite(loss_dict['loss']): continue
        metrics['loss'] += loss_dict['loss'].item() * batch_size
        total_samples += batch_size

        q_out, ang_out, w_out = post_process_output(
            loss_dict['pred']['pos'], loss_dict['pred']['cos'],
            loss_dict['pred']['sin'], loss_dict['pred']['width']
        )

        for i in range(batch_size):
            img_id = didx[i].item()
            # THE FIX IS HERE: Initialize metrics to prevent UnboundLocalError
            iou_success_025, iou_success_050, giou_success_025, giou_success_050 = False, False, False, False
            try:
                grasps = get_ground_truth_grasps(data_loader.dataset, img_id)
                
                # Log individual expert performance dynamically.
                for expert_name in expert_order:
                    if expert_name not in expert_outputs: continue
                    iou_e_025 = evaluation.calculate_iou_match(
                        expert_outputs[expert_name]['q'][i], expert_outputs[expert_name]['ang'][i], grasps, 
                        no_grasps=2, grasp_width=expert_outputs[expert_name]['width'][i], iou=0.25
                    )
                    logger.info(f"[Expert {expert_name} for image {img_id}] IOU@0.25: {iou_e_025}")
                
                # Calculate metrics for the ensemble.
                iou_success_025 = evaluation.calculate_iou_match(q_out[i], ang_out[i], grasps, no_grasps=2, grasp_width=w_out[i], iou=0.25)
                iou_success_050 = evaluation.calculate_iou_match(q_out[i], ang_out[i], grasps, no_grasps=2, grasp_width=w_out[i], iou=0.50)
                giou_dict = calculate_giou(img_id, i, ang_out, q_out, w_out, grasps, device, giou_thresholds=[0.25, 0.50])
                giou_success_025 = giou_dict.get(0.25, False)
                giou_success_050 = giou_dict.get(0.50, False)
                logger.info(f"[Ensemble for image {img_id}] IOU@0.25: {iou_success_025}, GIOU@0.25: {giou_success_025}")
            except Exception as e:
                logger.info(f"[EVAL METRIC ERROR] img_id {img_id}: {e}")

            # Update running totals.
            _update_metric_dict(metrics, 'iou_025_correct' if iou_success_025 else 'iou_025_failed')
            _update_metric_dict(metrics, 'iou_050_correct' if iou_success_050 else 'iou_050_failed')
            _update_metric_dict(metrics, 'giou_025_correct' if giou_success_025 else 'giou_025_failed')
            _update_metric_dict(metrics, 'giou_050_correct' if giou_success_050 else 'giou_050_failed')

            # Store per-image results for detailed analysis later.
            per_image_eval_data.append({
                'img_id': img_id,
                'iou_025_success': iou_success_025, 'iou_050_success': iou_success_050,
                'giou_025_success': giou_success_025, 'giou_050_success': giou_success_050
            })

    # Finalize and log results for the entire split.
    avg_loss = metrics['loss'] / total_samples if total_samples else float('inf')
    _ratio = lambda correct, failed: correct / (correct + failed) if (correct + failed) else 0.
    iou_025 = _ratio(metrics['iou_025_correct'], metrics['iou_025_failed'])
    iou_050 = _ratio(metrics['iou_050_correct'], metrics['iou_050_failed'])
    giou_025 = _ratio(metrics['giou_025_correct'], metrics['giou_025_failed'])
    giou_050 = _ratio(metrics['giou_050_correct'], metrics['giou_050_failed'])

    logger.info(
        f"{split_name} Results: Loss={avg_loss:.4f}, "
        f"IOU@0.25: {iou_025:.4f}, IOU@0.50: {iou_050:.4f}, "
        f"GIoU@0.25: {giou_025:.4f}, GIoU@0.50: {giou_050:.4f}"
    )
    return {
        'loss': avg_loss, 'iou_025': iou_025, 'iou_050': iou_050, 'giou_025': giou_025, 'giou_050': giou_050,
        'detailed_results_df': pd.DataFrame(per_image_eval_data)
    }


def objective(trial, train_dataset, val_dataset, args, study_name_prefix, device, fold_id, all_loaded_experts, adapted_experts):
    """
    One Optuna trial with resume-safety:
      - if resuming, read checkpoint 'trial_params' first and force-override the architecture & key training params
      - build model with exactly-matching shapes
      - load full optimizer/scheduler/scaler/RNG state
      - continue training and keep saving rolling 'latest' and 'best' checkpoints
    """
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
    logger.info(f"--- Starting Trial {trial.number} (Fold {fold_id}) ---")

    # ---------- Logging (W&B, TensorBoard) ----------
    run_name = f"trial_{trial.number}_fold_{fold_id}_{args.model}"
    wandb_run_id = f"{study_name_prefix}_T{trial.number}_F{fold_id}"
    tb_log_dir = os.path.join(args.log_base_dir, "tensorboard", study_name_prefix, run_name)
    writer = SummaryWriter(log_dir=tb_log_dir)
    wandb.init(
        project=args.wandb_project, entity=args.wandb_entity,
        group=study_name_prefix, name=run_name, config=trial.params,
        tags=[args.model, args.net_type, f"fold_{fold_id}"], reinit=True, job_type="train",
        id=wandb_run_id, resume="allow"
    )

    # ---------- Book-keeping ----------
    best_val_giou_for_trial = -1.0
    best_model_path_for_trial = None
    best_counter = 0

    trial_model_out_dir = os.path.join(args.out_dir, study_name_prefix, f"trial_{trial.number}_fold_{fold_id}")
    os.makedirs(trial_model_out_dir, exist_ok=True)
    ckpt_latest = os.path.join(trial_model_out_dir, "checkpoint_latest.pth")
    ckpt_best   = os.path.join(trial_model_out_dir, "checkpoint_best.pth")

    # ---------- Detect resume file EARLY and read checkpoint params ----------
    resume_file = None
    if args.resume_path:
        resume_file = args.resume_path
    elif args.auto_resume and os.path.exists(ckpt_latest):
        resume_file = ckpt_latest

    ckpt_trial_params = {}
    if resume_file and os.path.exists(resume_file):
        try:
            meta = torch.load(resume_file, map_location="cpu")
            ckpt_trial_params = dict(meta.get("trial_params", {}))
            logger.info(f"[RESUME] Will resume from {resume_file} with checkpoint trial_params: {ckpt_trial_params}")
        except Exception as e:
            logger.warning(f"[RESUME] Could not read trial_params from {resume_file}: {e}")

    # ---------- Helper: pick a param with priority: checkpoint → CLI override → Optuna suggestion ----------
    def pick_param(name, suggest_fn, cli_value=None):
        if name in ckpt_trial_params:
            val = ckpt_trial_params[name]
            logger.info(f"[PARAM] Using checkpoint value for '{name}': {val}")
            return val
        if cli_value is not None:
            logger.info(f"[PARAM] Using CLI override for '{name}': {cli_value}")
            return cli_value
        val = suggest_fn()
        logger.info(f"[PARAM] Using suggested value for '{name}': {val}")
        return val

    try:
        # ---------- Hyperparameters (resume-safe) ----------
        base_lr = pick_param(
            "base_lr",
            lambda: trial.suggest_float("base_lr", 1e-5, 5e-4, log=True),
            args.fixed_lr
        )
        batch_size = pick_param(
            "batch_size",
            lambda: trial.suggest_categorical("batch_size", [8, 16, 32]),
            args.fixed_bs
        )
        epochs = pick_param(
            "epochs",
            lambda: trial.suggest_int("epochs", args.min_epochs_trial, args.max_epochs_trial),
            args.fixed_epochs
        )

        lambda_router = pick_param(
            "lambda_router",
            lambda: trial.suggest_float("lambda_router", 0.05, 0.2, log=True),
            None
        )
        lambda_consistency = pick_param(
            "lambda_consistency",
            lambda: trial.suggest_float("lambda_consistency", 0.005, 0.02, log=True),
            None
        )
        lambda_balance = pick_param(
            "lambda_balance",
            lambda: trial.suggest_float("lambda_balance", 0.005, 0.02, log=True),
            None
        )
        k_percent_oracle_init = pick_param(
            "k_percent_oracle_init",
            lambda: trial.suggest_float("k_percent_oracle_init", 0.02, 0.1),
            None
        )

        # *** CRITICAL: architecture params must match when resuming ***
        unified_channels = pick_param(
            "unified_channels",
            lambda: trial.suggest_categorical("unified_channels", [48, 64, 96]),
            args.unified_channels
        )
        router_hidden_dim = pick_param(
            "router_hidden_dim",
            lambda: trial.suggest_categorical("router_hidden_dim", [96, 128, 192]),
            args.router_hidden_dim
        )

        hyperparams_for_loss = {
            "lambda_router": lambda_router,
            "lambda_consistency": lambda_consistency,
            "lambda_balance": lambda_balance,
            "k_percent_oracle": k_percent_oracle_init,
        }
        wandb.config.update({
            "base_lr": base_lr, "batch_size": batch_size, "epochs": epochs,
            "unified_channels": unified_channels, "router_hidden_dim": router_hidden_dim,
            **hyperparams_for_loss
        })

        # ---------- Data (use resumed batch_size if present) ----------
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=0, pin_memory=False, drop_last=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=False
        )
        logger.info(f"Trial {trial.number} (F{fold_id}) Params: LR={base_lr:.2e}, BS={batch_size}, Epochs={epochs}")

        # ---------- Model ----------
        model_kwargs_for_creation = {
            'unified_channels': unified_channels,
            'router_hidden_dim': router_hidden_dim,
        }
        input_channels, _, _ = get_model_input_details(train_loader, device)
        network = create_model(
            args.model, input_channels, 300, 300, logger,
            adapted_experts=adapted_experts, model_kwargs=model_kwargs_for_creation
        )

        if torch.cuda.device_count() > 1 and not isinstance(network, nn.DataParallel):
            network = nn.DataParallel(network)
        network = network.to(device)

        if hasattr(network, "set_total_steps"):
            network.set_total_steps(len(train_loader) * epochs)

        # ---------- Optimizer & Scheduler ----------
        optimizer = torch.optim.AdamW(network.parameters(), lr=base_lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=base_lr * 10,
            steps_per_epoch=len(train_loader),
            epochs=epochs,
            pct_start=0.2,
            anneal_strategy='cos'
        )

        # ---------- Resume full training state (AFTER building with matching arch) ----------
        start_epoch = 0
        if resume_file and os.path.exists(resume_file):
            logger.info(f"[RESUME] Loading full state from: {resume_file}")
            ckpt = torch.load(resume_file, map_location=device)
            (network.module if isinstance(network, nn.DataParallel) else network).load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
            if args.use_amp and 'scaler' in ckpt and ckpt['scaler'] is not None:
                scaler.load_state_dict(ckpt['scaler'])
            start_epoch = ckpt.get('epoch', 0) + 1
            best_val_giou_for_trial = ckpt.get('best_val_giou_for_trial', best_val_giou_for_trial)
            best_counter = ckpt.get('best_counter', best_counter)
            best_model_path_for_trial = ckpt.get('best_model_path_for_trial', best_model_path_for_trial)

            # Warnings when metadata doesn't match (safe to continue since we restored state)
            if 'trial_number' in ckpt and ckpt['trial_number'] != trial.number:
                logger.warning(f"[CKPT] Checkpoint was created for trial {ckpt['trial_number']}, current trial is {trial.number}.")
            if 'trial_params' in ckpt and dict(ckpt['trial_params']) != dict(trial.params):
                logger.warning("[CKPT] Optuna trial params differ from checkpoint. Using checkpoint values for critical params.")

            # RNG states for reproducibility
            if 'rng_python' in ckpt: random.setstate(ckpt['rng_python'])
            if 'rng_numpy' in ckpt: np.random.set_state(tuple(ckpt['rng_numpy']))
            if 'rng_torch' in ckpt: torch.set_rng_state(ckpt['rng_torch'])
            if torch.cuda.is_available() and 'rng_torch_cuda' in ckpt and ckpt['rng_torch_cuda'] is not None:
                torch.cuda.set_rng_state_all(ckpt['rng_torch_cuda'])

        # ---------- Signal handling ----------
        shutdown_requested = {'flag': False}
        def _handle_sigterm(signum, frame):
            shutdown_requested['flag'] = True
            logger.warning("[CKPT] SIGTERM received; will save checkpoint at the next safe point and exit.")
        signal.signal(signal.SIGTERM, _handle_sigterm)

        # ---------- Checkpoint helper ----------
        def _save_ckpt(epoch_idx: int, path: str):
            model_instance = network.module if isinstance(network, nn.DataParallel) else network
            payload = {
                'epoch': epoch_idx,
                'model': model_instance.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'scaler': scaler.state_dict() if args.use_amp else None,
                'best_val_giou_for_trial': best_val_giou_for_trial,
                'best_counter': best_counter,
                'best_model_path_for_trial': best_model_path_for_trial,
                'trial_params': {
                    # Persist the exact params we used so future resumes are shape/step-safe
                    "base_lr": base_lr, "batch_size": batch_size, "epochs": epochs,
                    "lambda_router": lambda_router, "lambda_consistency": lambda_consistency,
                    "lambda_balance": lambda_balance, "k_percent_oracle_init": k_percent_oracle_init,
                    "unified_channels": unified_channels, "router_hidden_dim": router_hidden_dim,
                },
                'rng_python': random.getstate(),
                'rng_numpy': np.random.get_state(),
                'rng_torch': torch.get_rng_state(),
                'rng_torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'trial_number': trial.number,
                'fold_id': fold_id,
                'wandb_run_id': wandb_run_id,
            }
            torch.save(payload, path)
            logger.info(f"[CKPT] Saved checkpoint → {path}")

        # ---------- Training loop ----------
        warmup_epochs = 5
        for epoch_idx in range(start_epoch, epochs):
            epoch_start_time = time.perf_counter()
            model_instance = network.module if isinstance(network, nn.DataParallel) else network

            # soft→hard routing
            model_instance.use_hard = (epoch_idx >= warmup_epochs)

            # keep model's internal step in sync
            if hasattr(model_instance, "set_training_step"):
                model_instance.set_training_step(epoch_idx * len(train_loader))

            # Train + Validate
            train_results = train_epoch(
                epoch_idx, epochs, network, train_loader, optimizer, scheduler,
                adapted_experts, all_loaded_experts, device, scaler, args.use_amp,
                args=args, hyperparams_for_pass=hyperparams_for_loss
            )

            val_results = evaluate(
                network, epoch_idx, epochs, val_loader,
                adapted_experts, all_loaded_experts, device,
                "validation", args.use_amp, args=args
            )

            epoch_duration = time.perf_counter() - epoch_start_time
            primary_val_metric = val_results['giou_050']  # optimize this

            if (epoch_idx + 1) % 5 == 0:
                logger.info(f"--- Running Drop-One-Expert Ablation for Epoch {epoch_idx + 1} ---")

            logger.info(
                f"T{trial.number} F{fold_id} E{epoch_idx+1}/{epochs} | "
                f"Tr L:{train_results['loss']:.3f}, GIoU:{train_results['giou_050']:.3f} | "
                f"V L:{val_results['loss']:.3f}, GIoU:{val_results['giou_050']:.3f} | "
                f"Time:{epoch_duration:.1f}s"
            )

            # Log to W&B / TB
            wandb.log({
                'Epoch': epoch_idx + 1,
                'Train/Loss_epoch': train_results['loss'],
                'Train/GIOU_050_epoch': train_results['giou_050'],
                'Validation/Loss': val_results['loss'],
                'Validation/GIOU_050': val_results['giou_050'],
                'Epoch Time (s)': epoch_duration,
                'Learning Rate': optimizer.param_groups[0]['lr'],
            })
            writer.add_scalar('Loss/Train_epoch', train_results['loss'], epoch_idx)
            writer.add_scalar('GIOU_050/Validation_epoch', primary_val_metric, epoch_idx)

            # --- New best? Save weights AND a full best checkpoint ---
            if primary_val_metric > best_val_giou_for_trial:
                best_val_giou_for_trial = primary_val_metric
                best_counter += 1

                # weights-only snapshot with sequential naming
                model_filename = (
                    f"{args.model}_T{trial.number}_F{fold_id}_best{best_counter:02d}_g050_{primary_val_metric:.4f}.pth"
                )
                current_model_path = os.path.join(trial_model_out_dir, model_filename)
                torch.save(model_instance.state_dict(), current_model_path)

                # convenience "latest best" weights
                latest_path = os.path.join(
                    trial_model_out_dir, f"{args.model}_T{trial.number}_F{fold_id}_best_latest.pth"
                )
                try:
                    torch.save(model_instance.state_dict(), latest_path)
                except Exception as e:
                    logger.warning(f"Could not update latest best copy: {e}")

                best_model_path_for_trial = current_model_path
                logger.info(
                    f"T{trial.number} E{epoch_idx+1}: New best (#{best_counter}) saved "
                    f"with Val GIoU@0.50: {primary_val_metric:.4f} → {os.path.basename(current_model_path)}"
                )
                trial.set_user_attr("best_model_path_for_trial", best_model_path_for_trial)
                trial.set_user_attr("best_iou_for_trial", best_val_giou_for_trial)

                # full-state BEST checkpoint (for true resume from the best state)
                _save_ckpt(epoch_idx, ckpt_best)

            # Rolling latest checkpoint every epoch
            _save_ckpt(epoch_idx, ckpt_latest)

            # If preemption was requested, save & exit early
            if shutdown_requested['flag']:
                logger.warning(f"[CKPT] Preemption detected after epoch {epoch_idx}; latest checkpoint saved.")
                return best_val_giou_for_trial

            # Report to Optuna and maybe prune
            trial.report(primary_val_metric, epoch_idx)
            if trial.should_prune():
                logger.warning(f"Trial {trial.number} pruned at epoch {epoch_idx+1}")
                raise optuna.exceptions.TrialPruned()

        logger.info(f"Trial {trial.number} finished. Best Val GIoU@0.50: {best_val_giou_for_trial:.4f}")
        return best_val_giou_for_trial

    except optuna.exceptions.TrialPruned:
        wandb.summary['state'] = 'pruned'
        raise
    except Exception as e:
        logger.error(f"Error in trial {trial.number}: {e}", exc_info=True)
        try:
            wandb.summary.update({'state': 'failed', 'error_message': str(e)})
        except Exception:
            pass
        return -1.0
    finally:
        try:
            writer.close()
        except Exception:
            pass
        try:
            if wandb.run:
                wandb.finish(quiet=True)
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
