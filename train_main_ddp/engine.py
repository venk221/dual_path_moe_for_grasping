# File: engine.py
import os
import time
import argparse
import logging
import gc
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import optuna
import wandb
import sys
from torch.utils.tensorboard import SummaryWriter

# Add project root to path for local imports.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
    
# Local imports
from train_main_ddp.models.factory import create_model
from train_main_ddp.utils.data_handling import get_model_input_details, get_ground_truth_grasps
from train_main_ddp.utils.evaluation_helpers import _metric_containers, _update_metric_dict
from train_main_ddp.utils.sanity_checks import apply_sanity_check
from train_main_ddp.utils.visualization import visualize_all_networks_composite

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

def _sync_dict(d, device):
    """
    Sum every value across all ranks; the calling code does the averaging /
    ratio calculation afterwards.  On single-GPU runs it returns the input dict
    untouched.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return d

    t = torch.tensor(list(d.values()), dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)      # ← SUM only, no division
    return {k: v.item() for k, v in zip(d.keys(), t)}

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
    batches_per_epoch: int | None = None,
    metric_freq: int | None = None,
):
    """
    One training epoch for the OptimizedFrozenExpertsEnsemble.
    * Experts stay frozen (eval), only ensemble parameters are updated.
    * Works for single-GPU, nn.DataParallel, and DDP.
    """
    # ───────────────────────────────────────────────────────── 0. SET-UP
    net.train()
    model = net.module if isinstance(net, (nn.DataParallel, DDP)) else net
    expert_order = model.expert_order            # list[str]

    # freeze experts every epoch (defensive)
    for ex in adapted_experts.values():
        ex.eval()
        for p in ex.parameters():
            p.requires_grad = False
    logger.info(f"✅ Epoch {epoch_idx+1}: experts frozen and set to eval")

    # make DistributedSampler shuffle differently each epoch
    if args.distributed and hasattr(train_loader.sampler, "set_epoch"):
        train_loader.sampler.set_epoch(epoch_idx)

    metrics       = _metric_containers()
    total_samples = 0
    max_batches   = batches_per_epoch or len(train_loader)
    metric_freq   = metric_freq or max(1, max_batches // 10)
    start_step    = epoch_idx * len(train_loader)

    pbar = tqdm(
        enumerate(train_loader),
        total=max_batches,
        desc=f"E{epoch_idx+1:03d} ▏train",
        leave=False,
        disable=args.rank != 0,        # progress bar only on rank-0
    )

    # ───────────────────────────────────────────────────────── 1. MAIN LOOP
    for batch_id, batch in pbar:
        try:
            x, y, didx, *_ = batch
        except ValueError:             # dataset returned something unexpected
            continue

        x = x.to(device, non_blocking=True)
        y = [t.to(device, non_blocking=True) for t in y]
        optimizer.zero_grad(set_to_none=True)
        bs = x.size(0)

        # ───── 1-a. experts forward (no grad)
        expert_out = {}
        with torch.no_grad():
            for name in expert_order:
                m = all_loaded_experts.get(name)
                if m is None:
                    continue
                try:
                    l = m.compute_loss(x, y)
                    q, ang, w = post_process_output(
                        l["pred"]["pos"], l["pred"]["cos"], l["pred"]["sin"], l["pred"]["width"]
                    )
                    expert_out[name] = {"q": q, "ang": ang, "width": w}
                except Exception as e:
                    logger.error(f"E{epoch_idx+1} B{batch_id}: expert {name} failed – {e}")

        # ───── 1-b. ensemble forward + loss
        with torch.autocast("cuda", enabled=use_amp):
            model.set_training_step(start_step + batch_id)
            feats = {n: ex.get_features(x) for n, ex in adapted_experts.items()}
            loss_dict = model.compute_loss(
                x_rgbd=x,
                y_true=y,
                adapted_experts=adapted_experts,
                expert_features_dict=feats,
                epoch=epoch_idx,
                total_epochs=total_epochs,
                **hyperparams_for_pass,
            )
            loss = loss_dict["loss"]

        if not torch.isfinite(loss):
            continue  # skip weird batches

        # ───── 1-c. backward / optim
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)                                   # unscale BEFORE clipping
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            optimizer.step()

        scheduler.step()

        # ───── 1-d. metrics bookkeeping
        metrics["loss"] += loss.item() * bs
        total_samples   += bs

        # ----- optional mid-epoch metrics / visualisation ------------------
        if batch_id % metric_freq == 0:
            with torch.no_grad():
                q_out, ang_out, w_out = post_process_output(
                    loss_dict["pred"]["pos"].detach(),
                    loss_dict["pred"]["cos"].detach(),
                    loss_dict["pred"]["sin"].detach(),
                    loss_dict["pred"]["width"].detach(),
                )

                for i in range(bs):
                    img_id = didx[i].item()
                    grasps = get_ground_truth_grasps(train_loader.dataset, img_id)

                    # expert-level IoU / GIoU
                    for en in expert_order:
                        if en not in expert_out:
                            continue
                        iou_e_25 = evaluation.calculate_iou_match(
                            expert_out[en]["q"][i], expert_out[en]["ang"][i],
                            grasps, no_grasps=2, grasp_width=expert_out[en]["width"][i], iou=0.25
                        )
                        iou_e_50 = evaluation.calculate_iou_match(
                            expert_out[en]["q"][i], expert_out[en]["ang"][i],
                            grasps, no_grasps=2, grasp_width=expert_out[en]["width"][i], iou=0.50
                        )
                        ang_b = np.expand_dims(expert_out[en]["ang"][i], 0)
                        q_b   = np.expand_dims(expert_out[en]["q"][i],   0)
                        w_b   = np.expand_dims(expert_out[en]["width"][i], 0)
                        giou_d = calculate_giou(img_id, 0, ang_b, q_b, w_b, grasps, device, [0.25, 0.50])
                        logger.info(f"[{en} img {img_id}] IOU25 {iou_e_25} IOU50 {iou_e_50} "
                                    f"GIOU25 {giou_d.get(0.25)} GIOU50 {giou_d.get(0.50)}")

                    # ensemble metrics
                    iou25 = evaluation.calculate_iou_match(
                        q_out[i], ang_out[i], grasps, no_grasps=2, grasp_width=w_out[i], iou=0.25
                    )
                    iou50 = evaluation.calculate_iou_match(
                        q_out[i], ang_out[i], grasps, no_grasps=2, grasp_width=w_out[i], iou=0.50
                    )
                    giou_d = calculate_giou(img_id, i, ang_out, q_out, w_out, grasps, device, [0.25, 0.50])

                    _update_metric_dict(metrics, "iou_025_correct" if iou25 else "iou_025_failed")
                    _update_metric_dict(metrics, "iou_050_correct" if iou50 else "iou_050_failed")
                    _update_metric_dict(metrics, "giou_025_correct" if giou_d.get(0.25) else "giou_025_failed")
                    _update_metric_dict(metrics, "giou_050_correct" if giou_d.get(0.50) else "giou_050_failed")

                    # optional composite visualisation
                    if args.inference_dump and batch_id < args.inference_dump_limit:
                        save_dir = os.path.join(args.out_dir, "saved_images")
                        os.makedirs(save_dir, exist_ok=True)
                        pm = {n: {"q": o["q"][i], "ang": o["ang"][i], "width": o["width"][i]}
                              for n, o in expert_out.items()}
                        pm["ensemble"] = {"q": q_out[i], "ang": ang_out[i], "width": w_out[i]}
                        visualize_all_networks_composite(
                            image_tensor=x[i],
                            pred_maps_dict=pm,
                            gt_grasps=grasps,
                            img_id=img_id,
                            epoch=epoch_idx + 1,
                            batch_id=batch_id,
                            device=device,
                            save_dir=save_dir,
                        )

        # update progress bar
        if args.rank == 0:
            avg_loss_so_far = metrics["loss"] / total_samples
            pbar.set_postfix(loss=f"{avg_loss_so_far:.4f}")

        # log mini-batch to W&B
        if args.rank == 0 and wandb.run and batch_id % 50 == 0:
            wandb.log(
                {"train_batch/loss": loss.item(),
                 "hyper/lr": optimizer.param_groups[0]["lr"]}
            )

        if batches_per_epoch and batch_id >= batches_per_epoch:
            break

    # ───────────────────────────────────────────────────────── 2. REDUCTION
    synced = _sync_dict(metrics, device)
    tot_samp_tensor = torch.tensor(total_samples, device=device)
    if dist.is_initialized():
        dist.all_reduce(tot_samp_tensor, op=dist.ReduceOp.SUM)
    tot_samples = tot_samp_tensor.item()

    avg_loss = synced["loss"] / tot_samples if tot_samples else float("inf")
    pct = lambda k: synced[k + "_correct"]
    rat = lambda c, f: c / (c + f) if c + f else 0.0
    iou25 = rat(pct("iou_025"), synced["iou_025_failed"])
    iou50 = rat(pct("iou_050"), synced["iou_050_failed"])
    giu25 = rat(pct("giou_025"), synced["giou_025_failed"])
    giu50 = rat(pct("giou_050"), synced["giou_050_failed"])

    if args.rank == 0:
        logger.info(
            f"╭─ Epoch {epoch_idx+1}/{total_epochs} │ "
            f"loss {avg_loss:.4f} │ iou@.25 {iou25:.3f} │ iou@.50 {iou50:.3f} │ "
            f"giou@.25 {giu25:.3f} │ giou@.50 {giu50:.3f}"
        )

    # ───────────────────────────────────────────────────────── 3. CLEAN-UP
    if args.distributed:
        dist.barrier()
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "loss": avg_loss,
        "iou_025": iou25, "iou_050": iou50,
        "giou_025": giu25, "giou_050": giu50,
        "iou": iou25,   # legacy aliases
        "giou": giu25,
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

    model_instance = net.module if isinstance(net, (nn.DataParallel, DDP)) else net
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
        # ─── 2 ✱  SYNC ACROSS GPUS  ───────────────────────────────────────────
    synced_metrics = _sync_dict(metrics, device)

    total_samples_tensor = torch.tensor(total_samples, device=device)
    if dist.is_initialized():
        dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
    synced_total_samples = total_samples_tensor.item()
    # ──────────────────────────────────────────────────────────────────────

    # Compute global averages / ratios
    avg_loss = (
        synced_metrics['loss'] / synced_total_samples
        if synced_total_samples else float('inf')
    )

    _ratio = lambda c, f: c / (c + f) if (c + f) else 0.
    iou_025 = _ratio(synced_metrics['iou_025_correct'], synced_metrics['iou_025_failed'])
    iou_050 = _ratio(synced_metrics['iou_050_correct'], synced_metrics['iou_050_failed'])
    giou_025 = _ratio(synced_metrics['giou_025_correct'], synced_metrics['giou_025_failed'])
    giou_050 = _ratio(synced_metrics['giou_050_correct'], synced_metrics['giou_050_failed'])


    logger.info(f"{split_name} Results: Loss={avg_loss:.4f}, IOU@0.25: {iou_025:.4f}, GIoU@0.25: {giou_025:.4f}")
    return {
        'loss': avg_loss, 'iou_025': iou_025, 'iou_050': iou_050, 'giou_025': giou_025, 'giou_050': giou_050,
        'detailed_results_df': pd.DataFrame(per_image_eval_data)
    }


def objective(trial, train_dataset, val_dataset, args, study_name_prefix, device, fold_id, all_loaded_experts, adapted_experts):
    """Defines a single Optuna trial, including model creation, training, and evaluation."""
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
    logger.info(f"--- Starting Trial {trial.number} (Fold {fold_id}) ---")

    # Set up logging for this specific trial.
    run_name = f"trial_{trial.number}_fold_{fold_id}_{args.model}"
    tb_log_dir = os.path.join(args.log_base_dir, "tensorboard", study_name_prefix, run_name)
    writer = SummaryWriter(log_dir=tb_log_dir)
    wandb.init(
        project="ensemble_learning", entity="venkmullur221", # Your W&B details
        group=study_name_prefix, name=run_name, config=trial.params,
        tags=[args.model, args.net_type, f"fold_{fold_id}"], reinit=True, job_type="train"
    )

    best_val_giou_for_trial = -1.0
    best_model_path_for_trial = None

    try:
        # Suggest hyperparameters for Optuna to search, or use fixed ones.
        base_lr = args.fixed_lr if args.fixed_lr is not None else trial.suggest_float("base_lr", 1e-5, 5e-4, log=True)
        batch_size = args.fixed_bs or trial.suggest_categorical("batch_size", [8, 16, 32])
        epochs = args.fixed_epochs or trial.suggest_int("epochs", args.min_epochs_trial, args.max_epochs_trial)
        
        # Lambdas for regularization
        lambda_router = trial.suggest_float("lambda_router", 0.05, 0.2, log=True)
        lambda_consistency = trial.suggest_float("lambda_consistency", 0.005, 0.02, log=True)
        lambda_balance = trial.suggest_float("lambda_balance", 0.005, 0.02, log=True)
        
        # Initial k for the smooth scheduler
        k_percent_oracle_init = trial.suggest_float("k_percent_oracle_init", 0.02, 0.1)

        # Model architecture params
        unified_channels = trial.suggest_categorical("unified_channels", [48, 64, 96])
        router_hidden_dim = trial.suggest_categorical("router_hidden_dim", [96, 128, 192])

        # --- ORGANIZE HYPERPARAMETERS ---
        hyperparams_for_loss = {
            "lambda_router": lambda_router,
            "lambda_consistency": lambda_consistency,
            "lambda_balance": lambda_balance,
            "k_percent_oracle": k_percent_oracle_init, # Pass the initial k-value
        }
        wandb.config.update({
            "base_lr": base_lr, "batch_size": batch_size, "epochs": epochs,
            "unified_channels": unified_channels, "router_hidden_dim": router_hidden_dim,
            **hyperparams_for_loss
        })

        # Create data loaders for this trial.
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
        logger.info(f"Trial {trial.number} (F{fold_id}) Params: LR={base_lr:.2e}, BS={batch_size}, Epochs={epochs}")
        
        # Create a new model instance for this trial.
        # --- MODEL CREATION ---
        model_kwargs_for_creation = {
            'unified_channels': unified_channels,
            'router_hidden_dim': router_hidden_dim,
        }
        input_channels, _, _ = get_model_input_details(train_loader, device)
        network = create_model(args.model, input_channels, 300, 300, logger,
                               adapted_experts=adapted_experts,
                               model_kwargs=model_kwargs_for_creation,
                               device=device)


        
        if torch.cuda.device_count() > 1 and not isinstance(network, nn.DataParallel):
            network = nn.DataParallel(network)
        network = network.to(device)

        if hasattr(network, "set_total_steps"):
            network.set_total_steps(len(train_loader) * epochs)

        # --- OPTIMIZER AND SCHEDULER (Corrected) ---
        optimizer = torch.optim.AdamW(network.parameters(), lr=base_lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=base_lr * 10,
            total_steps=len(train_loader) * epochs,
            pct_start=0.2,
            anneal_strategy='cos'
        )
        
        trial_model_out_dir = os.path.join(args.out_dir, study_name_prefix, f"trial_{trial.number}_fold_{fold_id}")
        os.makedirs(trial_model_out_dir, exist_ok=True)

        warmup_epochs = 5
        for epoch_idx in range(epochs):
            epoch_start_time = time.time()
            model_instance = network.module if isinstance(network, nn.DataParallel) else network
            
            # Set up optimizer with staged learning rates if needed.
            param_groups = get_optimizer_params(model_instance, epoch_idx, base_lr, warmup_epochs=3)
            optimizer = torch.optim.AdamW(network.parameters(), lr=base_lr, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=base_lr * 10,
                total_steps=len(train_loader) * epochs,
                pct_start=0.2,
                anneal_strategy='cos'
            )

            # Use soft routing during warmup, then switch to hard routing.
            if epoch_idx >= warmup_epochs: model_instance.use_hard = True
            else: model_instance.use_hard = False

            model_instance.set_training_step(epoch_idx * len(train_loader))   

            train_results = train_epoch(epoch_idx, epochs, network, train_loader, optimizer, scheduler, adapted_experts,
                            all_loaded_experts, device, scaler, args.use_amp,
                            args=args, hyperparams_for_pass=hyperparams_for_loss)
            
            val_results = evaluate(network, epoch_idx, epochs, val_loader, adapted_experts, all_loaded_experts, 
                                   device, "validation", args.use_amp, args=args)
            
            epoch_duration = time.time() - epoch_start_time
            primary_val_metric = val_results['giou_050'] # This is what we optimize for.
            
            # Periodically run a "drop-one-expert" ablation to check for over-reliance. BUGGYYYY
            if (epoch_idx + 1) % 5 == 0:
                logger.info(f"--- Running Drop-One-Expert Ablation for Epoch {epoch_idx + 1} ---")

            logger.info(f"T{trial.number} F{fold_id} E{epoch_idx+1}/{epochs} | "
                       f"Tr L:{train_results['loss']:.3f}, GIoU:{train_results['giou_050']:.3f} | "
                       f"V L:{val_results['loss']:.3f}, GIoU:{val_results['giou_050']:.3f} | "
                       f"Time:{epoch_duration:.1f}s")

            # Log everything to W&B and TensorBoard.
            log_data_wandb = {
                'Epoch': epoch_idx + 1, 'Train/Loss_epoch': train_results['loss'], 'Train/GIOU_050_epoch': train_results['giou_050'],
                'Validation/Loss': val_results['loss'], 'Validation/GIOU_050': val_results['giou_050'],
                'Epoch Time (s)': epoch_duration, 'Learning Rate': optimizer.param_groups[0]['lr'],
            }
            wandb.log(log_data_wandb)
            writer.add_scalar('Loss/Train_epoch', train_results['loss'], epoch_idx)
            writer.add_scalar('GIOU_050/Validation_epoch', primary_val_metric, epoch_idx)

            # Save the model if it's the best one for this trial so far.
            if primary_val_metric > best_val_giou_for_trial:
                best_val_giou_for_trial = primary_val_metric
                model_filename = f'{args.model}_trial_{trial.number}_best.pth'
                current_model_path = os.path.join(trial_model_out_dir, model_filename)
                torch.save(model_instance.state_dict(), current_model_path)
                best_model_path_for_trial = current_model_path
                logger.info(f"T{trial.number} E{epoch_idx+1}: New best model saved with Val GIoU@0.50: {primary_val_metric:.4f}")
                
                # Update trial metadata with the best model path.
                trial.set_user_attr("best_model_path_for_trial", best_model_path_for_trial)
                trial.set_user_attr("best_iou_for_trial", best_val_giou_for_trial)

            # Let Optuna know the result and check if we should prune (stop) this trial.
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
        wandb.summary.update({'state': 'failed', 'error_message': str(e)})
        return -1.0 
    finally:
        # Clean up resources to prevent leaks between trials.
        if writer: writer.close()
        if wandb.run: wandb.finish(quiet=True)
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()