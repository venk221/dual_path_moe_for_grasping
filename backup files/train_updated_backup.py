import argparse
import os
import sys
import time
import logging
from datetime import datetime
import optuna
from optuna import Trial
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
import numpy as np
from ori_giou.util import box_ops
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from matplotlib.path import Path
import numpy as np
import gc
import shutil
from utils.dataset_processing import grasp

import wandb
from torch.utils.tensorboard import SummaryWriter

from Datasets.expert_out_alt_2 import ExpertOutDataset
from Datasets.jacquard import JacquardDataset
from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.weighted_model import FGWENN
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Resnet34.model import GraspResnet34
from Ensembles.Unet_pp.Unet_3Plus import UNet_3Plus
from Ensembles.HiFormer.HiFormer import HiFormer
from Ensembles.TransUnet.networks.vit_seg_modeling import VisionTransformer as Trans_Vit, CONFIGS

from Experts.STAVSSMamba.unet.unet_stvit import UNet_STA_Mamba
from Experts.STA_Unet.unet.unet_stvit import UNet_STA
from Experts.Mamba.vmunet import VMUNet
from Experts.GPNN.model import GatedPixelCNN
from Experts.Generative.models.ggcnn import GGCNN
from Experts.Residual.inference.models.grconvnet import GenerativeResnet

from utils.common import post_process_output, save_loss_and_iou_histogram_plot
from utils.dataset_processing import evaluation

logger = logging.getLogger()

def setup_logging(args, curr_time):
    """Sets up logging configuration."""
    log_dir = f"./logs/current/{args.net_type}"
    os.makedirs(log_dir, exist_ok=True)
    log_filename = os.path.join(log_dir, f"train_{args.model}_{curr_time}.log")

    # Clear existing handlers if any
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # File Handler
    file_handler = logging.FileHandler(log_filename, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Stream Handler (Console)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info("Logging configured.")


def create_data_splits(dataset, train_split=0.8, val_split=0.1, test_split=0.1, seed=65):
    """Create indices for train, validation, and test splits."""
    dataset_size = len(dataset)
    indices = list(range(dataset_size))

    np.random.seed(seed)
    np.random.shuffle(indices)

    train_end = int(train_split * dataset_size)
    val_end = int((train_split + val_split) * dataset_size)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    return train_indices, val_indices, test_indices

def evaluate(net, data_loader, split_name="test"):
    """Evaluate the model on the given dataset split."""
    net.eval()
    results = {'correct': 0, 'failed': 0, 'loss': 0, 'losses': {}}
    total_samples = 0
    avg_loss = 0

    logger.info(f"Starting evaluation on {split_name} set")

    try:
        with torch.no_grad():
            for id, (x, y, didx, _, _) in enumerate(data_loader):
                xc = x.to(device)
                yc = [yy.to(device) for yy in y]
                # Use module if DataParallel
                if isinstance(net, nn.DataParallel):
                     lossd = net.module.compute_loss(xc, yc)
                else:
                     lossd = net.compute_loss(xc, yc)

                current_loss = lossd['loss'].item()
                results['loss'] += current_loss

                # Accumulate individual losses if needed (optional for evaluation)
                # for ln, l in lossd['losses'].items():
                #     if ln not in results['losses']:
                #         results['losses'][ln] = 0
                #     results['losses'][ln] += l.item()

                q_out, ang_out, w_out = post_process_output(
                    lossd['pred']['pos'], lossd['pred']['cos'],
                    lossd['pred']['sin'], lossd['pred']['width']
                )

                s = evaluation.calculate_iou_match(
                    q_out, ang_out,
                    data_loader.dataset.dataset.get_grasps(didx), # Access original dataset
                    no_grasps=2,
                    grasp_width=w_out
                )

                if id % 50 == 0:
                    logger.info(f'Evaluated {id} / {len(data_loader)}')

                if s:
                    results['correct'] += 1
                else:
                    results['failed'] += 1
                total_samples += 1

        if total_samples > 0:
            avg_loss = results['loss'] / total_samples
            iou = results['correct'] / total_samples 
            logger.info(f"{split_name.capitalize()} Set Results:")
            logger.info(f"Total samples: {total_samples}")
            logger.info(f"Correct predictions: {results['correct']}")
            logger.info(f"Failed predictions: {results['failed']}")
            logger.info(f"Average Loss: {avg_loss:.4f}")
            logger.info(f"IOU: {iou:.4f}")
        else:
            logger.warning(f"No samples evaluated in {split_name} set.")
            iou = 0.0
            avg_loss = 0.0

    except Exception as e:
        logger.error(f"Error during {split_name} evaluation: {str(e)}", exc_info=True)
        iou = 0.0 # Return 0 IOU on error
        avg_loss = float('inf')

    # Return average loss and IOU
    return {'iou': iou, 'loss': avg_loss, 'correct': results['correct'], 'failed': results['failed']}


def objective(trial: Trial, train_dataset, val_dataset, args, study_name, device):
    """Optuna objective function for hyperparameter optimization with logging."""
    logger.info(f"--- Starting Trial {trial.number} for study '{study_name}' ---")

    # --- Initialize Logging ---
    run_name = f"trial_{trial.number}_{args.model}"
    tb_log_dir = os.path.join("logs", "tensorboard", study_name, run_name)
    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)

    wandb.init(
        project="ensemble_learning", 
        entity='vkapoor-wpi', 
        group=study_name,
        name=run_name,
        config=trial.params, 
        reinit=True, 
        job_type="train",
        # dir=os.path.join("logs", "wandb") # Optional: Set local wandb log directory
    )

    try:
        # Suggest hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True) 
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32]) 
        # batch_size = trial.suggest_int("batch_size", 8, 32, step=8)
        epochs = trial.suggest_int("epochs", 15, 35, step=5)

        # Store hyperparams for logging & saving model name
        hyperparams = {
            "learning_rate" : learning_rate,
            "batch_size" : batch_size,
            "epochs" : epochs,
            "model": args.model,
            "net_type": args.net_type,
            "trial_number": trial.number
        }
        # --- Log Hyperparameters ---
        writer.add_hparams(
            {k: v for k, v in hyperparams.items() if k not in ['model', 'net_type', 'trial_number']}, # Log only numeric/categorical hparams here
            {'hparam/dummy_metric': 0} # TensorBoard requires a metric dict with add_hparams
        )
        wandb.config.update(hyperparams) # wandb already got them via init, but update ensures all are there
        # --- End Log Hyperparameters ---

        # Create data loaders
        # Ensure subset indices are accessing the *original* dataset for get_grasps
        if isinstance(train_dataset, Subset):
            original_train_dataset = train_dataset.dataset
        else:
            original_train_dataset = train_dataset # Should not happen with current setup but good practice

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=16, pin_memory=True) # Added workers/pin_memory
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True) # Val BS usually 1

        logger.info(f"Trial {trial.number} parameters: {hyperparams}")

        # Initialize model (using locals() or a dict for cleaner selection)
        model_map = {
            'FGENN': FGENN, 'FGWENN': FGWENN, 'UNetENN': UNetENN,
            'GRCNN': GenerativeResnet, 'GPNN': GatedPixelCNN, 'GGCNN': GGCNN,
            'HiFormer': HiFormer, 'UNet_3Plus': UNet_3Plus, 'TransUnet': Trans_Vit,
            'UNet_STA_Mamba': UNet_STA_Mamba, 'UNet_STA': UNet_STA, 'VMUnet': VMUNet
        }
        model_class = model_map.get(args.model)

        if not model_class:
             raise ValueError(f"Unrecognized model {args.model}")

        # Determine input channels/shape correctly from a sample
        sample_x, _, _, _, _ = original_train_dataset[0] # Get a sample from original dataset
        input_channels = sample_x.shape[0]
        input_shape_hw = (sample_x.shape[1], sample_x.shape[2])

        # Initialize model
        if args.model == 'FGENN':
            network = FGENN(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == 'FGWENN':
            network = FGWENN(4, (train_loader.dataset.dataset[0][0].shape[0] - 4) // 3)
        elif args.model == 'UNetENN':
            network = UNetENN(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == 'GRCNN':
            shape = train_loader.dataset.dataset[0][0].shape
            network = GenerativeResnet(shape[0], (shape[1], shape[2]))
        elif args.model == 'GPNN':
            shape = train_loader.dataset.dataset[0][0].shape
            network = GatedPixelCNN(in_channels=shape[0])
        elif args.model == 'GGCNN':
            network = GGCNN(input_channels=1) # Depth: input_channels=1   RGB: input_channels=3 
        elif args.model == "HiFormer":
            shape = train_loader.dataset.dataset[0][0].shape
            # network = HiFormer(shape[1], shape[0])
            network = HiFormer(in_chans=shape[0]) # dont change the img_size, we account for it in the InConv()
        elif args.model == 'UNet_3Plus':
            shape = train_loader.dataset.dataset[0][0].shape
            network = UNet_3Plus(in_channels=shape[0])
        elif args.model == 'TransUnet':
            config_vit = CONFIGS['R50-ViT-B_16']
            config_vit.n_classes = 64
            config_vit.n_skip = 3
            config_vit.patches.grid = (14, 14)  # refer to the patches.grid in transUnet trainer
            shape = train_loader.dataset.dataset[0][0].shape
            network = Trans_Vit(config=config_vit, in_channels=shape[0])
        elif args.model == "UNet_STA_Mamba":
            network = UNet_STA_Mamba(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == "UNet_STA":
            network = UNet_STA(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == "VMUnet":
            network = VMUNet(input_channels=train_loader.dataset.dataset[0][0].shape[0])
        else:
            raise ValueError(f"Unrecognized model {args.model}")

        logger.info(f"Initialized model: {type(network).__name__}")

        if torch.cuda.device_count() > 1:
            logger.info(f"Using {torch.cuda.device_count()} GPUs!")
            network = nn.DataParallel(network)
        network = network.to(device)

        optimizer = optim.AdamW(network.parameters(), lr=learning_rate)
        best_iou = -1.0 # Initialize to a value lower than possible IOU
        best_model_path = None

        # Track losses for plotting per trial
        # No need for separate lists if logging per epoch
        # total_loss, p_losses, width_losses, sin_losses, cos_losses, val_ious, val_losses = [], [], [], [], [], [], []

        for epoch in range(epochs):
            epoch_start_time = time.time()
            # Training
            network.train()
            # Pass device to train function
            train_results = train(epoch, network, train_loader, optimizer, device)
            train_loss = train_results['loss']
            train_losses_detailed = train_results['losses'] # Contains p_loss, width_loss etc.

            # Validation
            val_results = evaluate(network, val_loader, "validation")
            val_iou = val_results['iou']
            val_loss = val_results['loss']

            epoch_duration = time.time() - epoch_start_time
            logger.info(f'Epoch {epoch}/{epochs-1} | Time: {epoch_duration:.2f}s | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IOU: {val_iou:.4f}')

            # --- Log Metrics ---
            log_data = {
                'Epoch': epoch,
                'Train/Loss': train_loss,
                'Validation/Loss': val_loss,
                'Validation/IOU': val_iou,
                'Epoch Time (s)': epoch_duration,
            }
            # Add detailed training losses
            for loss_name, loss_val in train_losses_detailed.items():
                log_data[f'Train/{loss_name}'] = loss_val

            wandb.log(log_data, step=epoch)

            writer.add_scalar('Loss/Train', train_loss, epoch)
            writer.add_scalar('Loss/Validation', val_loss, epoch)
            writer.add_scalar('IOU/Validation', val_iou, epoch)
            writer.add_scalar('Timing/Epoch_Seconds', epoch_duration, epoch)
            for loss_name, loss_val in train_losses_detailed.items():
                 writer.add_scalar(f'Loss/Train_{loss_name}', loss_val, epoch)
            # --- End Log Metrics ---

            # Save best model based on validation IOU
            if val_iou > best_iou:
                best_iou = val_iou
                if not os.path.exists(args.out_dir):
                    os.makedirs(args.out_dir)

                # Include trial number and key hyperparams in filename for clarity
                # Format learning rate nicely
                lr_str = f"{learning_rate:.1e}".replace('.','p') # e.g., 1e-04 -> 1e-04
                model_filename = f'trial_{trial.number}_epoch_{epoch:02d}_iou_{val_iou:.4f}_lr_{lr_str}_bs_{batch_size}.pth'
                best_model_path = os.path.join(args.out_dir, model_filename)

                # Save the model state_dict for flexibility, or the whole model
                model_to_save = network.module if isinstance(network, nn.DataParallel) else network
                # torch.save(model_to_save.state_dict(), best_model_path)
                torch.save(model_to_save, best_model_path) # Saving whole model as before
                logger.info(f"Epoch {epoch}: New best model saved with IOU: {val_iou:.4f} to {best_model_path}")

                # --- Wandb: Save best model artifact (optional but recommended) ---
                # artifact = wandb.Artifact(f'{study_name}-best_model-trial_{trial.number}', type='model')
                # artifact.add_file(best_model_path)
                # wandb.log_artifact(artifact, aliases=['best', f'trial_{trial.number}'])
                # --- End Wandb Save ---

            # Optuna Pruning / Reporting
            trial.report(val_iou, epoch)
            # if trial.should_prune():
            #     logger.warning(f"Trial {trial.number} pruned at epoch {epoch}.")
            #     wandb.summary['state'] = 'pruned'
            #     wandb.summary['pruned_epoch'] = epoch
            #     raise optuna.exceptions.TrialPruned()

        # Trial finished successfully (no pruning)
        logger.info(f"Trial {trial.number} finished. Best Val IOU: {best_iou:.4f}")

        # Save final loss plot for this trial (optional, as logs are in wandb/tb)
        # Consider removing if relying solely on wandb/tb plots
        # save_loss_and_iou_histogram_plot(...) # Needs updated lists if kept

        # --- Log final trial results ---
        writer.add_hparams(
            {k: v for k, v in hyperparams.items() if k not in ['model', 'net_type', 'trial_number']},
            {'hparam/best_val_iou': best_iou, 'hparam/final_val_loss': val_loss} # Log final metrics with hparams
        )
        wandb.summary['best_val_iou'] = best_iou
        wandb.summary['final_val_loss'] = val_loss # Log last epoch's val loss
        wandb.summary['final_train_loss'] = train_loss # Log last epoch's train loss
        wandb.summary['state'] = 'completed'
        if best_model_path:
            wandb.summary['best_model_path'] = best_model_path
        # --- End Log final trial results ---

        # Return best IOU achieved in this trial for Optuna study optimization
        # Also return path and hyperparams for potential later use (like testing best overall model)
        return best_iou #, best_model_path, hyperparams

    # except optuna.exceptions.TrialPruned as e:
    #     # Ensure this exception is re-raised so Optuna handles pruning correctly
    #     raise e
    except Exception as e:
        logger.error(f"Error during trial {trial.number} execution: {str(e)}", exc_info=True)
        # --- Log Error ---
        wandb.summary['state'] = 'failed'
        wandb.summary['error_message'] = str(e)
        # --- End Log Error ---
        # Optuna needs a value even on failure, return a very bad one
        return -1.0, None, hyperparams # Or raise the exception if Optuna handles it
    finally:
        # --- Finalize Logging ---
        logger.info(f"--- Finalizing Trial {trial.number} ---")
        writer.close()
        wandb.finish()
        # --- End Finalize Logging ---

def train(epoch, net, train_data, optimizer, device, batches_per_epoch=None): # Pass device
    """Training function for a single epoch."""
    results = {'loss': 0, 'losses': {}}
    net.train()
    batch_idx = 0
    total_loss_accum = 0.0
    detailed_losses_accum = {}

    max_batches = batches_per_epoch if batches_per_epoch else len(train_data)

    start_time = time.time()
    for batch_id, (x, y, _, _, _) in enumerate(train_data):
        if batches_per_epoch and batch_idx >= batches_per_epoch:
            break

        xc = x.to(device, non_blocking=True) # Use non_blocking with pin_memory
        yc = [yy.to(device, non_blocking=True) for yy in y]

        optimizer.zero_grad()

        # Use module if DataParallel
        if isinstance(net, nn.DataParallel):
            lossd = net.module.compute_loss(xc, yc)
        else:
            lossd = net.compute_loss(xc, yc)

        loss = lossd['loss']

        # Check for NaN/Inf loss
        if not torch.isfinite(loss):
            logger.error(f"Epoch {epoch}, Batch {batch_id}: Non-finite loss detected: {loss.item()}. Skipping backward pass.")
            # Consider stopping the trial or logging specific inputs if this happens often
            continue # Skip this batch update

        loss.backward()
        # Optional: Gradient Clipping
        # torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimizer.step()

        current_loss = loss.item()
        total_loss_accum += current_loss

        # Accumulate detailed losses
        for ln, l in lossd['losses'].items():
             loss_item = l.item()
             if ln not in detailed_losses_accum:
                 detailed_losses_accum[ln] = 0.0
             detailed_losses_accum[ln] += loss_item

        batch_idx += 1 # Increment only after successful batch

        # Log less frequently to console
        if batch_id % 50 == 0:
            logger.info(f'Epoch: {epoch}, Batch: {batch_id}/{max_batches}, Loss: {current_loss:.6f}')
            # Optional: Log detailed losses to console less often
            # detailed_loss_str = " | ".join([f"{k}: {v.item():.4f}" for k,v in lossd['losses'].items()])
            # logger.info(f'  Detailed Losses: {detailed_loss_str}')


    end_time = time.time()
    logger.info(f"Epoch {epoch} Training Phase Duration: {end_time - start_time:.2f}s")

    if batch_idx > 0:
        results['loss'] = total_loss_accum / batch_idx
        for ln in detailed_losses_accum:
            results['losses'][ln] = detailed_losses_accum[ln] / batch_idx
    else:
        logger.warning(f"Epoch {epoch}: No batches were successfully processed in training.")
        results['loss'] = 0.0 # Or handle as error

    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Grasping Models with Optuna and Logging")
    parser.add_argument('--out-dir', type=str, default='./trained_models', help='Output directory for trained models')
    parser.add_argument('--dataset-path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--model', type=str, default='HiFormer', help='Model architecture name')
    parser.add_argument('--n-trials', type=int, default=20, help='Number of Optuna trials')
    parser.add_argument('--net-type', type=str, default='ensemble', choices=['ensemble', 'expert'], help='Type of network (ensemble/expert)')
    # Add dataset start/end if needed by ExpertOutDataset
    # parser.add_argument('--start', type=float, default=0.0, help='Start fraction of dataset')
    # parser.add_argument('--end', type=float, default=1.0, help='End fraction of dataset')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for data splitting')
    args = parser.parse_args()

    curr_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(args, curr_time) # Setup logging first

    # Make output directory if it doesn't exist
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Running on device: {device}')
    logger.info(f'Using Model: {args.model}')
    logger.info(f'Network Type: {args.net_type}')
    logger.info(f'Number of Optuna Trials: {args.n_trials}')
    logger.info(f'Output Directory: {args.out_dir}')
    logger.info(f'Dataset Path: {args.dataset_path}')

    # Load the full dataset
    logger.info("Loading dataset...")
    try:
        # Adjust dataset loading based on net_type logic
        if args.net_type == 'ensemble':
             # Assuming ExpertOutDataset default loads all experts for ensemble input
             full_dataset = ExpertOutDataset(args.dataset_path) # Add start/end if needed
        elif args.net_type == 'expert':
             # Assuming ExpertOutDataset with empty list loads only base data for expert training
            #  full_dataset = ExpertOutDataset(args.dataset_path, experts=[]) # Add start/end if needed
            full_dataset = JacquardDataset(args.dataset_path) 
        else:
            # This case should not be reached due to choices in argparse
            logger.error(f"Invalid network type '{args.net_type}'. Exiting.")
            sys.exit(1)
        logger.info(f"Dataset loaded successfully. Total samples: {len(full_dataset)}")
    except Exception as e:
        logger.error(f"Failed to load dataset from {args.dataset_path}: {e}", exc_info=True)
        sys.exit(1)


    # Create 80-10-10 splits
    logger.info("Creating data splits...")
    train_indices, val_indices, test_indices = create_data_splits(full_dataset, 0.8, 0.1, 0.1, seed=args.seed)

    # Create dataset subsets
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)
    logger.info(f"Dataset splits created: Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Create and run Optuna study
    # Use model name and timestamp for a unique study name
    study_name = f"{args.model}_{args.net_type}_{curr_time}"
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize"
    )

    logger.info(f"Starting Optuna study: {study_name} for {args.n_trials} trials...")

    # Keep track of the best trial results across the whole study
    overall_best_iou = -1.0
    overall_best_model_path = None
    overall_best_hyperparams = None
    overall_best_trial_number = -1

    # Wrap the objective call to pass necessary arguments
    objective_func = lambda trial: objective(trial, train_dataset, val_dataset, args, study_name, device)

    try:
        study.optimize(objective_func, n_trials=args.n_trials, timeout=None) # Set timeout in seconds if needed

        # After study completion, retrieve best trial results from Optuna study object
        if study.best_trial:
            overall_best_trial_number = study.best_trial.number
            overall_best_iou = study.best_trial.value # This is the value returned by objective (best_iou)
            overall_best_hyperparams = study.best_trial.params # Optuna stores the suggested params

            # Finding the corresponding model path requires linking trial results back.
            # We need the `user_attrs` or similar if we stored the path there,
            # or retrieve it from the logging messages / file system if named consistently.
            # Let's try to reconstruct the best model path based on the best trial's info
            # This assumes the naming convention in `objective` is consistent.
            best_lr_str = f"{overall_best_hyperparams['learning_rate']:.1e}".replace('.', 'p')
            best_bs = overall_best_hyperparams['batch_size']
            # We don't know the exact epoch it was saved, but can search based on trial number pattern
            potential_path_pattern = os.path.join(args.out_dir, f'trial_{overall_best_trial_number}_epoch_*_iou_{overall_best_iou:.4f}_lr_{best_lr_str}_bs_{best_bs}.pth')

            import glob
            matching_files = glob.glob(potential_path_pattern)
            if matching_files:
                # Sort by epoch number (extracted from filename) if multiple matches, take the latest epoch
                def get_epoch_from_path(path):
                    try:
                        return int(path.split('_epoch_')[1].split('_')[0])
                    except: return -1
                matching_files.sort(key=get_epoch_from_path, reverse=True)
                overall_best_model_path = matching_files[0] # Take the one with highest epoch if multiple matches
                logger.info(f"Found potential best model path via pattern: {overall_best_model_path}")
            else:
                logger.warning(f"Could not automatically find the best model path for trial {overall_best_trial_number} using pattern: {potential_path_pattern}. Manual check needed.")
                # As a fallback, maybe log the path during the trial using trial.set_user_attr("best_model_path", best_model_path)
                # Then retrieve it: overall_best_model_path = study.best_trial.user_attrs.get("best_model_path")


            logger.info("\n--- Optuna Study Finished ---")
            logger.info(f"Best Trial Number: {overall_best_trial_number}")
            logger.info(f"Best Validation IOU: {overall_best_iou:.4f}")
            logger.info(f"Best Hyperparameters: {overall_best_hyperparams}")
            logger.info(f"Best Model Path (estimated): {overall_best_model_path}")

             # --- Log overall best results to WandB ---
            # Create a final summary run or add to the last run? Easier to just log to console/file here.
            # You could potentially create a final wandb run summarizing the study.
             # --- End log overall results ---

        else:
            logger.warning("Optuna study finished, but no best trial was found (possibly no trials completed successfully).")

    except Exception as e:
        logger.error(f"An error occurred during the Optuna study: {e}", exc_info=True)


    # --- Final Evaluation on Test Set using the Overall Best Model ---
    if overall_best_model_path and os.path.exists(overall_best_model_path) and overall_best_hyperparams:
        logger.info("\n--- Evaluating Best Model from Study on Test Set ---")
        try:
            # Load best model
            # Ensure map_location handles CPU vs GPU loading if necessary
            best_model = torch.load(overall_best_model_path, map_location=device)
            # If state_dict was saved:
            # model_class = ... # Re-instantiate model using best hyperparams if needed
            # best_model = model_class(...)
            # best_model.load_state_dict(torch.load(overall_best_model_path, map_location=device))

            if isinstance(best_model, nn.Module): # Check if it's a model object
                if torch.cuda.device_count() > 1 and not isinstance(best_model, nn.DataParallel):
                    logger.info("Applying DataParallel to the loaded best model for evaluation.")
                    best_model = nn.DataParallel(best_model)
                best_model = best_model.to(device)

                # Create test loader (use best batch size? typically 1 for evaluation consistency)
                test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
                logger.info(f"Test loader created with Batch Size: 1")

                # Evaluate on test set
                test_results = evaluate(best_model, test_loader, "test")
                final_iou = test_results['iou']
                final_test_loss = test_results['loss']

                logger.info(f"\nFinal Test Set Results:")
                logger.info(f"  IOU: {final_iou:.4f}")
                logger.info(f"  Loss: {final_test_loss:.4f}")
                logger.info(f"  Correct: {test_results['correct']}")
                logger.info(f"  Failed: {test_results['failed']}")

                # --- Log Test Results (Optional: Could log to a final wandb summary run) ---
                # E.g., wandb.init(project=..., name=f"{study_name}-final-test", ...)
                # wandb.log({"Test/IOU": final_iou, "Test/Loss": final_test_loss})
                # wandb.finish()
                # --- End Log Test ---

            else:
                logger.error("Loaded best model path does not contain a valid PyTorch module.")

        except Exception as e:
            logger.error(f"Failed to load or evaluate the best model from {overall_best_model_path}: {e}", exc_info=True)
    else:
        logger.warning("\nSkipping final test set evaluation: No best model path found or best model file doesn't exist.")

    logger.info("--- Script Finished ---")





"""import argparse
import os
import sys
import time
import logging
from datetime import datetime
import optuna
from optuna import Trial
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
import numpy as np
from ori_giou.util import box_ops
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from matplotlib.path import Path
import numpy as np
import gc
import shutil
from utils.dataset_processing import grasp
from tqdm import tqdm

import wandb
from torch.utils.tensorboard import SummaryWriter

from Datasets.expert_out_alt_2 import ExpertOutDataset
from Datasets.jacquard import JacquardDataset
from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.weighted_model import FGWENN
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Resnet34.model import GraspResnet34
from Ensembles.Unet_pp.Unet_3Plus import UNet_3Plus
from Ensembles.HiFormer.HiFormer import HiFormer
from Ensembles.TransUnet.networks.vit_seg_modeling import VisionTransformer as Trans_Vit, CONFIGS

from Experts.STAVSSMamba.unet.unet_stvit import UNet_STA_Mamba
from Experts.STA_Unet.unet.unet_stvit import UNet_STA
from Experts.Mamba.vmunet import VMUNet
from Experts.GPNN.model import GatedPixelCNN
from Experts.Generative.models.ggcnn import GGCNN
from Experts.Residual.inference.models.grconvnet import GenerativeResnet

from utils.common import save_loss_and_iou_histogram_plot
from utils.dataset_processing import evaluation
from eval_utils import convert_to_oriented_bbox, ensemble_evaluation, adjust_predicted_grasp, visualize_grasps, post_process_output

logger = logging.getLogger()

def setup_logging(args, curr_time):
    # Sets up logging configuration.
    log_dir = f"./logs/current/{args.net_type}"
    os.makedirs(log_dir, exist_ok=True)
    log_filename = os.path.join(log_dir, f"train_{args.model}_{curr_time}.log")

    # Clear existing handlers if any
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # File Handler
    file_handler = logging.FileHandler(log_filename, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Stream Handler (Console)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info("Logging configured.")


def create_data_splits(dataset, train_split=0.8, val_split=0.1, test_split=0.1, seed=65):
    # Create indices for train, validation, and test splits.
    dataset_size = len(dataset)
    indices = list(range(dataset_size))

    np.random.seed(seed)
    np.random.shuffle(indices)

    train_end = int(train_split * dataset_size)
    val_end = int((train_split + val_split) * dataset_size)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    return train_indices, val_indices, test_indices


def evaluate(net, data_loader, split_name="test", out_dir="./eval_outputs", visualize=False, device=torch.device('cuda')):
    # Evaluate the model on the given dataset split using IoU, GIoU, and ensemble metrics.
    net.eval()
    results = {
        'correct': 0, 'failed': 0, 'loss': 0, 'iou_success_rate': 0.0,
        'giou_results': {0.25: {'TP': 0, 'FP': 0, 'image_success': set()}},
        'adjusted_giou_results': {0.25: {'TP': 0, 'FP': 0, 'image_success': set()}},
        'disagreements': {
            'iou_pass_giou_fail': [], 'giou_pass_iou_fail': [],
            'iou_pass_adjusted_giou_fail': [], 'iou_fail_adjusted_giou_pass': []
        }
    }
    total_samples = 0
    vis_data = {}
    iou_results = {}
    giou_results = {}
    adjusted_giou_results = {}
    adjusted_predictions = []
    all_ground_truths = []
    all_predictions = []
    giou_thresholds = [0.25]

    logger.info(f"Starting evaluation on {split_name} set")
    os.makedirs(out_dir, exist_ok=True)
    viz_dir = os.path.join(out_dir, f"{split_name}_visualizations")
    viz_save_dir = os.path.join(viz_dir, "comparison_0.25")
    if visualize:
        os.makedirs(viz_save_dir, exist_ok=True)

    try:
        with torch.no_grad():
            for batch_idx, (x, y, didx, _, _) in enumerate(data_loader):
                xc = x.to(device, non_blocking=True)
                yc = [yy.to(device, non_blocking=True) for yy in y]
                if isinstance(net, nn.DataParallel):
                    lossd = net.module.compute_loss(xc, yc)
                else:
                    lossd = net.compute_loss(xc, yc)

                results['loss'] += lossd['loss'].item()
                q_img, ang_img, width_img = post_process_output(
                    lossd['pred']['pos'], lossd['pred']['cos'],
                    lossd['pred']['sin'], lossd['pred']['width']
                )
                batch_size = x.shape[0]

                for i in range(batch_size):
                    img_id = didx[i].item()
                    total_samples += 1

                    # Prepare visualization data
                    rgb_img = x[i, :3].permute(1, 2, 0).cpu().numpy()
                    if rgb_img.min() < 0:
                        rgb_img = ((rgb_img + 1) * 127.5).astype(np.uint8)
                    elif rgb_img.max() <= 1.0:
                        rgb_img = (rgb_img * 255).astype(np.uint8)
                    else:
                        rgb_img = rgb_img.astype(np.uint8)

                    # Get ground truth grasps
                    ground_truth = data_loader.dataset.dataset.get_grasps(img_id)
                    gt_points_list = ground_truth if isinstance(ground_truth, list) else ground_truth.grasp_arr
                    gt_boxes = []
                    for gt_grasp in gt_points_list:
                        if len(gt_grasp.points()) == 0:
                            continue
                        gt_box = convert_to_oriented_bbox(gt_grasp.points()[:, [1, 0]])
                        all_ground_truths.append({'image_id': img_id, 'grasp': gt_box})
                        gt_boxes.append(gt_box)

                    # Detect grasps
                    gs = grasp.detect_grasps(q_img[i], ang_img[i], width_img=width_img[i], no_grasps=1)
                    if not gs:
                        logger.info(f"No grasps found for image {img_id}")
                        results['failed'] += 1
                        iou_results[img_id] = {'success': False, 'max_gt_idx': None, 'max_iou_score': None}
                        for th in giou_thresholds:
                            results['giou_results'][th]['FP'] += 1
                            results['adjusted_giou_results'][th]['FP'] += 1
                            if th == 0.25:
                                giou_results[img_id] = {'is_tp': False, 'score': 0.0, 'max_gt_idx': None}
                                adjusted_giou_results[img_id] = {'is_tp': False, 'score': 0.0, 'max_gt_idx': None}
                        continue

                    g = gs[0]
                    grasp_points_xy = g.as_gr.points[:, [1, 0]]
                    pred_box = convert_to_oriented_bbox(grasp_points_xy)
                    confidence = np.max(q_img[i])
                    all_predictions.append({'confidence': confidence, 'image_id': img_id, 'grasp': pred_box})

                    if visualize:
                        vis_data[img_id] = {'img': rgb_img, 'gt': gt_points_list, 'pred': g}
                    else:
                        vis_data[img_id] = {'gt': gt_points_list, 'pred': g}

                    # IoU Evaluation
                    s, iou_matching_pairs = evaluation.calculate_iou_match2(
                        q_img[i], ang_img[i], data_loader.dataset.dataset.get_grasps(img_id),
                        no_grasps=1, iou=0.25
                    )
                    if s:
                        results['correct'] += 1
                        max_iou_pair = max(iou_matching_pairs, key=lambda x: x['iou_score']) if iou_matching_pairs else None
                        iou_results[img_id] = {
                            'success': True,
                            'max_gt_idx': max_iou_pair['gt_idx'] if max_iou_pair else None,
                            'max_iou_score': max_iou_pair['iou_score'] if max_iou_pair else None
                        }
                    else:
                        results['failed'] += 1
                        iou_results[img_id] = {'success': False, 'max_gt_idx': None, 'max_iou_score': None}

                    # GIoU Evaluation
                    if gt_boxes:
                        gt_boxes_tensor = torch.tensor(gt_boxes, dtype=torch.float32).to(device)
                        pred_box_tensor = torch.tensor([pred_box], dtype=torch.float32).to(device)
                        giou_scores = box_ops.generalized_box_iou(
                            box_ops.box_center_to_corners(gt_boxes_tensor),
                            box_ops.box_center_to_corners(pred_box_tensor)
                        )[:, 0]
                        max_giou = giou_scores.max().item()
                        max_gt_idx = giou_scores.argmax().item()
                        best_gt_box = gt_boxes[max_gt_idx]

                        ensemble_results = ensemble_evaluation(best_gt_box, pred_box)
                        pred_area = pred_box[2] * pred_box[3]
                        gt_area = best_gt_box[2] * best_gt_box[3]
                        area_diff_ratio = abs(pred_area - gt_area) / gt_area if gt_area > 0 else 0
                        was_adjusted = area_diff_ratio > 0.2

                        adjusted_pred_box = adjust_predicted_grasp(pred_box, best_gt_box) if was_adjusted else pred_box
                        adjusted_pred_boxes_tensor = torch.tensor([adjusted_pred_box], dtype=torch.float32).to(device)
                        adjusted_giou_scores = box_ops.generalized_box_iou(
                            box_ops.box_center_to_corners(gt_boxes_tensor),
                            box_ops.box_center_to_corners(adjusted_pred_boxes_tensor)
                        )[:, 0]
                        adjusted_max_giou = adjusted_giou_scores.max().item()
                        adjusted_ensemble_results = ensemble_evaluation(best_gt_box, adjusted_pred_box)

                        for th in giou_thresholds:
                            is_tp = (max_giou >= th) and ensemble_results['is_success']
                            adjusted_is_tp = (adjusted_max_giou >= th) and adjusted_ensemble_results['is_success']
                            if th == 0.25:
                                giou_results[img_id] = {
                                    'is_tp': is_tp, 'score': max_giou, 'max_gt_idx': max_gt_idx,
                                    'ensemble_results': ensemble_results
                                }
                                adjusted_giou_results[img_id] = {
                                    'is_tp': adjusted_is_tp, 'score': adjusted_max_giou, 'max_gt_idx': max_gt_idx,
                                    'ensemble_results': adjusted_ensemble_results
                                }
                            if is_tp:
                                results['giou_results'][th]['TP'] += 1
                                results['giou_results'][th]['image_success'].add(img_id)
                            else:
                                results['giou_results'][th]['FP'] += 1
                            if adjusted_is_tp:
                                results['adjusted_giou_results'][th]['TP'] += 1
                                results['adjusted_giou_results'][th]['image_success'].add(img_id)
                            else:
                                results['adjusted_giou_results'][th]['FP'] += 1
                            if not any(pred['image_id'] == img_id for pred in adjusted_predictions):
                                adjusted_predictions.append({
                                    'confidence': confidence, 'image_id': img_id, 'grasp': adjusted_pred_box
                                })
                    else:
                        for th in giou_thresholds:
                            results['giou_results'][th]['FP'] += 1
                            results['adjusted_giou_results'][th]['FP'] += 1
                            if th == 0.25:
                                giou_results[img_id] = {'is_tp': False, 'score': 0.0, 'max_gt_idx': None}
                                adjusted_giou_results[img_id] = {'is_tp': False, 'score': 0.0, 'max_gt_idx': None}

                    if batch_idx % 50 == 0:
                        logger.info(f'Evaluated {batch_idx * batch_size} / {len(data_loader) * batch_size}')

                # Cleanup
                del x, y, xc, yc, lossd
                if 'gt_boxes_tensor' in locals():
                    del gt_boxes_tensor
                if 'pred_box_tensor' in locals():
                    del pred_box_tensor
                if 'adjusted_pred_boxes_tensor' in locals():
                    del adjusted_pred_boxes_tensor
                torch.cuda.empty_cache()
                gc.collect()

        # Compute final metrics
        if total_samples > 0:
            results['loss'] = results['loss'] / total_samples
            results['iou_success_rate'] = results['correct'] / total_samples
            for th in giou_thresholds:
                tp = results['giou_results'][th]['TP']
                fp = results['giou_results'][th]['FP']
                success_rate = len(results['giou_results'][th]['image_success']) / total_samples
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                results['giou_results'][th] = {
                    'AP': precision, 'Precision': precision, 'Success Rate': success_rate, 'TP': tp, 'FP': fp
                }
                adjusted_tp = results['adjusted_giou_results'][th]['TP']
                adjusted_fp = results['adjusted_giou_results'][th]['FP']
                adjusted_success_rate = len(results['adjusted_giou_results'][th]['image_success']) / total_samples
                adjusted_precision = adjusted_tp / (adjusted_tp + adjusted_fp) if (adjusted_tp + adjusted_fp) > 0 else 0
                results['adjusted_giou_results'][th] = {
                    'AP': adjusted_precision, 'Precision': adjusted_precision, 'Success Rate': adjusted_success_rate,
                    'TP': adjusted_tp, 'FP': adjusted_fp
                }

            # Log results
            logger.info(f"{split_name.capitalize()} Set Results:")
            logger.info(f"Total samples: {total_samples}")
            logger.info(f"Correct predictions (IoU): {results['correct']}")
            logger.info(f"Failed predictions (IoU): {results['failed']}")
            logger.info(f"Average Loss: {results['loss']:.4f}")
            logger.info(f"IoU Success Rate: {results['iou_success_rate']:.4f}")
            for th in giou_thresholds:
                logger.info(f"At GIoU={th}: AP={results['giou_results'][th]['AP']:.4f}, "
                            f"Success Rate={results['giou_results'][th]['Success Rate']:.4f}, "
                            f"TP={results['giou_results'][th]['TP']}, FP={results['giou_results'][th]['FP']}")
                logger.info(f"Adjusted - At GIoU={th}: AP={results['adjusted_giou_results'][th]['AP']:.4f}, "
                            f"Success Rate={results['adjusted_giou_results'][th]['Success Rate']:.4f}, "
                            f"TP={results['adjusted_giou_results'][th]['TP']}, FP={results['adjusted_giou_results'][th]['FP']}")

            # Compute disagreement cases
            results['disagreements']['iou_pass_giou_fail'] = [
                img_id for img_id in vis_data.keys()
                if iou_results[img_id]['success'] and not giou_results[img_id]['is_tp']
            ]
            results['disagreements']['giou_pass_iou_fail'] = [
                img_id for img_id in vis_data.keys()
                if not iou_results[img_id]['success'] and giou_results[img_id]['is_tp']
            ]
            results['disagreements']['iou_pass_adjusted_giou_fail'] = [
                img_id for img_id in vis_data.keys()
                if iou_results[img_id]['success'] and not adjusted_giou_results[img_id]['is_tp']
            ]
            results['disagreements']['iou_fail_adjusted_giou_pass'] = [
                img_id for img_id in vis_data.keys()
                if not iou_results[img_id]['success'] and adjusted_giou_results[img_id]['is_tp']
            ]

            for case_type, case_ids in results['disagreements'].items():
                logger.info(f"{case_type}: {len(case_ids)} cases: {case_ids}")
                if visualize:
                    disagreement_dir = os.path.join(viz_dir, case_type)
                    os.makedirs(disagreement_dir, exist_ok=True)
                    for img_id in case_ids:
                        src = os.path.join(viz_save_dir, f"comparison_{img_id}.png")
                        dst = os.path.join(disagreement_dir, f"comparison_{img_id}.png")
                        if os.path.exists(src):
                            shutil.copy(src, dst)

            # Visualize if enabled
            if visualize and vis_data:
                visualize_grasps(vis_data, giou_results, iou_results, adjusted_giou_results, adjusted_predictions,
                                 viz_save_dir, data_loader.dataset.dataset.__class__.__name__)

        else:
            logger.warning(f"No samples evaluated in {split_name} set.")

        # Cleanup
        vis_data.clear()
        iou_results.clear()
        giou_results.clear()
        adjusted_giou_results.clear()
        adjusted_predictions.clear()
        all_ground_truths.clear()
        all_predictions.clear()
        gc.collect()

    except Exception as e:
        logger.error(f"Error during {split_name} evaluation: {str(e)}", exc_info=True)
        results['iou_success_rate'] = 0.0
        results['loss'] = float('inf')

    return results


def objective(trial: Trial, train_dataset, val_dataset, args, study_name, device):
    # Optuna objective function for hyperparameter optimization with logging.
    logger.info(f"--- Starting Trial {trial.number} for study '{study_name}' ---")

    # --- Initialize Logging ---
    run_name = f"trial_{trial.number}_{args.model}"
    tb_log_dir = os.path.join("logs", "tensorboard", study_name, run_name)
    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)

    wandb.init(
        project="ensemble_learning", 
        entity='vkapoor-wpi', 
        group=study_name,
        name=run_name,
        config=trial.params, 
        reinit=True, 
        job_type="train",
        # dir=os.path.join("logs", "wandb") # Optional: Set local wandb log directory
    )

    try:
        # Suggest hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True) 
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32]) 
        # batch_size = trial.suggest_int("batch_size", 8, 32, step=8)
        epochs = trial.suggest_int("epochs", 15, 35, step=5)

        # Store hyperparams for logging & saving model name
        hyperparams = {
            "learning_rate" : learning_rate,
            "batch_size" : batch_size,
            "epochs" : epochs,
            "model": args.model,
            "net_type": args.net_type,
            "trial_number": trial.number
        }
        # --- Log Hyperparameters ---
        writer.add_hparams(
            {k: v for k, v in hyperparams.items() if k not in ['model', 'net_type', 'trial_number']}, # Log only numeric/categorical hparams here
            {'hparam/dummy_metric': 0} # TensorBoard requires a metric dict with add_hparams
        )
        wandb.config.update(hyperparams) # wandb already got them via init, but update ensures all are there
        # --- End Log Hyperparameters ---

        # Create data loaders
        # Ensure subset indices are accessing the *original* dataset for get_grasps
        if isinstance(train_dataset, Subset):
            original_train_dataset = train_dataset.dataset
        else:
            original_train_dataset = train_dataset # Should not happen with current setup but good practice

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=16, pin_memory=True) # Added workers/pin_memory
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4, pin_memory=True) 

        logger.info(f"Trial {trial.number} parameters: {hyperparams}")

        # Initialize model (using locals() or a dict for cleaner selection)
        model_map = {
            'FGENN': FGENN, 'FGWENN': FGWENN, 'UNetENN': UNetENN,
            'GRCNN': GenerativeResnet, 'GPNN': GatedPixelCNN, 'GGCNN': GGCNN,
            'HiFormer': HiFormer, 'UNet_3Plus': UNet_3Plus, 'TransUnet': Trans_Vit,
            'UNet_STA_Mamba': UNet_STA_Mamba, 'UNet_STA': UNet_STA, 'VMUnet': VMUNet
        }
        model_class = model_map.get(args.model)

        if not model_class:
             raise ValueError(f"Unrecognized model {args.model}")


        # Initialize model
        if args.model == 'FGENN':
            network = FGENN(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == 'FGWENN':
            network = FGWENN(4, (train_loader.dataset.dataset[0][0].shape[0] - 4) // 3)
        elif args.model == 'UNetENN':
            network = UNetENN(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == 'GRCNN':
            shape = train_loader.dataset.dataset[0][0].shape
            network = GenerativeResnet(shape[0], (shape[1], shape[2]))
        elif args.model == 'GPNN':
            shape = train_loader.dataset.dataset[0][0].shape
            network = GatedPixelCNN(in_channels=shape[0])
        elif args.model == 'GGCNN':
            network = GGCNN(input_channels=1) # Depth: input_channels=1   RGB: input_channels=3 
        elif args.model == "HiFormer":
            shape = train_loader.dataset.dataset[0][0].shape
            print(f"HiFormer input shape: {shape}")
            # network = HiFormer(shape[1], shape[0])
            network = HiFormer(in_chans=shape[0]) # dont change the img_size, we account for it in the InConv()
        elif args.model == 'UNet_3Plus':
            shape = train_loader.dataset.dataset[0][0].shape
            network = UNet_3Plus(in_channels=shape[0])
        elif args.model == 'TransUnet':
            config_vit = CONFIGS['R50-ViT-B_16']
            config_vit.n_classes = 64
            config_vit.n_skip = 3
            config_vit.patches.grid = (14, 14)  # refer to the patches.grid in transUnet trainer
            shape = train_loader.dataset.dataset[0][0].shape
            network = Trans_Vit(config=config_vit, in_channels=shape[0])
        elif args.model == "UNet_STA_Mamba":
            network = UNet_STA_Mamba(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == "UNet_STA":
            network = UNet_STA(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == "VMUnet":
            network = VMUNet(input_channels=train_loader.dataset.dataset[0][0].shape[0])
        else:
            raise ValueError(f"Unrecognized model {args.model}")

        logger.info(f"Initialized model: {type(network).__name__}")

        if torch.cuda.device_count() > 1:
            logger.info(f"Using {torch.cuda.device_count()} GPUs!")
            network = nn.DataParallel(network)
        network = network.to(device)

        optimizer = optim.AdamW(network.parameters(), lr=learning_rate)
        best_iou = -1.0 # Initialize to a value lower than possible IOU
        best_model_path = None

        # Track losses for plotting per trial
        # No need for separate lists if logging per epoch
        # total_loss, p_losses, width_losses, sin_losses, cos_losses, val_ious, val_losses = [], [], [], [], [], [], []

        for epoch in range(epochs):
            epoch_start_time = time.time()
            # Training
            network.train()
            # Pass device to train function
            train_results = train(epoch, network, train_loader, optimizer, device)
            train_loss = train_results['loss']
            train_losses_detailed = train_results['losses'] # Contains p_loss, width_loss etc.

            # Validation
            val_results = evaluate(network, val_loader, "validation", out_dir=args.out_dir, visualize=False, device=device)
            val_iou = val_results['iou_success_rate']
            val_loss = val_results['loss']
            train_iou = train_results['iou_success_rate']
            train_loss = train_results['loss']
            epoch_duration = time.time() - epoch_start_time

            # Log metrics
            log_data = {
                'Epoch': epoch,
                'Train/Loss': train_loss,
                'Train/IOU': train_iou,
                'Validation/Loss': val_loss,
                'Validation/IOU': val_iou,
                'Epoch Time (s)': epoch_duration,
                'Learning Rate': optimizer.param_groups[0]['lr'],
            }
            # Detailed training losses
            for loss_name, loss_val in train_results['losses'].items():
                log_data[f'Train/{loss_name}'] = loss_val
            # GIoU and Adjusted GIoU for validation
            for th in val_results['giou_results']:
                log_data[f'Validation/GIoU_{th}_AP'] = val_results['giou_results'][th]['AP']
                log_data[f'Validation/GIoU_{th}_SuccessRate'] = val_results['giou_results'][th]['Success Rate']
                log_data[f'Validation/Adjusted_GIoU_{th}_AP'] = val_results['adjusted_giou_results'][th]['AP']
                log_data[f'Validation/Adjusted_GIoU_{th}_SuccessRate'] = val_results['adjusted_giou_results'][th]['Success Rate']
            # GIoU and Adjusted GIoU for training
            for th in train_results['giou_results']:
                log_data[f'Train/GIoU_{th}_AP'] = train_results['giou_results'][th]['AP']
                log_data[f'Train/GIoU_{th}_SuccessRate'] = train_results['giou_results'][th]['Success Rate']
                log_data[f'Train/Adjusted_GIoU_{th}_AP'] = train_results['adjusted_giou_results'][th]['AP']
                log_data[f'Train/Adjusted_GIoU_{th}_SuccessRate'] = train_results['adjusted_giou_results'][th]['Success Rate']
            # Optionally log disagreement counts
            for case_type, case_ids in val_results['disagreements'].items():
                log_data[f'Validation/{case_type}_Count'] = len(case_ids)

            wandb.log(log_data, step=epoch)

            # TensorBoard logging
            writer.add_scalar('Loss/Train', train_loss, epoch)
            writer.add_scalar('Loss/Validation', val_loss, epoch)
            writer.add_scalar('IOU/Train', train_iou, epoch)
            writer.add_scalar('IOU/Validation', val_iou, epoch)
            writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)
            for loss_name, loss_val in train_results['losses'].items():
                writer.add_scalar(f'Loss/Train_{loss_name}', loss_val, epoch)
            for th in val_results['giou_results']:
                writer.add_scalar(f'GIoU_{th}/AP', val_results['giou_results'][th]['AP'], epoch)
                writer.add_scalar(f'GIoU_{th}/SuccessRate', val_results['giou_results'][th]['Success Rate'], epoch)
                writer.add_scalar(f'Adjusted_GIoU_{th}/AP', val_results['adjusted_giou_results'][th]['AP'], epoch)
                writer.add_scalar(f'Adjusted_GIoU_{th}/SuccessRate', val_results['adjusted_giou_results'][th]['Success Rate'], epoch)
            for th in train_results['giou_results']:
                writer.add_scalar(f'Train_GIoU_{th}/AP', train_results['giou_results'][th]['AP'], epoch)
                writer.add_scalar(f'Train_GIoU_{th}/SuccessRate', train_results['giou_results'][th]['Success Rate'], epoch)
                writer.add_scalar(f'Train_Adjusted_GIoU_{th}/AP', train_results['adjusted_giou_results'][th]['AP'], epoch)
                writer.add_scalar(f'Train_Adjusted_GIoU_{th}/SuccessRate', train_results['adjusted_giou_results'][th]['Success Rate'], epoch)
            # Optionally log disagreement counts
            for case_type, case_ids in val_results['disagreements'].items():
                writer.add_scalar(f'Disagreements/{case_type}_Count', len(case_ids), epoch)
            # --- End Log Metrics ---

            # Save best model based on validation IOU
            if val_iou > best_iou:
                best_iou = val_iou
                if not os.path.exists(args.out_dir):
                    os.makedirs(args.out_dir)
                lr_str = f"{learning_rate:.1e}".replace('.', 'p')
                model_filename = f'trial_{trial.number}_epoch_{epoch:02d}_iou_{val_iou:.4f}_lr_{lr_str}_bs_{batch_size}.pth'
                best_model_path = os.path.join(args.out_dir, model_filename)
                model_to_save = network.module if isinstance(network, nn.DataParallel) else network
                torch.save(model_to_save, best_model_path)
                logger.info(f"Epoch {epoch}: New best model saved with IOU: {val_iou:.4f} to {best_model_path}")

                # Update wandb summary
                wandb.summary['best_val_iou'] = best_iou
                wandb.summary['best_val_loss'] = val_loss
                wandb.summary['best_model_path'] = best_model_path
                for th in val_results['giou_results']:
                    wandb.summary[f'best_val_giou_{th}_AP'] = val_results['giou_results'][th]['AP']
                    wandb.summary[f'best_val_giou_{th}_SuccessRate'] = val_results['giou_results'][th]['Success Rate']
                    wandb.summary[f'best_val_adjusted_giou_{th}_AP'] = val_results['adjusted_giou_results'][th]['AP']
                    wandb.summary[f'best_val_adjusted_giou_{th}_SuccessRate'] = val_results['adjusted_giou_results'][th]['Success Rate']

                # --- Wandb: Save best model artifact (optional but recommended) ---
                # artifact = wandb.Artifact(f'{study_name}-best_model-trial_{trial.number}', type='model')
                # artifact.add_file(best_model_path)
                # wandb.log_artifact(artifact, aliases=['best', f'trial_{trial.number}'])
                # --- End Wandb Save ---

            # Optuna Pruning / Reporting
            trial.report(val_iou, epoch)
            # if trial.should_prune():
            #     logger.warning(f"Trial {trial.number} pruned at epoch {epoch}.")
            #     wandb.summary['state'] = 'pruned'
            #     wandb.summary['pruned_epoch'] = epoch
            #     raise optuna.exceptions.TrialPruned()

        # Trial finished successfully (no pruning)
        logger.info(f"Trial {trial.number} finished. Best Val IOU: {best_iou:.4f}")

        # Save final loss plot for this trial (optional, as logs are in wandb/tb)
        # Consider removing if relying solely on wandb/tb plots
        # save_loss_and_iou_histogram_plot(...) # Needs updated lists if kept

        # --- Log final trial results ---
        writer.add_hparams(
            {k: v for k, v in hyperparams.items() if k not in ['model', 'net_type', 'trial_number']},
            {'hparam/best_val_iou': best_iou, 'hparam/final_val_loss': val_loss} # Log final metrics with hparams
        )
        wandb.summary['best_val_iou'] = best_iou
        wandb.summary['final_val_loss'] = val_loss # Log last epoch's val loss
        wandb.summary['final_train_loss'] = train_loss # Log last epoch's train loss
        wandb.summary['state'] = 'completed'
        if best_model_path:
            wandb.summary['best_model_path'] = best_model_path
        # --- End Log final trial results ---

        # Return best IOU achieved in this trial for Optuna study optimization
        # Also return path and hyperparams for potential later use (like testing best overall model)
        return best_iou #, best_model_path, hyperparams

    # except optuna.exceptions.TrialPruned as e:
    #     # Ensure this exception is re-raised so Optuna handles pruning correctly
    #     raise e
    except Exception as e:
        logger.error(f"Error during trial {trial.number} execution: {str(e)}", exc_info=True)
        # --- Log Error ---
        wandb.summary['state'] = 'failed'
        wandb.summary['error_message'] = str(e)
        # --- End Log Error ---
        # Optuna needs a value even on failure, return a very bad one
        return -1.0, None, hyperparams # Or raise the exception if Optuna handles it
    finally:
        # --- Finalize Logging ---
        logger.info(f"--- Finalizing Trial {trial.number} ---")
        writer.close()
        wandb.finish()
        # --- End Finalize Logging ---

def train(epoch, net, train_data, optimizer, device, batches_per_epoch=None):
    # Training function for a single epoch.
    results = {
        'loss': 0,
        'losses': {},
        'iou_success_rate': 0.0,
        'correct': 0,
        'failed': 0,
        'total_samples': 0,
        'giou_results': {0.25: {'TP': 0, 'FP': 0, 'image_success': set()}},  # Add GIoU results
        'adjusted_giou_results': {0.25: {'TP': 0, 'FP': 0, 'image_success': set()}}  # Add adjusted GIoU results
    }
    net.train()
    batch_idx = 0
    total_loss_accum = 0.0
    detailed_losses_accum = {}
    correct = 0
    failed = 0
    total_samples = 0
    giou_thresholds = [0.25]

    max_batches = batches_per_epoch if batches_per_epoch else len(train_data)

    start_time = time.time()
    for batch_id, (x, y, didx, _, _) in enumerate(train_data):
        if batches_per_epoch and batch_idx >= batches_per_epoch:
            break

        xc = x.to(device, non_blocking=True)
        yc = [yy.to(device, non_blocking=True) for yy in y]

        optimizer.zero_grad()

        if isinstance(net, nn.DataParallel):
            lossd = net.module.compute_loss(xc, yc)
        else:
            lossd = net.compute_loss(xc, yc)

        loss = lossd['loss']

        if not torch.isfinite(loss):
            logger.error(f"Epoch {epoch}, Batch {batch_id}: Non-finite loss detected: {loss.item()}. Skipping backward pass.")
            continue

        loss.backward()
        optimizer.step()

        current_loss = loss.item()
        total_loss_accum += current_loss

        for ln, l in lossd['losses'].items():
            loss_item = l.item()
            if ln not in detailed_losses_accum:
                detailed_losses_accum[ln] = 0.0
            detailed_losses_accum[ln] += loss_item

        # Process predictions for IoU and GIoU
        q_img, ang_img, width_img = post_process_output(
            lossd['pred']['pos'], lossd['pred']['cos'],
            lossd['pred']['sin'], lossd['pred']['width']
        )
        batch_size = x.shape[0]
        for i in range(batch_size):
            img_id = didx[i].item()
            total_samples += 1

            # IoU Evaluation
            s, iou_matching_pairs = evaluation.calculate_iou_match2(
                q_img[i], ang_img[i], train_data.dataset.dataset.get_grasps(img_id),
                no_grasps=1, iou=0.25
            )
            if s:
                correct += 1
            else:
                failed += 1

            # GIoU Evaluation
            gs = grasp.detect_grasps(q_img[i], ang_img[i], width_img=width_img[i], no_grasps=1)
            if not gs:
                for th in giou_thresholds:
                    results['giou_results'][th]['FP'] += 1
                    results['adjusted_giou_results'][th]['FP'] += 1
                continue

            g = gs[0]
            grasp_points_xy = g.as_gr.points[:, [1, 0]]
            pred_box = convert_to_oriented_bbox(grasp_points_xy)

            ground_truth = train_data.dataset.dataset.get_grasps(img_id)
            gt_points_list = ground_truth if isinstance(ground_truth, list) else ground_truth.grasp_arr
            gt_boxes = [convert_to_oriented_bbox(gt_grasp.points()[:, [1, 0]]) for gt_grasp in gt_points_list if len(gt_grasp.points()) > 0]

            if gt_boxes:
                gt_boxes_tensor = torch.tensor(gt_boxes, dtype=torch.float32).to(device)
                pred_box_tensor = torch.tensor([pred_box], dtype=torch.float32).to(device)
                giou_scores = box_ops.generalized_box_iou(
                    box_ops.box_center_to_corners(gt_boxes_tensor),
                    box_ops.box_center_to_corners(pred_box_tensor)
                )[:, 0]
                max_giou = giou_scores.max().item()
                max_gt_idx = giou_scores.argmax().item()
                best_gt_box = gt_boxes[max_gt_idx]

                ensemble_results = ensemble_evaluation(best_gt_box, pred_box)
                pred_area = pred_box[2] * pred_box[3]
                gt_area = best_gt_box[2] * best_gt_box[3]
                area_diff_ratio = abs(pred_area - gt_area) / gt_area if gt_area > 0 else 0
                was_adjusted = area_diff_ratio > 0.2

                adjusted_pred_box = adjust_predicted_grasp(pred_box, best_gt_box) if was_adjusted else pred_box
                adjusted_pred_boxes_tensor = torch.tensor([adjusted_pred_box], dtype=torch.float32).to(device)
                adjusted_giou_scores = box_ops.generalized_box_iou(
                    box_ops.box_center_to_corners(gt_boxes_tensor),
                    box_ops.box_center_to_corners(adjusted_pred_boxes_tensor)
                )[:, 0]
                adjusted_max_giou = adjusted_giou_scores.max().item()

                adjusted_ensemble_results = ensemble_evaluation(best_gt_box, adjusted_pred_box)

                for th in giou_thresholds:
                    is_tp = (max_giou >= th) and ensemble_results['is_success']
                    adjusted_is_tp = (adjusted_max_giou >= th) and adjusted_ensemble_results['is_success']
                    if is_tp:
                        results['giou_results'][th]['TP'] += 1
                        results['giou_results'][th]['image_success'].add(img_id)
                    else:
                        results['giou_results'][th]['FP'] += 1
                    if adjusted_is_tp:
                        results['adjusted_giou_results'][th]['TP'] += 1
                        results['adjusted_giou_results'][th]['image_success'].add(img_id)
                    else:
                        results['adjusted_giou_results'][th]['FP'] += 1
            else:
                for th in giou_thresholds:
                    results['giou_results'][th]['FP'] += 1
                    results['adjusted_giou_results'][th]['FP'] += 1

        batch_idx += 1

        if batch_id % 50 == 0:
            logger.info(f'Epoch: {epoch}, Batch: {batch_id}/{max_batches}, Loss: {current_loss:.6f}, '
                       f'Correct (IoU): {correct}, Failed (IoU): {failed}, '
                       f'IoU Success Rate: {correct / total_samples if total_samples > 0 else 0:.4f}')

    end_time = time.time()
    logger.info(f"Epoch {epoch} Training Phase Duration: {end_time - start_time:.2f}s")

    if batch_idx > 0:
        results['loss'] = total_loss_accum / batch_idx
        for ln in detailed_losses_accum:
            results['losses'][ln] = detailed_losses_accum[ln] / batch_idx
        results['iou_success_rate'] = correct / total_samples if total_samples > 0 else 0.0
        results['correct'] = correct
        results['failed'] = failed
        results['total_samples'] = total_samples

        # Compute final GIoU metrics
        for th in giou_thresholds:
            tp = results['giou_results'][th]['TP']
            fp = results['giou_results'][th]['FP']
            success_rate = len(results['giou_results'][th]['image_success']) / total_samples if total_samples > 0 else 0.0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            results['giou_results'][th] = {
                'AP': precision, 'Precision': precision, 'Success Rate': success_rate, 'TP': tp, 'FP': fp
            }
            adjusted_tp = results['adjusted_giou_results'][th]['TP']
            adjusted_fp = results['adjusted_giou_results'][th]['FP']
            adjusted_success_rate = len(results['adjusted_giou_results'][th]['image_success']) / total_samples if total_samples > 0 else 0.0
            adjusted_precision = adjusted_tp / (adjusted_tp + adjusted_fp) if (adjusted_tp + adjusted_fp) > 0 else 0.0
            results['adjusted_giou_results'][th] = {
                'AP': adjusted_precision, 'Precision': adjusted_precision, 'Success Rate': adjusted_success_rate,
                'TP': adjusted_tp, 'FP': adjusted_fp
            }
    else:
        logger.warning(f"Epoch {epoch}: No batches were successfully processed in training.")
        results['loss'] = 0.0
        results['iou_success_rate'] = 0.0
        for th in giou_thresholds:
            results['giou_results'][th] = {'AP': 0.0, 'Precision': 0.0, 'Success Rate': 0.0, 'TP': 0, 'FP': 0}
            results['adjusted_giou_results'][th] = {'AP': 0.0, 'Precision': 0.0, 'Success Rate': 0.0, 'TP': 0, 'FP': 0}

    logger.info(f"Epoch {epoch} Training Results: Loss: {results['loss']:.4f}, "
                f"Correct (IoU): {correct}, Failed (IoU): {failed}, "
                f"IoU Success Rate: {results['iou_success_rate']:.4f}")
    for th in giou_thresholds:
        logger.info(f"Train - At GIoU={th}: AP={results['giou_results'][th]['AP']:.4f}, "
                    f"Success Rate={results['giou_results'][th]['Success Rate']:.4f}, "
                    f"TP={results['giou_results'][th]['TP']}, FP={results['giou_results'][th]['FP']}")
        logger.info(f"Train Adjusted - At GIoU={th}: AP={results['adjusted_giou_results'][th]['AP']:.4f}, "
                    f"Success Rate={results['adjusted_giou_results'][th]['Success Rate']:.4f}, "
                    f"TP={results['adjusted_giou_results'][th]['TP']}, FP={results['adjusted_giou_results'][th]['FP']}")

    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Grasping Models with Optuna and Logging")
    parser.add_argument('--out-dir', type=str, default='./trained_models', help='Output directory for trained models')
    parser.add_argument('--dataset-path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--model', type=str, default='HiFormer', help='Model architecture name')
    parser.add_argument('--n-trials', type=int, default=20, help='Number of Optuna trials')
    parser.add_argument('--net-type', type=str, default='ensemble', choices=['ensemble', 'expert'], help='Type of network (ensemble/expert)')
    parser.add_argument('--visualize', action='store_true', help='Enable visualization of evaluation results')
    # Add dataset start/end if needed by ExpertOutDataset
    # parser.add_argument('--start', type=float, default=0.0, help='Start fraction of dataset')
    # parser.add_argument('--end', type=float, default=1.0, help='End fraction of dataset')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for data splitting')
    args = parser.parse_args()

    curr_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(args, curr_time) # Setup logging first

    # Make output directory if it doesn't exist
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Running on device: {device}')
    logger.info(f'Using Model: {args.model}')
    logger.info(f'Network Type: {args.net_type}')
    logger.info(f'Number of Optuna Trials: {args.n_trials}')
    logger.info(f'Output Directory: {args.out_dir}')
    logger.info(f'Dataset Path: {args.dataset_path}')

    # Load the full dataset
    logger.info("Loading dataset...")
    try:
        # Adjust dataset loading based on net_type logic
        if args.net_type == 'ensemble':
             # Assuming ExpertOutDataset default loads all experts for ensemble input
             full_dataset = ExpertOutDataset(args.dataset_path) # Add start/end if needed
        elif args.net_type == 'expert':
             # Assuming ExpertOutDataset with empty list loads only base data for expert training
            #  full_dataset = ExpertOutDataset(args.dataset_path, experts=[]) # Add start/end if needed
            full_dataset = JacquardDataset(args.dataset_path) 
        else:
            # This case should not be reached due to choices in argparse
            logger.error(f"Invalid network type '{args.net_type}'. Exiting.")
            sys.exit(1)
        logger.info(f"Dataset loaded successfully. Total samples: {len(full_dataset)}")
        try:
            sample_x, _, _, _, _ = full_dataset[0]  # Get the first sample
            logger.info(f"Dataset input tensor shape: {sample_x.shape}")
            logger.info(f"Number of input channels: {sample_x.shape[0]}")
        except Exception as e:
            logger.error(f"Failed to access sample from dataset: {e}", exc_info=True)
            sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to load dataset from {args.dataset_path}: {e}", exc_info=True)
        sys.exit(1)


    # Create 80-10-10 splits
    logger.info("Creating data splits...")
    train_indices, val_indices, test_indices = create_data_splits(full_dataset, 0.8, 0.1, 0.1, seed=args.seed)

    # Create dataset subsets
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)
    logger.info(f"Dataset splits created: Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Create and run Optuna study
    # Use model name and timestamp for a unique study name
    study_name = f"{args.model}_{args.net_type}_{curr_time}"
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize"
    )

    logger.info(f"Starting Optuna study: {study_name} for {args.n_trials} trials...")

    # Keep track of the best trial results across the whole study
    overall_best_iou = -1.0
    overall_best_model_path = None
    overall_best_hyperparams = None
    overall_best_trial_number = -1

    # Wrap the objective call to pass necessary arguments
    objective_func = lambda trial: objective(trial, train_dataset, val_dataset, args, study_name, device)

    try:
        study.optimize(objective_func, n_trials=args.n_trials, timeout=None) # Set timeout in seconds if needed

        # After study completion, retrieve best trial results from Optuna study object
        if study.best_trial:
            overall_best_trial_number = study.best_trial.number
            overall_best_iou = study.best_trial.value # This is the value returned by objective (best_iou)
            overall_best_hyperparams = study.best_trial.params # Optuna stores the suggested params

            # Finding the corresponding model path requires linking trial results back.
            # We need the `user_attrs` or similar if we stored the path there,
            # or retrieve it from the logging messages / file system if named consistently.
            # Let's try to reconstruct the best model path based on the best trial's info
            # This assumes the naming convention in `objective` is consistent.
            best_lr_str = f"{overall_best_hyperparams['learning_rate']:.1e}".replace('.', 'p')
            best_bs = overall_best_hyperparams['batch_size']
            # We don't know the exact epoch it was saved, but can search based on trial number pattern
            potential_path_pattern = os.path.join(args.out_dir, f'trial_{overall_best_trial_number}_epoch_*_iou_{overall_best_iou:.4f}_lr_{best_lr_str}_bs_{best_bs}.pth')

            import glob
            matching_files = glob.glob(potential_path_pattern)
            if matching_files:
                # Sort by epoch number (extracted from filename) if multiple matches, take the latest epoch
                def get_epoch_from_path(path):
                    try:
                        return int(path.split('_epoch_')[1].split('_')[0])
                    except: return -1
                matching_files.sort(key=get_epoch_from_path, reverse=True)
                overall_best_model_path = matching_files[0] # Take the one with highest epoch if multiple matches
                logger.info(f"Found potential best model path via pattern: {overall_best_model_path}")
            else:
                logger.warning(f"Could not automatically find the best model path for trial {overall_best_trial_number} using pattern: {potential_path_pattern}. Manual check needed.")
                # As a fallback, maybe log the path during the trial using trial.set_user_attr("best_model_path", best_model_path)
                # Then retrieve it: overall_best_model_path = study.best_trial.user_attrs.get("best_model_path")


            logger.info("\n--- Optuna Study Finished ---")
            logger.info(f"Best Trial Number: {overall_best_trial_number}")
            logger.info(f"Best Validation IOU: {overall_best_iou:.4f}")
            logger.info(f"Best Hyperparameters: {overall_best_hyperparams}")
            logger.info(f"Best Model Path (estimated): {overall_best_model_path}")

             # --- Log overall best results to WandB ---
            # Create a final summary run or add to the last run? Easier to just log to console/file here.
            # You could potentially create a final wandb run summarizing the study.
             # --- End log overall results ---

        else:
            logger.warning("Optuna study finished, but no best trial was found (possibly no trials completed successfully).")

    except Exception as e:
        logger.error(f"An error occurred during the Optuna study: {e}", exc_info=True)


    # --- Final Evaluation on Test Set using the Overall Best Model ---
    if overall_best_model_path and os.path.exists(overall_best_model_path) and overall_best_hyperparams:
        logger.info("\n--- Evaluating Best Model from Study on Test Set ---")
        try:
            # Load best model
            # Ensure map_location handles CPU vs GPU loading if necessary
            best_model = torch.load(overall_best_model_path, map_location=device)
            # If state_dict was saved:
            # model_class = ... # Re-instantiate model using best hyperparams if needed
            # best_model = model_class(...)
            # best_model.load_state_dict(torch.load(overall_best_model_path, map_location=device))

            if isinstance(best_model, nn.Module): # Check if it's a model object
                if torch.cuda.device_count() > 1 and not isinstance(best_model, nn.DataParallel):
                    logger.info("Applying DataParallel to the loaded best model for evaluation.")
                    best_model = nn.DataParallel(best_model)
                best_model = best_model.to(device)

                # Create test loader (use best batch size? typically 1 for evaluation consistency)
                test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
                logger.info(f"Test loader created with Batch Size: 4")

                # Evaluate on test set
                test_results = evaluate(best_model, test_loader, "test")
                final_iou = test_results['iou']
                final_test_loss = test_results['loss']

                logger.info(f"\nFinal Test Set Results:")
                logger.info(f"  IOU: {final_iou:.4f}")
                logger.info(f"  Loss: {final_test_loss:.4f}")
                logger.info(f"  Correct: {test_results['correct']}")
                logger.info(f"  Failed: {test_results['failed']}")

                # --- Log Test Results (Optional: Could log to a final wandb summary run) ---
                # E.g., wandb.init(project=..., name=f"{study_name}-final-test", ...)
                # wandb.log({"Test/IOU": final_iou, "Test/Loss": final_test_loss})
                # wandb.finish()
                # --- End Log Test ---

            else:
                logger.error("Loaded best model path does not contain a valid PyTorch module.")

        except Exception as e:
            logger.error(f"Failed to load or evaluate the best model from {overall_best_model_path}: {e}", exc_info=True)
    else:
        logger.warning("\nSkipping final test set evaluation: No best model path found or best model file doesn't exist.")

    logger.info("--- Script Finished ---")"""



###EVAL FROM EVAL EXPERT BATCH PROCESSING######
# def eval_expert(expert_net, dataloader, out_dir, prefix, expert_name, dataset_name, viz_flag):
#     expert_net.eval()
#     correct = 0
#     wrong = 0
#     all_ground_truths = []
#     all_predictions = []
#     iou_results = {}
#     giou_results = {}
#     adjusted_giou_results = {}
#     adjusted_predictions = []
#     vis_data = {}
#     cur_item = 0
#     visualize = viz_flag
#     giou_thresholds = [0.25]
#     results = {th: {'TP': 0, 'FP': 0, 'image_success': set()} for th in giou_thresholds}
#     adjusted_results = {th: {'TP': 0, 'FP': 0, 'image_success': set()} for th in giou_thresholds}

#     with torch.no_grad():
#         for batch_idx, (x, y, idx, _, _) in enumerate(tqdm(dataloader, desc="Processing batches")):
#             # logger.info(f'Processing batch {batch_idx} / {len(dataloader)}')
#             xc = x.to(device, non_blocking=True)
#             yc = [yi.to(device, non_blocking=True) for yi in y]
#             lossd = expert_net.compute_loss(xc, yc)
#             q_img, ang_img, width_img = post_process_output(
#                 lossd['pred']['pos'], lossd['pred']['cos'],
#                 lossd['pred']['sin'], lossd['pred']['width']
#             )   
#             if (q_img.shape[0] != 4 or ang_img.shape[0] != 4 or width_img.shape[0] != 4):
#                 logger.info(f"Batch size at {batch_idx} mismatch: {q_img.shape[0]}, {ang_img.shape[0]}, {width_img.shape[0]}")
#             batch_size = x.shape[0]
            
#             for i in range(batch_size):
#                 target_dir = os.path.join(out_dir, str(cur_item))
#                 os.makedirs(target_dir, exist_ok=True)
#                 img_id = idx[i].item()
#                 cur_item += 1
                
#                 ground_truth = dataloader.dataset.get_by_id(img_id)
#                 gt_points_list = ground_truth if dataset_name in ["Combined", "Ensemble"] else ground_truth.grasp_arr
#                 gt_boxes = []
#                 for gt_grasp in gt_points_list:
#                     if len(gt_grasp.points()) == 0:
#                         continue
#                     gt_box = convert_to_oriented_bbox(gt_grasp.points()[:, [1, 0]])
#                     all_ground_truths.append({
#                         'image_id': img_id,
#                         'grasp': gt_box
#                     })
#                     gt_boxes.append(gt_box)
                
#                 if q_img[i].shape != (300, 300) or ang_img[i].shape != (300, 300) or width_img[i].shape != (300, 300):
#                     logger.info(f"Image {img_id} size mismatch: {q_img[i].shape}, {ang_img[i].shape}, {width_img[i].shape}")

#                 # target_dir = os.path.join(out_dir, str(cur_item))
#                 # os.makedirs(target_dir, exist_ok=True)
#                 # np.save(os.path.join(target_dir, f'{prefix}q.npy'), q_img[i])
#                 # np.save(os.path.join(target_dir, f'{prefix}a.npy'), ang_img[i])
#                 # np.save(os.path.join(target_dir, f'{prefix}w.npy'), width_img[i])
                
#                 rgb_img = x[i, :3].permute(1, 2, 0).cpu().numpy()
#                 if rgb_img.min() < 0:
#                     rgb_img = ((rgb_img + 1) * 127.5).astype(np.uint8)
#                 elif rgb_img.max() <= 1.0:
#                     rgb_img = (rgb_img * 255).astype(np.uint8)
#                 else:
#                     rgb_img = rgb_img.astype(np.uint8)
                
#                 gs = grasp.detect_grasps(q_img[i], ang_img[i], width_img=width_img[i], no_grasps=1)
#                 if not gs:
#                     logger.info(f"No grasps found for image {img_id}")
#                     wrong += 1
#                     iou_results[img_id] = {
#                         'success': False,
#                         'max_gt_idx': None,
#                         'max_iou_score': None
#                     }
#                     for th in giou_thresholds:
#                         results[th]['FP'] += 1
#                         adjusted_results[th]['FP'] += 1
#                         if th == 0.25:
#                             giou_results[img_id] = {
#                                 'is_tp': False,
#                                 'score': 0.0,
#                                 'max_gt_idx': None
#                             }
#                             adjusted_giou_results[img_id] = {
#                                 'is_tp': False,
#                                 'score': 0.0,
#                                 'max_gt_idx': None
#                             }
#                     continue
                
#                 g = gs[0]
#                 grasp_points_xy = g.as_gr.points[:, [1, 0]]
#                 pred_box = convert_to_oriented_bbox(grasp_points_xy)
#                 confidence = np.max(q_img[i])
#                 all_predictions.append({
#                     'confidence': confidence,
#                     'image_id': img_id,
#                     'grasp': pred_box
#                 })
#                 if visualize:
#                     vis_data[img_id] = {
#                         'img': rgb_img, #.copy()
#                         'gt': gt_points_list,
#                         'pred': g
#                     }
#                 else:
#                     vis_data[img_id] = {
#                         'gt': gt_points_list,
#                         'pred': g
#                     }
                

#                 # Calculate IoU
#                 s, iou_matching_pairs = evaluation.calculate_iou_match2(
#                     q_img[i], ang_img[i], dataloader.dataset.get_grasps(img_id),
#                     no_grasps=1, iou=0.25
#                 )
#                 if s:
#                     correct += 1
#                     max_iou_pair = max(iou_matching_pairs, key=lambda x: x['iou_score']) if iou_matching_pairs else None
#                     iou_results[img_id] = {
#                         'success': True,
#                         'max_gt_idx': max_iou_pair['gt_idx'] if max_iou_pair else None,
#                         'max_iou_score': max_iou_pair['iou_score'] if max_iou_pair else None
#                     }
#                 else:
#                     wrong += 1
#                     iou_results[img_id] = {
#                         'success': False,
#                         'max_gt_idx': None,
#                         'max_iou_score': None
#                     }
                
                
#                 # Calculate GIoU for this image
#                 if gt_boxes:
#                     gt_boxes_tensor = torch.tensor(gt_boxes, dtype=torch.float32).to(device)
#                     pred_box_tensor = torch.tensor([pred_box], dtype=torch.float32).to(device)
#                     giou_scores = box_ops.generalized_box_iou(
#                         box_ops.box_center_to_corners(gt_boxes_tensor),
#                         box_ops.box_center_to_corners(pred_box_tensor)
#                     )[:, 0]
#                     max_giou = giou_scores.max().item()
#                     max_gt_idx = giou_scores.argmax().item()
#                     best_gt_box = gt_boxes[max_gt_idx]
                    
#                     ensemble_results = ensemble_evaluation(best_gt_box, pred_box)
                    
#                     pred_area = pred_box[2] * pred_box[3]
#                     gt_area = best_gt_box[2] * best_gt_box[3]
#                     area_diff_ratio = abs(pred_area - gt_area) / gt_area if gt_area > 0 else 0
#                     was_adjusted = area_diff_ratio > 0.2
                    
#                     adjusted_pred_box = adjust_predicted_grasp(pred_box, best_gt_box) if was_adjusted else pred_box
#                     adjusted_pred_boxes_tensor = torch.tensor([adjusted_pred_box], dtype=torch.float32).to(device)
#                     adjusted_giou_scores = box_ops.generalized_box_iou(
#                         box_ops.box_center_to_corners(gt_boxes_tensor),
#                         box_ops.box_center_to_corners(adjusted_pred_boxes_tensor)
#                     )[:, 0]
#                     adjusted_max_giou = adjusted_giou_scores.max().item()
#                     adjusted_ensemble_results = ensemble_evaluation(best_gt_box, adjusted_pred_box)
                    
#                     for th in giou_thresholds:
#                         is_tp = (max_giou >= th) and ensemble_results['is_success']
#                         adjusted_is_tp = (adjusted_max_giou >= th) and adjusted_ensemble_results['is_success']
                        
#                         if th == 0.25:
#                             giou_results[img_id] = {
#                                 'is_tp': is_tp,
#                                 'score': max_giou,
#                                 'max_gt_idx': max_gt_idx,
#                                 'ensemble_results': ensemble_results
#                             }
#                             adjusted_giou_results[img_id] = {
#                                 'is_tp': adjusted_is_tp,
#                                 'score': adjusted_max_giou,
#                                 'max_gt_idx': max_gt_idx,
#                                 'ensemble_results': adjusted_ensemble_results
#                             }
                        
#                         if is_tp:
#                             results[th]['TP'] += 1
#                             results[th]['image_success'].add(img_id)
#                         else:
#                             results[th]['FP'] += 1
                        
#                         if adjusted_is_tp:
#                             adjusted_results[th]['TP'] += 1
#                             adjusted_results[th]['image_success'].add(img_id)
#                         else:
#                             adjusted_results[th]['FP'] += 1
                        
#                         if not any(pred['image_id'] == img_id for pred in adjusted_predictions):
#                             adjusted_predictions.append({
#                                 'confidence': confidence,
#                                 'image_id': img_id,
#                                 'grasp': adjusted_pred_box
#                             })
#                 else:
#                     for th in giou_thresholds:
#                         results[th]['FP'] += 1
#                         adjusted_results[th]['FP'] += 1
#                         if th == 0.25:
#                             giou_results[img_id] = {
#                                 'is_tp': False,
#                                 'score': 0.0,
#                                 'max_gt_idx': None
#                             }
#                             adjusted_giou_results[img_id] = {
#                                 'is_tp': False,
#                                 'score': 0.0,
#                                 'max_gt_idx': None
#                             }
                        
#                         del rgb_img, q_img, ang_img, width_img, g
#                         if 'gt_boxes' in locals():
#                             del gt_boxes
#                         torch.cuda.empty_cache()
#                         gc.collect()
            
#             del x, y, xc, yc, lossd
#             if 'gt_boxes_tensor' in locals():
#                 del gt_boxes_tensor
#             if 'pred_box_tensor' in locals():
#                 del pred_box_tensor
#             if 'adjusted_pred_boxes_tensor' in locals():
#                 del adjusted_pred_boxes_tensor
#             torch.cuda.empty_cache()
#             torch.cuda.synchronize()
#             gc.collect()
    
#     total_images = len(vis_data)
#     for th in giou_thresholds:
#         tp = results[th]['TP']
#         fp = results[th]['FP']
#         success_rate = len(results[th]['image_success']) / total_images if total_images > 0 else 0
#         precision = tp / (tp + fp) if (tp + fp) > 0 else 0
#         results[th] = {
#             'AP': precision,
#             'Precision': precision,
#             'Success Rate': success_rate,
#             'TP': tp,
#             'FP': fp
#         }
#         logger.info(f"At GIoU={th}: AP={precision:.4f}, Success Rate={success_rate:.4f}, TP={tp}, FP={fp}")
        
#         adjusted_tp = adjusted_results[th]['TP']
#         adjusted_fp = adjusted_results[th]['FP']
#         adjusted_success_rate = len(adjusted_results[th]['image_success']) / total_images if total_images > 0 else 0
#         adjusted_precision = adjusted_tp / (adjusted_tp + adjusted_fp) if (adjusted_tp + adjusted_fp) > 0 else 0
#         adjusted_results[th] = {
#             'AP': adjusted_precision,
#             'Precision': adjusted_precision,
#             'Success Rate': adjusted_success_rate,
#             'TP': adjusted_tp,
#             'FP': adjusted_fp
#         }
#         logger.info(f"Adjusted - At GIoU={th}: AP={adjusted_precision:.4f}, Success Rate={adjusted_success_rate:.4f}, TP={adjusted_tp}, FP={adjusted_fp}")
    
#     logger.info(f"IOU Success Rate: {correct / (correct + wrong):.4f}, Correct: {correct}, Wrong: {wrong}")
#     # Incremental visualization to reduce memory
#     viz_dir = os.path.join(out_dir, f"{expert_name}_visualizations")
#     viz_save_dir = os.path.join(viz_dir, "comparison_0.25")
#     if visualize and vis_data:
#         visualize_grasps(vis_data, giou_results, iou_results, adjusted_giou_results, adjusted_predictions, viz_save_dir, dataset_name)
    
#     iou_pass_giou_fail = [img_id for img_id in vis_data.keys() 
#                           if iou_results[img_id]['success'] and not giou_results[img_id]['is_tp']]
#     logger.info(f"IOU pass, GIoU fail: {len(iou_pass_giou_fail)} cases: {iou_pass_giou_fail}")
#     giou_pass_iou_fail = [img_id for img_id in vis_data.keys()
#                           if not iou_results[img_id]['success'] and giou_results[img_id]['is_tp']]
#     iou_pass_adjusted_giou_fail = [img_id for img_id in vis_data.keys()
#                                    if iou_results[img_id]['success'] and not adjusted_giou_results[img_id]['is_tp']]
#     iou_fail_adjusted_giou_pass = [img_id for img_id in vis_data.keys()
#                                    if not iou_results[img_id]['success'] and adjusted_giou_results[img_id]['is_tp']]
    
#     vis_data.clear()  
#     gc.collect()
#     results.clear()
#     adjusted_results.clear()
#     iou_results.clear()
#     giou_results.clear()
#     adjusted_giou_results.clear()
#     adjusted_predictions.clear()
#     all_ground_truths.clear()
#     all_predictions.clear()

#     logger.info(f"GIoU pass, IoU fail: {len(giou_pass_iou_fail)} cases: {giou_pass_iou_fail}")
#     logger.info(f"IoU pass, Adjusted GIoU fail: {len(iou_pass_adjusted_giou_fail)} cases: {iou_pass_adjusted_giou_fail}")
#     logger.info(f"IoU fail, Adjusted GIoU pass: {len(iou_fail_adjusted_giou_pass)} cases: {iou_fail_adjusted_giou_pass}")
    
#     disagreement_sets = {
#         "iou_pass_giou_fail": iou_pass_giou_fail,
#         "giou_pass_iou_fail": giou_pass_iou_fail,
#         "iou_pass_adjusted_giou_fail": iou_pass_adjusted_giou_fail,
#         "iou_fail_adjusted_giou_pass": iou_fail_adjusted_giou_pass
#     }
#     for case_type, case_ids in disagreement_sets.items():
#         disagreement_dir = os.path.join(viz_dir, case_type)
#         os.makedirs(disagreement_dir, exist_ok=True)
#         for img_id in case_ids:
#             src = os.path.join(viz_save_dir, f"comparison_{img_id}.png")
#             dst = os.path.join(disagreement_dir, f"comparison_{img_id}.png")
#             if os.path.exists(src):
#                 shutil.copy(src, dst)