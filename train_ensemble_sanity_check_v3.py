import argparse
import os
import sys
import time
import pandas as pd
import logging
from datetime import datetime
import optuna
from optuna import Trial
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
import numpy as np
from utils.dataset_processing import grasp
import torch.nn.functional as F

import gc
# import shutil # shutil was imported but not used in the previous version, uncomment if needed.
from tqdm import tqdm
from collections import defaultdict
from sklearn.model_selection import KFold

import wandb
from torch.utils.tensorboard import SummaryWriter

# Your Dataset and Model imports (ensure paths are correct and modules exist)
from Datasets.expert_out_alt_2 import ExpertOutDataset
from Datasets.jacquard import JacquardDataset
from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.weighted_model import FGWENN
from Ensembles.Unet.model_01 import UNetENN
# from Ensembles.Resnet34.model import GraspResnet34 # Assuming this is used if uncommented parts are active
from Ensembles.Unet_pp.Unet_3Plus import UNet_3Plus
from Ensembles.HiFormer.HiFormer import HiFormer
from Ensembles.TransUnet.networks.vit_seg_modeling import VisionTransformer as Trans_Vit, CONFIGS
from Ensembles.Simple_MoE.simple_moe2 import SimpleSoftMoE2
from Ensembles.Granular_MoE.granular_moe_1 import MinimalStrategy2_MoE
from Ensembles.Granular_MoE.Enhanced_granular_moe import EnhancedStrategy2_MoE, create_balanced_boost
from Ensembles.Granular_MoE.DynamicStrategy2_MoE import DynamicStrategy2_MoE
from Ensembles.Granular_MoE.DynamicStrategy2_MoE_v2 import DynamicStrategy2_MoE_v2
# from Ensembles.feature_ensemble.feature_ensembles_v1 import OptimizedFrozenExpertsEnsemble, ExpertAdapter, verify_expert_shapes
from Ensembles.feature_ensemble.feature_ensembles_v2 import ImprovedOptimizedEnsemble, OptimizedFrozenExpertsEnsemble, ExpertAdapter, verify_expert_shapes
# from Ensembles.feature_ensemble.feature_ensembles_v3 import ImprovedOptimizedEnsemble, ExpertAdapter, verify_expert_shapes, smoke_test_ensemble
from Ensembles.feature_ensemble.feature_ensembles_v6 import CBAMEnsemble, ExpertAdapter, verify_expert_shapes, smoke_test_ensemble, setup_training_curriculum, create_ensemble
from Ensembles.feature_ensemble.feature_ensembles_hcp import HCP_Ensemble, ExpertAdapter, verify_expert_shapes, create_ensemble, smoke_test
from Ensembles.feature_ensemble.feature_ensembles_v2_rgbd import CrossAttentionEnsemble, ExpertAdapter, verify_expert_shapes, smoke_test_ensemble, EnsembleTrainingScheduler
# from Ensembles.feature_ensemble.feature_ensembles_v2_rgbd import ImprovedOptimizedEnsemble_v2, ExpertAdapter, verify_expert_shapes, smoke_test_ensemble, EnsembleTrainingScheduler
from Ensembles.feature_ensemble.feature_ensembles_v3_rgbd import CrossAttentionEnsemble_v2, ExpertAdapter, verify_expert_shapes, smoke_test_ensemble, EnsembleTrainingScheduler
from Ensembles.feature_ensemble.feature_ensembles_sagenet import SAGE_Net, total_variation_loss, ExpertAdapter, verify_expert_shapes, smoke_test_ensemble, EnsembleTrainingScheduler


from Experts.STAVSSMamba.unet.unet_stvit import UNet_STA_Mamba
from Experts.STA_Unet.unet.unet_stvit import UNet_STA
from Experts.Mamba.vmunet import VMUNet
from Experts.GPNN.model import GatedPixelCNN
from Experts.Generative.models.ggcnn import GGCNN
from Experts.Residual.inference.models.grconvnet import GenerativeResnet

from utils.common import save_loss_and_iou_histogram_plot # Ensure this module exists and is used if not commented out
from utils.dataset_processing import evaluation # Ensure this module is correct
from utils_giou import calculate_giou # Ensure this module is correct
from eval_utils import post_process_output, visualize_grasps # Ensure this and other functions from eval_utils are correct
# from eval_utils import convert_to_oriented_bbox, ensemble_evaluation, adjust_predicted_grasp, visualize_grasps # Uncomment if used
import sys
sys.path.append('/home/vmullur/enlearning/mer_lab/ros_ws/src/projects/ensemble_learning/Experts/Generative')
sys.path.append('/home/vmullur/enlearning/mer_lab/ros_ws/src/projects/ensemble_learning/Experts/Residual')

# Set CUDNN benchmark for potential speedup if input sizes are consistent
torch.backends.cudnn.benchmark = True

logger = logging.getLogger(__name__)

def setup_logging(args, curr_time):
    """Sets up logging configuration."""
    log_dir = os.path.join(args.log_base_dir, args.net_type, args.model, curr_time)
    os.makedirs(log_dir, exist_ok=True)
    log_filename = os.path.join(log_dir, f"train_study_{args.model}_{curr_time}.log")

    if logger.hasHandlers():
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_filename, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info(f"Logging configured. Log file: {log_filename}")

def apply_sanity_check(expert_features_dict, sanity_check_mode):
    """
    Modifies the expert features dictionary for sanity checking.
    This function operates IN-PLACE on the dictionary.
    """
    if sanity_check_mode is None:
        return # Do nothing for normal run

    logger.warning(f"!!! RUNNING SANITY CHECK: '{sanity_check_mode}' !!!")

    if sanity_check_mode == 'garbage_features':
        for key in expert_features_dict:
            # Create random noise with the same shape, device, and dtype
            expert_features_dict[key] = torch.randn_like(expert_features_dict[key])
    
    elif sanity_check_mode == 'zero_features':
        for key in expert_features_dict:
            # Create zeros with the same shape, device, and dtype
            expert_features_dict[key] = torch.zeros_like(expert_features_dict[key])
            
    elif 'single_expert' in sanity_check_mode:
        # e.g., 'single_expert_gr'
        active_expert = sanity_check_mode.split('_')[-1] # 'gr'
        
        for key in expert_features_dict:
            if key != active_expert:
                logger.info(f"  > Zeroing out features for expert '{key}'")
                expert_features_dict[key] = torch.zeros_like(expert_features_dict[key])
            else:
                logger.info(f"  > Keeping features for active expert '{key}'")

def create_data_splits(dataset, train_split=0.9, seed=42, images_per_object=5, n_folds=5):
    """
    Splits dataset into a fixed test set and K-fold cross-validation splits for training data.
    Ensures all images of an object stay together if dataset provides object IDs.
    Returns test indices and a list of (train, val) indices for each fold.
    """
    logger.info(f"Creating data splits with train_split={train_split}, seed={seed}, images_per_object={images_per_object}, n_folds={n_folds}")
    object_to_indices = defaultdict(list)

    for dataset_idx in range(len(dataset)):
        object_id = None
        try:
            if hasattr(dataset, 'get_object_id_for_split'):
                object_id = dataset.get_object_id_for_split(dataset_idx)
            elif isinstance(dataset, Subset) and hasattr(dataset.dataset, 'get_object_id_for_split'):
                original_idx = dataset.indices[dataset_idx]
                object_id = dataset.dataset.get_object_id_for_split(original_idx)
            
            if object_id is None: # Fallback if method not found or returns None
                # logger.info(f"Warning: Dataset does not implement 'get_object_id_for_split(idx)'. ")
                # This fallback assumes images are grouped by object and `images_per_object` is accurate.
                # It might be incorrect for datasets like Jacquard if not handled by get_object_id_for_split.
                object_id = dataset_idx // images_per_object
                if dataset_idx == 0: # Log fallback usage once
                    logger.warning(f"Using fallback object ID logic (idx // {images_per_object}). "
                                   f"Ensure your dataset implements 'get_object_id_for_split(idx)' for robust splitting, "
                                   f"especially for datasets like Jacquard.")
            object_to_indices[object_id].append(dataset_idx)
        except Exception as e:
            logger.error(f"Could not determine object_id for index {dataset_idx}. Error: {e}. Using index as object_id.")
            object_to_indices[dataset_idx].append(dataset_idx) # Fallback to unique object per image

    all_object_ids = sorted(list(object_to_indices.keys()))
    if not all_object_ids:
        logger.error("No objects found from dataset based on ID logic. Splitting will fail.")
        return [], []

    np.random.seed(seed)
    # np.random.shuffle(all_object_ids)

    num_objects = len(all_object_ids)
    test_size_objects = int((1 - train_split) * num_objects)
    
    # Ensure test set is not too small or too large if num_objects is small
    if num_objects > 0 and test_size_objects == 0 and (1-train_split) > 0: # If user wants a test set but it calculates to 0
        test_size_objects = 1 if num_objects > n_folds else 0 # Try to take at least one if possible
        logger.warning(f"Calculated test_size_objects is 0. Adjusted to {test_size_objects}.")
    if test_size_objects >= num_objects: # Prevent taking all objects for test
        test_size_objects = max(0, num_objects -1)
        logger.warning(f"Calculated test_size_objects {test_size_objects} is too large. Adjusted to {test_size_objects}.")


    train_val_ids_obj = all_object_ids[:-test_size_objects if test_size_objects > 0 else num_objects]
    test_ids_obj = all_object_ids[-test_size_objects:] if test_size_objects > 0 else []

    test_indices = sorted([i for oid in test_ids_obj for i in object_to_indices[oid]])

    fold_splits = []
    if not train_val_ids_obj:
        logger.warning("No objects available for K-fold train/validation splits after reserving test set.")
        return test_indices, fold_splits
        
    actual_n_folds = min(n_folds, len(train_val_ids_obj))
    if actual_n_folds < n_folds:
        logger.warning(f"Requested n_folds={n_folds} but only {len(train_val_ids_obj)} objects available for K-Fold. Using n_folds={actual_n_folds}.")
    
    if actual_n_folds < 2:
        logger.warning(f"Cannot perform K-Fold with {actual_n_folds} folds (need at least 2). Creating a single train/val split instead if possible.")
        if len(train_val_ids_obj) > 0:
            # Simple 80/20 split of remaining train_val_ids_obj for this single "fold"
            num_train_val_objects = len(train_val_ids_obj)
            val_obj_count = max(1, int(0.2 * num_train_val_objects)) if num_train_val_objects >= 5 else (1 if num_train_val_objects > 1 else 0)
            
            current_train_obj_ids = train_val_ids_obj[:-val_obj_count if val_obj_count > 0 else num_train_val_objects]
            current_val_obj_ids = train_val_ids_obj[-val_obj_count:] if val_obj_count > 0 else []

            if not current_train_obj_ids:
                logger.error("Not enough data for even a single train split. Aborting fold creation.")
                return test_indices, []

            fold_train_indices = sorted([i for oid in current_train_obj_ids for i in object_to_indices[oid]])
            fold_val_indices = sorted([i for oid in current_val_obj_ids for i in object_to_indices[oid]])
            fold_splits.append((fold_train_indices, fold_val_indices))
            logger.info(f"Single 'Fold': Train object IDs: {len(current_train_obj_ids)}, Val object IDs: {len(current_val_obj_ids)}")
            logger.info(f"Single 'Fold': Train indices: {len(fold_train_indices)}, Val indices: {len(fold_val_indices)}")
        return test_indices, fold_splits

    kfold = KFold(n_splits=actual_n_folds, shuffle=True, random_state=seed)
    for fold_idx, (train_obj_indices_k, val_obj_indices_k) in enumerate(kfold.split(train_val_ids_obj)):
        fold_train_ids = [train_val_ids_obj[i] for i in train_obj_indices_k]
        fold_val_ids = [train_val_ids_obj[i] for i in val_obj_indices_k]
        
        fold_train_indices = sorted([i for oid in fold_train_ids for i in object_to_indices[oid]])
        fold_val_indices = sorted([i for oid in fold_val_ids for i in object_to_indices[oid]])
        
        fold_splits.append((fold_train_indices, fold_val_indices))
        logger.info(f"Fold {fold_idx+1}/{actual_n_folds}: Train object IDs: {len(fold_train_ids)}, Val object IDs: {len(fold_val_ids)}")
        logger.info(f"Fold {fold_idx+1}/{actual_n_folds}: Train indices: {len(fold_train_indices)}, Val indices: {len(fold_val_indices)}")

    return test_indices, fold_splits


@torch.no_grad()
def evaluate(
        net: nn.Module,
        epoch_idx: int,
        total_epochs: int,
        data_loader,
        adapted_experts: dict,
        ggcnn_model, grcnn_model, gpnn_model,  
        device,
        split_name: str = "validation",
        use_amp: bool = False,
        args: argparse.Namespace = None,
        hyperparams_for_pass: dict = None
    ):
    """
    Evaluation function for OptimizedFrozenExpertsEnsemble.
    """
    net.eval()
    
    # Ensure experts are in eval mode
    for expert in adapted_experts.values():
        expert.eval()

    metrics = _metric_containers()
    total_samples = 0
    per_image_eval_data = []

    logger.info(f"Starting evaluation on {split_name} set")

    pbar = tqdm(enumerate(data_loader), total=len(data_loader),
                desc=f"Eval {split_name}", leave=False)

    for batch_id, batch_data in pbar:
        try:
            x, y, didx, *_ = batch_data
        except ValueError:
            continue

        x = x.to(device, non_blocking=True)
        y = [t.to(device, non_blocking=True) for t in y]
        batch_size = x.size(0)
        expert_models = {
            0: ('GG-CNN', ggcnn_model),
            1: ('GR-CNN', grcnn_model),
            2: ('GP-NN', gpnn_model)
        }
        H, W = 300, 300
        num_experts = len(expert_models)
        expert_outputs = torch.zeros(batch_size, num_experts, 3, H, W, device=device)
        # logger.info(f"Expert outputs shape: {expert_outputs.shape} for batch size {batch_size}, num_experts {num_experts}, H {H}, W {W}")
        with torch.no_grad():
            for e_idx, (name, model) in expert_models.items():
                if model is None:
                    continue
                model.eval()

                try:
                    expert_loss = model.module.compute_loss(x, y) if isinstance(model, nn.DataParallel) else model.compute_loss(x, y)
                    q_out_e, ang_out_e, w_out_e = post_process_output(
                        expert_loss['pred']['pos'].detach(),
                        expert_loss['pred']['cos'].detach(),
                        expert_loss['pred']['sin'].detach(),
                        expert_loss['pred']['width'].detach()
                    )
                    # logger.info(f'q_out_e shape: {q_out_e.shape}, ang_out_e shape: {ang_out_e.shape}, w_out_e shape: {w_out_e.shape}')
                    
                    for j in range(batch_size):
                        expert_outputs[j, e_idx, 0] = torch.from_numpy(q_out_e[j]).to(device)
                        expert_outputs[j, e_idx, 1] = torch.from_numpy(ang_out_e[j]).to(device)
                        expert_outputs[j, e_idx, 2] = torch.from_numpy(w_out_e[j]).to(device)

                except Exception as e:
                    logger.error(f"{batch_id}: Error in {name} loss computation: {e}")
                    continue

        with torch.cuda.amp.autocast(enabled=use_amp):
            model_instance = net.module if isinstance(net, nn.DataParallel) else net
            
            # ---- DATA PREPARATION AND SANITY CHECK FOR EVALUATION ----
            with torch.no_grad():
                expert_features_dict = {name: expert.get_features(x) for name, expert in adapted_experts.items()}
            
            # Apply the sanity check during evaluation as well for consistent testing
            # if args: # Only apply if args is provided
            #     apply_sanity_check(expert_features_dict, args.sanity_check)
            # --------------------------------------------------------
            
            loss_dict = model_instance.compute_loss(
                x_rgbd=x, 
                y_true=y, 
                adapted_experts=adapted_experts, 
                expert_features_dict=expert_features_dict,
                epoch=epoch_idx, 
                total_epochs=total_epochs,
                **hyperparams_for_pass
            )
        
        if 'loss' not in loss_dict or not torch.isfinite(loss_dict['loss']):
            continue

        loss = loss_dict['loss']
        metrics['loss'] += loss.item() * batch_size
        total_samples += batch_size

        # Post-process predictions
        q_out, ang_out, w_out = post_process_output(
            loss_dict['pred']['pos'],
            loss_dict['pred']['cos'],
            loss_dict['pred']['sin'],
            loss_dict['pred']['width']
        )

        # Calculate metrics for each sample
        for i in range(batch_size):
            img_id = didx[i].item()
            iou_success_025 = False
            iou_success_050 = False
            giou_success_025 = False
            giou_success_050 = False
            
            try:
                grasps = get_ground_truth_grasps(data_loader.dataset, img_id)
                # Experts Outputs 
                for e in range(num_experts):
                    q_e = expert_outputs[i, e, 0].detach().cpu().numpy()
                    ang_e = expert_outputs[i, e, 1].detach().cpu().numpy()
                    width_e = expert_outputs[i, e, 2].detach().cpu().numpy()
                    iou_expert_025 = evaluation.calculate_iou_match(q_e, ang_e, grasps, no_grasps=2, grasp_width=width_e, iou=0.25)
                    iou_expert_050 = evaluation.calculate_iou_match(q_e, ang_e, grasps, no_grasps=2, grasp_width=width_e, iou=0.50)
                    ang_batch = np.zeros((batch_size, 300, 300))
                    q_batch = np.zeros((batch_size, 300, 300))  
                    w_batch = np.zeros((batch_size, 300, 300))

                    ang_batch[i] = ang_e
                    q_batch[i] = q_e
                    w_batch[i] = width_e
                    giou_dict_expert = calculate_giou(
                    img_id, i, ang_batch, q_batch, w_batch, grasps, device, giou_thresholds=[0.25, 0.50]
                    )
                    giou_expert_025 = giou_dict_expert.get(0.25, False)
                    giou_expert_050 = giou_dict_expert.get(0.50, False)
                    expert_names = ['GG-CNN', 'GR-CNN', 'GP-NN']
                    expert_name = expert_names[e]
                    logger.info(f"[Expert {expert_name} for image {img_id}] IOU@0.25: {iou_expert_025}, IOU@0.50: {iou_expert_050}")
                    logger.info(f"[Expert {expert_name} for image {img_id}] GIOU@0.25: {giou_expert_025}, GIOU@0.50: {giou_expert_050}")
                
                # IOU calculations
                iou_success_025 = evaluation.calculate_iou_match(
                    q_out[i], ang_out[i], grasps, no_grasps=2, 
                    grasp_width=w_out[i], iou=0.25)
                iou_success_050 = evaluation.calculate_iou_match(
                    q_out[i], ang_out[i], grasps, no_grasps=2, 
                    grasp_width=w_out[i], iou=0.50)

                # GIOU calculations
                giou_dict = calculate_giou(
                    img_id, i, ang_out, q_out, w_out, grasps, device,
                    giou_thresholds=[0.25, 0.50])
                giou_success_025 = giou_dict.get(0.25, False)
                giou_success_050 = giou_dict.get(0.50, False)
                logger.info(f"[Ensemble for image {img_id}] IOU@0.25: {iou_success_025}, IOU@0.50: {iou_success_050}")
                logger.info(f"[Ensemble for image {img_id}] GIOU@0.25: {giou_success_025}, GIOU@0.50: {giou_success_050}")
            except Exception as e:
                logger.info(f"[EVAL METRIC ERROR] img_id {img_id}: {e}")
                # All success flags remain False

            # Update metrics
            _update_metric_dict(metrics,
                'iou_025_correct' if iou_success_025 else 'iou_025_failed')
            _update_metric_dict(metrics,
                'iou_050_correct' if iou_success_050 else 'iou_050_failed')
            _update_metric_dict(metrics,
                'giou_025_correct' if giou_success_025 else 'giou_025_failed')
            _update_metric_dict(metrics,
                'giou_050_correct' if giou_success_050 else 'giou_050_failed')

            # Store per-image results
            per_image_eval_data.append({
                'img_id': img_id,
                'iou_025_success': iou_success_025,
                'iou_050_success': iou_success_050,
                'giou_025_success': giou_success_025,
                'giou_050_success': giou_success_050
            })

    # Calculate final metrics
    avg_loss = metrics['loss'] / total_samples if total_samples else float('inf')
    
    def _ratio(correct, failed): 
        return correct / (correct + failed) if (correct + failed) else 0.
    
    iou_025_accuracy = _ratio(metrics['iou_025_correct'], metrics['iou_025_failed'])
    iou_050_accuracy = _ratio(metrics['iou_050_correct'], metrics['iou_050_failed'])
    giou_025_accuracy = _ratio(metrics['giou_025_correct'], metrics['giou_025_failed'])
    giou_050_accuracy = _ratio(metrics['giou_050_correct'], metrics['giou_050_failed'])

    logger.info(f"{split_name} Results: Samples={total_samples}, Loss={avg_loss:.4f}")
    logger.info(f"  IOU@0.25: {iou_025_accuracy:.4f}, IOU@0.50: {iou_050_accuracy:.4f}")
    logger.info(f"  GIOU@0.25: {giou_025_accuracy:.4f}, GIOU@0.50: {giou_050_accuracy:.4f}")

    return {
        'loss': avg_loss,
        'iou_025': iou_025_accuracy,
        'iou_050': iou_050_accuracy,
        'giou_025': giou_025_accuracy,
        'giou_050': giou_050_accuracy,
        'correct_iou_025': metrics['iou_025_correct'],
        'failed_iou_025': metrics['iou_025_failed'],
        'detailed_results_df': pd.DataFrame(per_image_eval_data)
    }



def get_model_input_details(data_loader, device):
    try:
        sample_x, _, _, *_ = next(iter(data_loader))
        input_channels = sample_x.shape[1]
        img_height, img_width = sample_x.shape[2], sample_x.shape[3]
        logger.info(f"Derived model input details: channels={input_channels}, H={img_height}, W={img_width}")
        return input_channels, img_height, img_width
    except Exception as e:
        logger.error(f"Could not get model input details from DataLoader: {e}", exc_info=True)
        raise ValueError("Failed to determine model input shape from DataLoader.") from e

def create_model(model_name, input_channels, img_height, img_width, logger_instance, adapted_experts=None, model_kwargs=None):
    """Creates and returns a model instance."""
    model_class_map = {
        'FGENN': FGENN, 'FGWENN': FGWENN, 'UNetENN': UNetENN,
        'GRCNN': GenerativeResnet, 'GPNN': GatedPixelCNN, 'GGCNN': GGCNN,
        'HiFormer': HiFormer, 'UNet_3Plus': UNet_3Plus, 'TransUnet': Trans_Vit,
        'UNet_STA_Mamba': UNet_STA_Mamba, 'UNet_STA': UNet_STA, 'VMUnet': VMUNet, 
        'MinimalStrategy2_MoE': MinimalStrategy2_MoE, 'EnhancedStrategy2_MoE': EnhancedStrategy2_MoE,
        'OptimizedFrozenExpertsEnsemble': OptimizedFrozenExpertsEnsemble, 
        'ImprovedOptimizedEnsemble': ImprovedOptimizedEnsemble, 
        'CBAMEnsemble': CBAMEnsemble, 'HCP_Ensemble': HCP_Ensemble,
        'CrossAttentionEnsemble': CrossAttentionEnsemble,
        'CrossAttentionEnsemble_v2': CrossAttentionEnsemble_v2,
        'SAGE_Net': SAGE_Net,
    }
    model_class = model_class_map.get(model_name)
    if not model_class:
        raise ValueError(f"Unrecognized model: {model_name}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if adapted_experts:
        first_expert = next(iter(adapted_experts.values()))
        device = next(first_expert.parameters()).device
    
    if model_name in ['OptimizedFrozenExpertsEnsemble', 'ImprovedOptimizedEnsemble']:
        if not adapted_experts:
            raise ValueError(f"{model_name} requires adapted_experts.")
        
        # CRITICAL: Verify these channel numbers match your actual expert layers
        feature_channels = {'gr': 128, 'gg': 8, 'gp': 32}
        
        # Add shape verification
        sample_input = torch.randn(1, 4, 300, 300).to(device)
        verify_expert_shapes(adapted_experts, sample_input)
        
        network = OptimizedFrozenExpertsEnsemble(
            gr_ch=feature_channels['gr'], 
            gg_ch=feature_channels['gg'], 
            gp_ch=feature_channels['gp'],
            unified_channels=64,  # Start with 64, reduce to 32 if GPU OOM
            use_hard_routing=True,
            tau=1.0
        )

    model_kwargs = {}
    # Populate kwargs based on model_name, input_channels, img_height, img_width
    # This logic needs to be robust and cover all your models.
    if model_name in ['FGENN', 'UNetENN', 'UNet_STA_Mamba', 'UNet_STA', 'VMUnet']:
        # These models might expect 'input_channels' or a similar kwarg
        model_kwargs['input_channels'] = input_channels
    elif model_name == 'FGWENN':
        # Example: ExpertOutDataset might concatenate features.
        # output_channels_base = 4 # e.g., pos, sin, cos, width for base
        # num_experts = (input_channels - output_channels_base) // 3 # Assuming 3 channels per expert map
        # model_kwargs['output_channels'] = output_channels_base
        # model_kwargs['num_experts_channels'] = num_experts * 3 # Or pass num_experts directly
        # This part is highly dependent on your FGWENN and ExpertOutDataset design
        logger_instance.warning(f"FGWENN kwarg logic is an example. Verify 'output_channels' and 'num_experts_channels' for input_channels={input_channels}.")
        model_kwargs['output_channels'] = 4 # Placeholder
        model_kwargs['num_experts_channels'] = (input_channels - 4) # Placeholder, ensure this is correct
    elif model_name == 'GRCNN':
        model_kwargs['input_channels'] = input_channels
        model_kwargs['output_channels'] = 4 # Typically pos, sin, cos, width
    elif model_name == 'GPNN':
        model_kwargs['in_channels'] = input_channels
    elif model_name == 'GGCNN':
        model_kwargs['input_channels'] = input_channels 
    elif model_name == "HiFormer":
        model_kwargs['in_chans'] = input_channels
        # HiFormer might also need img_size, num_classes, etc.
        # model_kwargs['img_size'] = img_height # if square and model expects it
    elif model_name == 'UNet_3Plus':
        model_kwargs['in_channels'] = input_channels
        model_kwargs['n_classes'] = 4 # pos, sin, cos, width
    elif model_name == 'MinimalStrategy2_MoE':
        model_kwargs['input_channels'] = input_channels
        model_kwargs['num_experts'] = 3
    elif model_name in ['OptimizedFrozenExpertsEnsemble', 'ImprovedOptimizedEnsemble','CBAMEnsemble']:
        if not adapted_experts:
            raise ValueError(f"{model_name} requires adapted_experts.")
        
        sample_input = torch.randn(1, 4, 300, 300).to(device)
        detected_channels = verify_expert_shapes(adapted_experts, sample_input)
        
        logger_instance.info(f"🔍 Detected expert channels: GR={detected_channels.get('gr', 128)}, GG={detected_channels.get('gg', 8)}, GP={detected_channels.get('gp', 32)}")
        
        if model_name == 'CBAMEnsemble': # Use this name
            # Detect channels as before
            detected_channels = verify_expert_shapes(adapted_experts, sample_input)
            # Use the new factory function
            network = create_ensemble(
                expert_channels=detected_channels,
                unified_channels=64, # Or make this a tunable hyperparameter
                router_hidden_dim=128
            )
            network = network.to(device)
            # Run the smoke test right after creation
            smoke_test_ensemble(network, adapted_experts, device)
            return network
        else:
            # Keep existing logic for old models
            model_kwargs.update({
                'gr_ch': detected_channels.get('gr', 128),
                'gg_ch': detected_channels.get('gg', 8),
                'gp_ch': detected_channels.get('gp', 32),
                'unified_channels': 64,
                'num_experts': 3,
                'use_hard_routing': True,
                'tau': 1.0,
            })
            
            if model_name == 'ImprovedOptimizedEnsemble':
                model_kwargs['router_hidden_dim'] = 128

    elif model_name == 'SAGE_Net':
        if not adapted_experts:
            raise ValueError(f"'{model_name}' requires the 'adapted_experts' argument.")

        logger_instance.info(f"--- Initializing {model_name} ---")
        
        first_adapter = next(iter(adapted_experts.values()))
        device = next(first_adapter.parameters()).device
        sample_input = torch.randn(1, 4, 300, 300).to(device)
        
        detected_channels = verify_expert_shapes(adapted_experts, sample_input)
        logger_instance.info(f"🔍 Detected expert channels for {model_name}: GR={detected_channels['gr']}, GG={detected_channels['gg']}, GP={detected_channels['gp']}")

        unified_channels = model_kwargs.get('unified_channels', 64)
        router_hidden_dim = model_kwargs.get('router_hidden_dim', 128)
        
        network = SAGE_Net(
            gr_ch=detected_channels['gr'],
            gg_ch=detected_channels['gg'],
            gp_ch=detected_channels['gp'],
            unified_channels=unified_channels,      # Use the tunable value
            router_hidden_dim=router_hidden_dim,    # Use the tunable value
            use_hard_routing=True,
            tau=1.0
        ).to(device)
        
        smoke_test_ensemble(network, adapted_experts, device)
        return network


    elif model_name == 'HCP_Ensemble':
        if not adapted_experts:
            raise ValueError(f"{model_name} requires adapted_experts.")
        
        # --- START: THE CORRECTED BLOCK ---
        # Get the device from one of the model's parameters, which is the standard way.
        first_adapter = next(iter(adapted_experts.values()))
        device = next(first_adapter.base.parameters()).device 
        
        # Create the sample input on the correct device
        sample_input = torch.randn(1, 4, 300, 300).to(device)
        
        # 1. Verify shapes and get channel counts
        # Note: The new file uses 'adapt' and 'chan' as variable names, let's stick to our existing names
        detected_channels = verify_expert_shapes(adapted_experts, sample_input)
        
        logger_instance.info(f"🔍 Detected expert channels for HCP_Ensemble: GR={detected_channels.get('gr')}, GG={detected_channels.get('gg')}, GP={detected_channels.get('gp')}")
        
        # 2. Use the factory function to create the model
        # The new factory function has different kwargs, so we adapt
        network = create_ensemble(
            chan=detected_channels,
            unified=64, # This can be a tunable hyperparameter in Optuna
            hid=128     # This can also be tuned
        )
        network = network.to(device)

        # 3. Run the smoke test right after creation
        # The new smoke test has a different signature
        smoke_test(network, adapted_experts, device)
        
        return network

    elif model_name == 'CrossAttentionEnsemble_v2':
        if not adapted_experts:
            raise ValueError(f"'{model_name}' requires the 'adapted_experts' argument.")

        logger_instance.info(f"--- Initializing {model_name} ---")
        sample_input = torch.randn(1, 4, 300, 300).to(device)
        detected_channels = verify_expert_shapes(adapted_experts, sample_input)
        logger_instance.info(f"🔍 Detected expert channels: GR={detected_channels['gr']}, GG={detected_channels['gg']}, GP={detected_channels['gp']}")
        network = CrossAttentionEnsemble_v2(
            gr=detected_channels['gr'],
            gg=detected_channels['gg'],
            gp=detected_channels['gp'],
            d=64,  
            n_exp=3,
            tau=2.0, 
            **model_kwargs 
        )

        smoke_test_ensemble(network, adapted_experts, device)
        return network

    elif model_name == 'CrossAttentionEnsemble':
        if not adapted_experts:
            raise ValueError(f"'{model_name}' requires the 'adapted_experts' argument.")

        logger_instance.info(f"--- Initializing {model_name} ---")
        
        # A. Create a sample input on the correct device for verification
        sample_input = torch.randn(1, 4, 300, 300).to(device)
        
        # B. Verify expert shapes and automatically get their feature channel counts
        detected_channels = verify_expert_shapes(adapted_experts, sample_input)
        logger_instance.info(f"🔍 Detected expert channels: GR={detected_channels['gr']}, GG={detected_channels['gg']}, GP={detected_channels['gp']}")
        
        # C. Instantiate the model with the detected channel counts
        network = CrossAttentionEnsemble(
            gr_ch=detected_channels['gr'],
            gg_ch=detected_channels['gg'],
            gp_ch=detected_channels['gp'],
            unified_channels=64,  # This can be a tunable hyperparameter
            use_hard_routing=True,
            tau=1.0
        ).to(device)
        
        # D. Run a smoke test to ensure the internal architecture is sound
        smoke_test_ensemble(network, device)
        
        # E. Return the fully initialized and tested network
        return network

    # elif model_name == 'ImprovedOptimizedEnsemble_v2':
    #     if not adapted_experts:
    #         raise ValueError(f"{model_name} requires adapted_experts.")
        
    #     # Get the device from one of the expert's parameters
    #     first_adapter = next(iter(adapted_experts.values()))
    #     device = next(first_adapter.parameters()).device
        
    #     # Create sample input for shape verification
    #     sample_input = torch.randn(1, 4, 300, 300).to(device)
        
    #     # Verify shapes and get channel counts
    #     detected_channels = verify_expert_shapes(adapted_experts, sample_input)
    #     logger_instance.info(f"🔍 Detected expert channels: GR={detected_channels.get('gr', 128)}, GG={detected_channels.get('gg', 8)}, GP={detected_channels.get('gp', 32)}")
        
    #     # Initialize the model
    #     network = ImprovedOptimizedEnsemble_v2(
    #         gr_ch=detected_channels.get('gr', 128),
    #         gg_ch=detected_channels.get('gg', 8),
    #         gp_ch=detected_channels.get('gp', 32),
    #         unified_channels=64,
    #         num_experts=3,
    #         use_hard_routing=True,
    #         tau=1.0,
    #         router_hidden_dim=128
    #     ).to(device)
        
    #     # Run smoke test
    #     smoke_test_ensemble(network, adapted_experts, device)
    #     return network

    elif model_name == 'TransUnet':
        config_vit = CONFIGS.get('R50-ViT-B_16', CONFIGS[list(CONFIGS.keys())[0]])
        config_vit.n_classes = 4 # Or however your model outputs for grasp parameters
        config_vit.n_skip = 3
        # config_vit.patches.grid = (img_height // 16, img_width // 16) # If patch size is 16
        model_kwargs['config'] = config_vit
        model_kwargs['img_size'] = img_height # Assuming square images, or pass tuple (img_height, img_width)
        model_kwargs['in_channels'] = input_channels
        # TransUnet might be instantiated directly here due to its unique config
        network = Trans_Vit(**model_kwargs)
        logger_instance.info(f"Initialized TransUnet with config: {config_vit}, img_size: {model_kwargs['img_size']}, in_channels: {input_channels}")

    logger_instance.info(f"Initialized model: {model_name}")
    
    # Generic instantiation for other models
    import inspect
    sig = inspect.signature(model_class.__init__)
    # Prioritize 'in_channels' or 'in_chans' if model expects them and we have 'input_channels'
    if 'in_channels' not in model_kwargs and 'input_channels' in model_kwargs:
        if 'in_channels' in sig.parameters:
            model_kwargs['in_channels'] = model_kwargs.pop('input_channels')
        elif 'in_chans' in sig.parameters: # Common alternative for vision models
             model_kwargs['in_chans'] = model_kwargs.pop('input_channels')
    
    valid_kwargs = {k: v for k, v in model_kwargs.items() if k in sig.parameters}
    
    missing_args = [p for p in sig.parameters if sig.parameters[p].default == inspect.Parameter.empty and p not in valid_kwargs and p != 'self']
    if missing_args:
        logger_instance.warning(f"Model {model_name} missing required arguments: {missing_args}. Using valid_kwargs: {valid_kwargs}")

    try:
        network = model_class(**valid_kwargs)
        logger_instance.info(f"Initialized model: {model_name} with kwargs: {valid_kwargs}")
    except TypeError as e:
        logger_instance.error(f"Error initializing {model_name} with kwargs {valid_kwargs}. Signature: {sig}. Error: {e}")
        raise
    return network

def objective(trial, train_dataset, val_dataset, args, study_name_prefix, device, fold_id, ggcnn_model, grcnn_model, gpnn_model, adapted_experts):
    """Optuna objective function with optimized training for frozen experts."""
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
    logger.info(f"--- Starting Trial {trial.number} (Fold {fold_id}) ---")

    run_name = f"trial_{trial.number}_fold_{fold_id}_{args.model}"
    tb_log_dir = os.path.join(args.log_base_dir, "tensorboard", study_name_prefix, run_name)
    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)

    wandb_tags = [args.model, args.net_type, f"fold_{fold_id}", f"trial_{trial.number}"]
    WANDB_PROJECT_NAME = "ensemble_learning"
    WANDB_ENTITY_NAME = "venkmullur221"  # Update this

    wandb.init(
        project=WANDB_PROJECT_NAME,
        entity=WANDB_ENTITY_NAME,
        group=study_name_prefix,
        name=run_name,
        config=trial.params,
        tags=wandb_tags,
        reinit=True,
        job_type="train"
    )

    best_val_iou_for_trial = -1.0
    best_model_path_for_trial = None

    try:
        # --- 1. DEFINE TUNABLE HYPERPARAMETERS ---
        # learning_rate = args.fixed_lr if args.fixed_lr is not None else trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        learning_rate = args.fixed_lr if args.fixed_lr is not None else trial.suggest_float("learning_rate", 1e-5, 3e-4, log=True)
        batch_size = args.fixed_bs if args.fixed_bs is not None else trial.suggest_categorical("batch_size", [8, 16]) # Larger BS might OOM
        epochs = args.fixed_epochs if args.fixed_epochs is not None else trial.suggest_int("epochs", 30, 50) # Train longer

        lambda_router = trial.suggest_float("lambda_router", 0.05, 0.5, log=True)
        lambda_consistency = trial.suggest_float("lambda_consistency", 0.005, 0.05, log=True)
        lambda_balance = trial.suggest_float("lambda_balance", 0.001, 0.05, log=True)

        unified_channels = trial.suggest_categorical("unified_channels", [48, 64, 96])
        router_hidden_dim = trial.suggest_categorical("router_hidden_dim", [96, 128, 192])
        k_percent_oracle = trial.suggest_float("k_percent_oracle", 0.02, 0.1) # 2% to 10%

         # --- ORGANIZE HYPERPARAMETERS FOR PASSING AND LOGGING ---
        hyperparams_for_loss = {
            "lambda_router": lambda_router,
            "lambda_consistency": lambda_consistency,
            "lambda_balance": lambda_balance,
            "k_percent_oracle": k_percent_oracle,
        }
        wandb.config.update({
            "learning_rate": learning_rate, "batch_size": batch_size, "epochs": epochs,
            "unified_channels": unified_channels, "router_hidden_dim": router_hidden_dim,
            **hyperparams_for_loss
        })

        # --- DATALOADERS AND LOGGING ---
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, 
            num_workers=0, pin_memory=False, drop_last=True)
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, 
            num_workers=0, pin_memory=False)
        
        logger.info(f"Trial {trial.number} (F{fold_id}) Params: LR={learning_rate:.2e}, BS={batch_size}, Epochs={epochs}")
        
        total_training_steps = len(train_loader) * epochs
    
        # --- 2. MODEL CREATION WITH TUNABLE PARAMS ---
        model_kwargs_for_creation = {
            'unified_channels': unified_channels,
            'router_hidden_dim': router_hidden_dim,
        }
        input_channels, img_height, img_width = get_model_input_details(train_loader, device)
        network = create_model(args.model, input_channels, img_height, img_width, logger, 
                               adapted_experts=adapted_experts, model_kwargs=model_kwargs_for_creation)
        network.set_total_steps(len(train_loader) * epochs)
        
        if torch.cuda.device_count() > 1 and not isinstance(network, nn.DataParallel):
            logger.info(f"Using {torch.cuda.device_count()} GPUs via DataParallel")
            network = nn.DataParallel(network)
        network = network.to(device)

        optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate)
        trial_model_out_dir = os.path.join(args.out_dir, study_name_prefix, f"trial_{trial.number}_fold_{fold_id}")
        os.makedirs(trial_model_out_dir, exist_ok=True)

        # --- TRAINING LOOP ---
        for epoch_idx in range(epochs):
            epoch_start_time = time.time()
            model_instance = network.module if isinstance(network, nn.DataParallel) else network
            scheduler = EnsembleTrainingScheduler(total_epochs=epochs)

            # --- 3. COMBINE AND PASS HYPERPARAMETERS ---
            scheduler_params = scheduler.get_hyperparams(epoch_idx)
            final_hyperparams_for_epoch = {**scheduler_params, **hyperparams_for_loss}

            # Update model state based on scheduler
            model_instance.use_hard_routing = scheduler_params.get('use_hard_routing', True)
            model_instance.tau = scheduler_params.get('tau', 1.0)
            model_instance.set_training_step(epoch_idx * len(train_loader))

            train_results = train_epoch(
                epoch_idx=epoch_idx, total_epochs=epochs, net=network, train_loader=train_loader, 
                optimizer=optimizer, adapted_experts=adapted_experts, 
                ggcnn_model=ggcnn_model, grcnn_model=grcnn_model, gpnn_model=gpnn_model, 
                device=device, scaler=scaler, use_amp=args.use_amp, args=args,
                hyperparams_for_pass=final_hyperparams_for_epoch
            )
            
            val_results = evaluate(
                net=network, epoch_idx=epoch_idx, total_epochs=epochs, data_loader=val_loader, 
                adapted_experts=adapted_experts, ggcnn_model=ggcnn_model, grcnn_model=grcnn_model, gpnn_model=gpnn_model, 
                device=device, split_name="validation", use_amp=args.use_amp, args=args,
                hyperparams_for_pass=final_hyperparams_for_epoch
            )
            
            epoch_duration = time.time() - epoch_start_time
            primary_val_iou = val_results['giou_050']
            
            if (epoch_idx + 1) % 5 == 0 and len(val_loader) > 0:
                logger.info(f"--- Running Drop-One-Expert Ablation for Epoch {epoch_idx + 1} ---")
                ablation_scores = {}
                
                try:
                    # Get a single batch from the validation loader for the test
                    x_abl, y_abl, didx_abl, *_ = next(iter(val_loader))
                    x_abl = x_abl.to(device)
                    y_abl = [t.to(device) for t in y_abl]

                    model_instance = network.module if isinstance(network, nn.DataParallel) else network
                    model_instance.eval() # Ensure model is in eval mode

                    with torch.no_grad():
                        # Get the ground truth grasps for this batch
                        grasps_abl = get_ground_truth_grasps(val_loader.dataset, didx_abl[0].item())

                        # Get the baseline features
                        base_features = {name: expert.get_features(x_abl) for name, expert in adapted_experts.items()}
                        
                        # --- 1. Get baseline performance ---
                        # Correctly call the forward pass
                        pred_base_output, _, _ = model_instance(base_features)  # [B, 4, H, W]
                        pred_base_dict = {
                            'pos':  pred_base_output[:, 0:1, :, :],
                            'cos':  pred_base_output[:, 1:2, :, :],
                            'sin':  pred_base_output[:, 2:3, :, :],
                            'width':pred_base_output[:, 3:4, :, :]
                        }

                        q_base, ang_base, w_base = post_process_output(
                            pred_base_dict['pos'], pred_base_dict['cos'], pred_base_dict['sin'], pred_base_dict['width']
                        )
                        giou_base = calculate_giou(
                            didx_abl[0].item(), 0, ang_base, q_base, w_base, grasps_abl, device, [0.50]
                        ).get(0.50, 0.0)
                        ablation_scores['giou50_baseline'] = giou_base

                        # --- 2. Loop through each expert to drop ---
                        for expert_to_drop in adapted_experts.keys():
                            ablated_features = base_features.copy()
                            # Overwrite the specific expert's features with zeros
                            ablated_features[expert_to_drop] = torch.zeros_like(ablated_features[expert_to_drop])
                            
                            # Correctly call the forward pass with ablated features
                            pred_abl_dict, _, _ = model_instance(ablated_features)
                            # Use the proper post-processing and evaluation
                            q_abl, ang_abl, w_abl = post_process_output(
                                pred_abl_dict['pos'], pred_abl_dict['cos'], pred_abl_dict['sin'], pred_abl_dict['width']
                            )
                            giou_abl = calculate_giou(
                                didx_abl[0].item(), 0, ang_abl, q_abl, w_abl, grasps_abl, device, [0.50]
                            ).get(0.50, 0.0)
                            ablation_scores[f'giou50_dropped_{expert_to_drop}'] = giou_abl
                    
                    # Log the results
                    ablation_log_str = " | ".join([f"{k}: {v:.3f}" for k,v in ablation_scores.items()])
                    logger.info(f"Ablation Results (GIOU@50): {ablation_log_str}")
                    if wandb.run:
                        wandb.log({f"Ablation/{k}": v for k, v in ablation_scores.items()}, step=epoch_idx)

                except Exception as e:
                    logger.error(f"Failed to run ablation check: {e}", exc_info=True)



            # Logging
            logger.info(f"T{trial.number} F{fold_id} E{epoch_idx+1}/{epochs} | "
                       f"Tr L:{train_results['loss']:.3f} IOU@.25:{train_results['iou_025']:.3f} | "
                       f"V L:{val_results['loss']:.3f} IOU@.25:{val_results['iou_025']:.3f} | "
                       f"Time:{epoch_duration:.1f}s")

            # WandB logging
            log_data_wandb = {
                'Epoch': epoch_idx + 1,
                'Train/Loss_epoch': train_results['loss'],
                'Train/IOU_025_epoch': train_results['iou_025'],
                'Train/IOU_050_epoch': train_results['iou_050'],
                'Train/GIOU_025_epoch': train_results['giou_025'],
                'Train/GIOU_050_epoch': train_results['giou_050'],
                'Validation/Loss': val_results['loss'],
                'Validation/IOU_025': val_results['iou_025'],
                'Validation/IOU_050': val_results['iou_050'],
                'Validation/GIOU_025': val_results['giou_025'],
                'Validation/GIOU_050': val_results['giou_050'],
                'Epoch Time (s)': epoch_duration,
                'Learning Rate': optimizer.param_groups[0]['lr'],
            }
            wandb.log(log_data_wandb)

            # TensorBoard logging
            writer.add_scalar('Loss/Train_epoch', train_results['loss'], epoch_idx)
            writer.add_scalar('IOU_025/Train_epoch', train_results['iou_025'], epoch_idx)
            writer.add_scalar('Loss/Validation_epoch', val_results['loss'], epoch_idx)
            writer.add_scalar('IOU_025/Validation_epoch', val_results['iou_025'], epoch_idx)

            # Model saving
            if primary_val_iou > best_val_iou_for_trial:
                best_val_iou_for_trial = primary_val_iou
                lr_str = f"{learning_rate:.1e}".replace('.', 'p')
                model_filename = f'{args.model}_trial_{trial.number}_fold_{fold_id}_ep_{epoch_idx+1:02d}_giou050_{primary_val_iou:.4f}_lr_{lr_str}_bs_{batch_size}.pth'
                current_model_path = os.path.join(trial_model_out_dir, model_filename)
                
                model_to_save = network.module if isinstance(network, nn.DataParallel) else network
                torch.save(model_to_save.state_dict(), current_model_path)
                
                best_model_path_for_trial = current_model_path
                logger.info(f"T{trial.number} E{epoch_idx+1}: New best model saved with Val GIoU@0.50: {primary_val_iou:.4f} at {current_model_path}")

                wandb.summary.update({'best_val_iou_this_trial': best_val_iou_for_trial})
                trial.set_user_attr("best_model_path_for_trial", best_model_path_for_trial)
                trial.set_user_attr("best_iou_for_trial", best_val_iou_for_trial)

            # Early stopping at high performance
            if primary_val_iou >= 0.85:
                logger.info(f"🎯 Early stopping: Val GIoU@0.50 {primary_val_iou:.3f} >= 85% target!")
                break

            # Optuna pruning
            trial.report(primary_val_iou, epoch_idx)
            if trial.should_prune():
                logger.warning(f"Trial {trial.number} (Fold {fold_id}) pruned at epoch {epoch_idx+1}")
                wandb.summary['state'] = 'pruned'
                raise optuna.exceptions.TrialPruned()

        logger.info(f"Trial {trial.number} (Fold {fold_id}) finished. Best Val GIoU@0.50: {best_val_iou_for_trial:.4f}")
        wandb.summary.update({'state': 'completed'})
        return best_val_iou_for_trial

    except optuna.exceptions.TrialPruned:
        raise
    except Exception as e:
        logger.error(f"Error in trial {trial.number} (Fold {fold_id}): {str(e)}", exc_info=True)
        if wandb.run: 
            wandb.summary.update({'state': 'failed', 'error_message': str(e)})
        return -1.0 
    finally:
        if writer: 
            writer.close()
        if wandb.run: 
            wandb.finish(quiet=True)
        gc.collect()
        if torch.cuda.is_available(): 
            torch.cuda.empty_cache()


def get_ground_truth_grasps(dataset, img_id):
    """Get ground truth grasps for image ID."""
    # Handle Subset datasets
    current_dataset = dataset
    while hasattr(current_dataset, 'dataset'):
        current_dataset = current_dataset.dataset
    
    item = current_dataset.get_by_id(img_id)
    if hasattr(item, 'grasp_arr'):
        return item.grasp_arr
    else:
        return current_dataset.get_grasps(img_id)

def _metric_containers():
    """Create empty metric containers."""
    return dict(
        loss             = 0.,
        iou_025_correct  = 0, iou_025_failed  = 0,
        iou_050_correct  = 0, iou_050_failed  = 0,
        giou_025_correct = 0, giou_025_failed = 0,
        giou_050_correct = 0, giou_050_failed = 0
    )

def _update_metric_dict(m, key, inc=1): 
    """Update metric dictionary."""
    m[key] += inc


# def get_optimizer_params(net, epoch_idx, base_lr, warmup_epochs=3):
#     """Get optimizer parameters with optional router warmup."""
#     if epoch_idx < warmup_epochs:
#         # Router warmup: boost router learning rate
#         router_params = list(net.router.parameters())
#         other_params = [p for n, p in net.named_parameters() 
#                        if not n.startswith('router.')]
#         return [
#             {'params': router_params, 'lr': base_lr * 2.0},  # 2x boost
#             {'params': other_params, 'lr': base_lr}
#         ]
#     return [{'params': net.parameters(), 'lr': base_lr}]

# In get_optimizer_params() function
def get_optimizer_params(net, epoch_idx, base_lr, warmup_epochs=3):
    """
    Get optimizer parameters with optional router warmup.
    This version is robust and works for both old and new ensemble models.
    """
    if epoch_idx < warmup_epochs:
        router_param_names = []
        router_params = []
        other_params = []

        # Find all parameters related to any 'router' component
        for name, param in net.named_parameters():
            if 'router' in name.lower():
                router_params.append(param)
                router_param_names.append(name)
            else:
                other_params.append(param)
        
        if not router_params:
            # Fallback for models without explicit router components
            logger.warning("No 'router' components found for warmup, applying standard LR.")
            return [{'params': net.parameters(), 'lr': base_lr}]

        logger.info(f"Applying LR boost to {len(router_param_names)} router parameters.")
        return [
            {'params': router_params, 'lr': base_lr * 2.0},  # 2x boost for router parts
            {'params': other_params, 'lr': base_lr}
        ]
        
    # After warmup, train all parameters with the same LR
    return [{'params': net.parameters(), 'lr': base_lr}]

from utils.dataset_processing import grasp 
import matplotlib.pyplot as plt
def visualize_all_networks_composite(
    image_tensor,
    pred_maps_dict,
    gt_grasps,
    img_id,
    epoch,
    batch_id,
    device,
    save_dir="./CBAM_composite_grasp_visualizations_sanity_check_v7"
):
    """
    Visualizes predicted and GT grasps for GG-CNN, GR-CNN, GP-NN, and Ensemble in a 2x2 grid.
    """
    from utils.dataset_processing import grasp

    os.makedirs(save_dir, exist_ok=True)

    img_np = image_tensor.detach().cpu().numpy()
    if img_np.shape[0] == 4:  # Drop depth if present
        img_np = img_np[1:]
    img_np = img_np.transpose(1, 2, 0)
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

    networks = ['ggcnn', 'gpnn', 'grcnn', 'ensemble']
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()

    for idx, net in enumerate(networks):
        ax = axes[idx]
        ax.imshow(img_np)
        ax.set_title(net.upper(), fontsize=10)

        # GT Grasp Rectangles (green/yellow)
        for gt in gt_grasps:
            if hasattr(gt, 'points'):
                pts = gt.points()
                ax.plot([pts[0, 1], pts[3, 1]], [pts[0, 0], pts[3, 0]], color='green')
                ax.plot([pts[1, 1], pts[2, 1]], [pts[1, 0], pts[2, 0]], color='green')
                ax.plot([pts[0, 1], pts[1, 1]], [pts[0, 0], pts[1, 0]], color='yellow')
                ax.plot([pts[2, 1], pts[3, 1]], [pts[2, 0], pts[3, 0]], color='yellow')

        # Predicted Grasp Rectangles (red/blue)
        try:
            pred_grasps = grasp.detect_grasps(pred_maps_dict[net]['q'], pred_maps_dict[net]['ang'], pred_maps_dict[net]['width'], no_grasps=2)
            for pred in pred_grasps:
                pts = pred.as_gr.points
                ax.plot([pts[0, 1], pts[3, 1]], [pts[0, 0], pts[3, 0]], color='red')
                ax.plot([pts[1, 1], pts[2, 1]], [pts[1, 0], pts[2, 0]], color='red')
                ax.plot([pts[0, 1], pts[1, 1]], [pts[0, 0], pts[1, 0]], color='blue')
                ax.plot([pts[2, 1], pts[3, 1]], [pts[2, 0], pts[3, 0]], color='blue')
        except Exception as e:
            print(f"⚠️ Could not visualize {net} for img {img_id}: {e}")

        ax.axis('off')

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"ep{epoch}_b{batch_id}_id{img_id}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"✅ Saved composite image: {out_path}")

# ──────────────────────────────────────────────────────────────────────────────
# TRAINING FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

def train_epoch(
        epoch_idx: int,
        total_epochs: int,
        net: nn.Module,
        train_loader,
        optimizer,
        adapted_experts: dict,
        ggcnn_model, grcnn_model, gpnn_model,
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
    
    for name, expert in adapted_experts.items():
        expert.eval()
        for p in expert.parameters(): 
            p.requires_grad = False
        
        trainable_params = sum(1 for p in expert.parameters() if p.requires_grad)
        if trainable_params > 0:
            raise RuntimeError(f"❌ Expert {name} has {trainable_params} trainable parameters!")
    logger.info(f"✅ Epoch {epoch_idx+1}: All experts confirmed frozen and in eval mode")

    metrics = _metric_containers()
    total_samples = 0
    max_batches = batches_per_epoch if batches_per_epoch else len(train_loader)
    # Default: compute metrics on ~10% of batches for efficiency
    if metric_freq is None or metric_freq <= 0:
        metric_freq = max(1, max_batches // 10)
    
    global_step = epoch_idx * len(train_loader)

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
        expert_models = {0: ('GG-CNN', ggcnn_model), 1: ('GR-CNN', grcnn_model), 2: ('GP-NN', gpnn_model)}
        num_experts = len(expert_models)
        expert_outputs = torch.zeros(batch_size, num_experts, 3, 300, 300, device=device)

        with torch.no_grad():
            for e_idx, (name, model) in expert_models.items():
                if model is None:
                    continue
                model.eval()

                try:
                    expert_loss = model.module.compute_loss(x, y) if isinstance(model, nn.DataParallel) else model.compute_loss(x, y)
                    q_out_e, ang_out_e, w_out_e = post_process_output(
                        expert_loss['pred']['pos'].detach(),
                        expert_loss['pred']['cos'].detach(),
                        expert_loss['pred']['sin'].detach(),
                        expert_loss['pred']['width'].detach()
                    )
                    
                    for j in range(batch_size):
                        expert_outputs[j, e_idx, 0] = torch.from_numpy(q_out_e[j]).to(device)
                        expert_outputs[j, e_idx, 1] = torch.from_numpy(ang_out_e[j]).to(device)
                        expert_outputs[j, e_idx, 2] = torch.from_numpy(w_out_e[j]).to(device)

                except Exception as e:
                    logger.error(f"E{epoch_idx+1} B{batch_id}: Error in {name} loss computation: {e}")
                    continue


        with torch.cuda.amp.autocast(enabled=use_amp):
            model_instance = net.module if isinstance(net, nn.DataParallel) else net

            with torch.no_grad():
                model_instance.set_training_step(global_step)
                expert_features_dict = {}
                for name, expert in adapted_experts.items():
                    expert_features_dict[name] = expert.get_features(x)
            
            # if batch_id % 50 == 0: # Or whatever condition you prefer
            #     logger.info("--- Diagnosing Raw Expert Feature Statistics ---")
            #     for name, features in expert_features_dict.items():
            #         mean_val = features.mean().item()
            #         std_val = features.std().item()
            #         logger.info(f"  Expert '{name}': Mean={mean_val:+.4f}, Std Dev={std_val:.4f}")
            #     logger.info("-------------------------------------------------")

            # if args: # Only apply if args is provided
            #     apply_sanity_check(expert_features_dict, args.sanity_check)

            loss_dict = model_instance.compute_loss(
                x_rgbd=x, 
                y_true=y, 
                adapted_experts=adapted_experts,
                expert_features_dict=expert_features_dict,
                epoch=epoch_idx, 
                total_epochs=total_epochs,
                **hyperparams_for_pass
            )
            loss = loss_dict['loss']

        if not torch.isfinite(loss):
            continue

        # Backward pass
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()


        # Accumulate loss
        metrics['loss'] += loss.item() * batch_size
        total_samples += batch_size

        # Periodic metric calculation (for efficiency)
        if batch_id % metric_freq == 0:
            with torch.no_grad():
                # Post-process predictions
                q_out, ang_out, w_out = post_process_output(
                    loss_dict['pred']['pos'].detach(),
                    loss_dict['pred']['cos'].detach(),
                    loss_dict['pred']['sin'].detach(),
                    loss_dict['pred']['width'].detach()
                )
                
                # Calculate metrics for each sample in batch
                for i in range(batch_size):
                    img_id = didx[i].item()
                    
                    try:
                        grasps = get_ground_truth_grasps(train_loader.dataset, img_id)
                        # Experts Outputs 
                        for e in range(num_experts):
                            q_e = expert_outputs[i, e, 0].detach().cpu().numpy()
                            ang_e = expert_outputs[i, e, 1].detach().cpu().numpy()
                            width_e = expert_outputs[i, e, 2].detach().cpu().numpy()
                            iou_expert_025 = evaluation.calculate_iou_match(q_e, ang_e, grasps, no_grasps=2, grasp_width=width_e, iou=0.25)
                            iou_expert_050 = evaluation.calculate_iou_match(q_e, ang_e, grasps, no_grasps=2, grasp_width=width_e, iou=0.50)
                            ang_batch = np.zeros((batch_size, 300, 300))
                            q_batch = np.zeros((batch_size, 300, 300))  
                            w_batch = np.zeros((batch_size, 300, 300))

                            ang_batch[i] = ang_e
                            q_batch[i] = q_e
                            w_batch[i] = width_e
                            giou_dict_expert = calculate_giou(
                            img_id, i, ang_batch, q_batch, w_batch, grasps, device, giou_thresholds=[0.25, 0.50]
                            )
                            giou_expert_025 = giou_dict_expert.get(0.25, False)
                            giou_expert_050 = giou_dict_expert.get(0.50, False)
                            expert_names = ['GG-CNN', 'GR-CNN', 'GP-NN']
                            expert_name = expert_names[e]
                            logger.info(f"[Expert {expert_name} for image {img_id}] IOU@0.25: {iou_expert_025}, IOU@0.50: {iou_expert_050}")
                            logger.info(f"[Expert {expert_name} for image {img_id}] GIOU@0.25: {giou_expert_025}, GIOU@0.50: {giou_expert_050}")
                        
                        # IOU calculations
                        iou025 = evaluation.calculate_iou_match(
                            q_out[i], ang_out[i], grasps, no_grasps=2, 
                            grasp_width=w_out[i], iou=0.25)
                        iou050 = evaluation.calculate_iou_match(
                            q_out[i], ang_out[i], grasps, no_grasps=2, 
                            grasp_width=w_out[i], iou=0.50)

                        # GIOU calculations
                        giou_dict = calculate_giou(
                            img_id, i, ang_out, q_out, w_out, grasps, device,
                            giou_thresholds=[0.25, 0.50])

                        # Update metrics
                        _update_metric_dict(metrics,
                            'iou_025_correct' if iou025 else 'iou_025_failed')
                        _update_metric_dict(metrics,
                            'iou_050_correct' if iou050 else 'iou_050_failed')
                        _update_metric_dict(metrics,
                            'giou_025_correct' if giou_dict.get(0.25, False) else 'giou_025_failed')
                        _update_metric_dict(metrics,
                            'giou_050_correct' if giou_dict.get(0.50, False) else 'giou_050_failed')
                        logger.info(f"[Ensemble for image {img_id}] IOU@0.25: {iou025}, IOU@0.50: {iou050}")
                        logger.info(f"[Ensemble for image {img_id}] GIOU@0.25: {giou_dict.get(0.25, False)}, GIOU@0.50: {giou_dict.get(0.50, False)}")


                        save_dir_ = os.path.join(args.out_dir, "saved_images") if hasattr(args, 'out_dir') else "./composite_visualizations"
                        os.makedirs(save_dir_, exist_ok=True)

                        visualize_all_networks_composite(
                            image_tensor=x[i],
                            pred_maps_dict={
                                'ggcnn': {
                                    'q': expert_outputs[i, 0, 0].detach().cpu().numpy(),
                                    'ang': expert_outputs[i, 0, 1].detach().cpu().numpy(),
                                    'width': expert_outputs[i, 0, 2].detach().cpu().numpy()
                                },
                                'grcnn': {
                                    'q': expert_outputs[i, 1, 0].detach().cpu().numpy(),
                                    'ang': expert_outputs[i, 1, 1].detach().cpu().numpy(),
                                    'width': expert_outputs[i, 1, 2].detach().cpu().numpy()
                                },
                                'gpnn': {
                                    'q': expert_outputs[i, 2, 0].detach().cpu().numpy(),
                                    'ang': expert_outputs[i, 2, 1].detach().cpu().numpy(),
                                    'width': expert_outputs[i, 2, 2].detach().cpu().numpy()
                                },
                                'ensemble': {
                                    'q': q_out[i],
                                    'ang': ang_out[i],
                                    'width': w_out[i]
                                }
                            },
                            gt_grasps=grasps,
                            img_id=didx[i].item(),
                            epoch=epoch_idx + 1,
                            batch_id=batch_id,
                            device=device,
                            save_dir=save_dir_
                        )

                    except Exception as e:
                        # On error, count as failed
                        logger.info(f"[TRAIN METRIC ERROR] img_id {img_id}: {e}")
                        _update_metric_dict(metrics, 'iou_025_failed')
                        _update_metric_dict(metrics, 'iou_050_failed')
                        _update_metric_dict(metrics, 'giou_025_failed')
                        _update_metric_dict(metrics, 'giou_050_failed')

        # Update progress bar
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


def setup_expert_adapters(ggcnn_model, grcnn_model, gpnn_model, device):
    """
    Setup expert adapters for feature extraction and move them to the correct device.
    """

    GRCNN_FEAT_LAYER = 'res5'
    GGCNN_FEAT_LAYER = 'conv3'    
    GPNN_FEAT_LAYER = '_head.2'

    adapted_experts = {}
    
    if grcnn_model:
        adapter_gr = ExpertAdapter(grcnn_model, GRCNN_FEAT_LAYER)
        adapted_experts['gr'] = adapter_gr.to(device)
        logger.info(f"GRCNN wrapped with ExpertAdapter on layer '{GRCNN_FEAT_LAYER}' and moved to {device}")
    
    if ggcnn_model:
        adapter_gg = ExpertAdapter(ggcnn_model, GGCNN_FEAT_LAYER)
        adapted_experts['gg'] = adapter_gg.to(device)
        logger.info(f"GGCNN wrapped with ExpertAdapter on layer '{GGCNN_FEAT_LAYER}' and moved to {device}")
    
    if gpnn_model:
        adapter_gp = ExpertAdapter(gpnn_model, GPNN_FEAT_LAYER)
        adapted_experts['gp'] = adapter_gp.to(device)
        logger.info(f"GPNN wrapped with ExpertAdapter on layer '{GPNN_FEAT_LAYER}' and moved to {device}")
    
    if len(adapted_experts) < 3:
        logger.error(f"Only {len(adapted_experts)}/3 experts were successfully wrapped")
        raise ValueError("Ensemble requires all three experts")
    
    return adapted_experts

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Grasping Models with Optuna and Logging")
    parser.add_argument('--out-dir', type=str, default='./trained_models_optuna', help='Base output directory for models from Optuna trials')
    parser.add_argument('--log-base-dir', type=str, default='./run_logs', help='Base directory for all logs')
    parser.add_argument('--dataset-path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--model', type=str, default='HiFormer', help='Model architecture name')
    parser.add_argument('--n-trials-per-fold', type=int, default=1, help='Number of Optuna trials per fold')
    parser.add_argument('--net-type', type=str, default='ensemble', choices=['ensemble', 'expert'], help='Type of network')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--images-per-object', type=int, default=5, help='Images per object for fallback splitting logic')
    parser.add_argument('--n-folds', type=int, default=2, help='Number of K-Folds')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--use-amp', action='store_true', help='Enable Automatic Mixed Precision')
    parser.add_argument('--sanity-check', type=str, default='garbage_features', choices=['garbage_features', 'zero_features', 'single_expert_gr', 'single_expert_gg', 'single_expert_gp'], help='Run a sanity check by corrupting expert features.')
    parser.add_argument('--train-split-ratio', type=float, default=0.8, help='Ratio for train+val vs test split (e.g., 0.8 means 80%% train+val, 20%% test)')
    parser.add_argument('--min-epochs-trial', type=int, default=5, help='Min epochs for an Optuna trial if not fixed')
    parser.add_argument('--max-epochs-trial', type=int, default=30, help='Max epochs for an Optuna trial if not fixed')
    parser.add_argument('--train-metric-freq', type=int, default=None, help='Frequency (batches) to compute metrics during training. 0=disable, None=~10%% of batches.')
    parser.add_argument('--fixed-lr', type=float, default=None, help='Fix LR, skip Optuna suggestion')
    parser.add_argument('--fixed-bs', type=int, default=2, help='Fix Batch Size, skip Optuna suggestion')
    parser.add_argument('--fixed-epochs', type=int, default=None, help='Fix Epochs, skip Optuna suggestion')
    
    # Add any other arguments your specific models or datasets might need, e.g.
    # parser.add_argument('--jacquard-output-size', type=int, default=300, help='Output size for Jacquard dataset preprocessing')

    args = parser.parse_args()

    curr_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.log_base_dir, exist_ok=True)
    setup_logging(args, curr_time)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Script started: {curr_time}, Device: {device}, PyTorch: {torch.__version__}")
    logger.info(f"Arguments: {vars(args)}")
    logger.info("Loading dataset...")
    try:
        if args.net_type == 'ensemble':
            full_dataset = JacquardDataset(args.dataset_path, output_size=(300, 300), dep=True, rgb=True)
            expert_configs = {
                'GGCNN': {
                    'model_name': 'GGCNN',
                    'weight_path': '/home/vmullur/enlearning/mer_lab/ros_ws/src/projects/ensemble_learning/Experts/Generative/pretrained_weights/jacquard/depth/epoch_34_iou_0.89'
                },
                'GRCNN': {
                    'model_name': 'GRCNN', 
                    'weight_path': '/home/vmullur/enlearning/mer_lab/ros_ws/src/projects/ensemble_learning/Experts/Residual/trained-models/jacquard-rgbd-grconvnet3-drop0-ch32/epoch_48_iou_0.93'
                },
                'GPNN': {
                    'model_name': 'GPNN',
                    'weight_path': '/home/vmullur/enlearning/mer_lab/ros_ws/src/projects/ensemble_learning/Experts/GPNN/pretrained_models/jacquard/epoch_48_iou_0.75'
                }
            }

            # Load GGCNN model
            try:
                logger.info(f"Loading GGCNN from: {expert_configs['GGCNN']['weight_path']}")
                if expert_configs['GGCNN']['weight_path'].endswith('.pth'):
                    logger.info("Detected '.pth' file – loading GGCNN as state_dict and creating model.")
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None)
                    state_dict = torch.load(expert_configs['GGCNN']['weight_path'], map_location=device)
                    if any(k.startswith('module.') for k in state_dict.keys()):
                        from collections import OrderedDict
                        new_state_dict = OrderedDict()
                        for k, v in state_dict.items():
                            new_state_dict[k.replace('module.', '')] = v
                        state_dict = new_state_dict
                    ggcnn_model.load_state_dict(state_dict)
                    logger.info(f"GGCNN loaded successfully as state_dict.")
                else:
                    ggcnn_model = torch.load(expert_configs['GGCNN']['weight_path'], map_location=device, weights_only=False)
                    logger.info(f"GGCNN loaded successfully as full model.")

                # With this:
                if expert_configs['GGCNN']['weight_path'].endswith('.pth'):
                    logger.info("Detected '.pth' file – loading GGCNN as state_dict and creating model.")
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None)
                    state_dict = torch.load(expert_configs['GGCNN']['weight_path'], map_location=device)
                    if any(k.startswith('module.') for k in state_dict.keys()):
                        from collections import OrderedDict
                        new_state_dict = OrderedDict()
                        for k, v in state_dict.items():
                            new_state_dict[k.replace('module.', '')] = v
                        state_dict = new_state_dict
                    ggcnn_model.load_state_dict(state_dict)
                    logger.info(f"GGCNN loaded successfully as state_dict.")
                else:
                    # Create new model and load weights instead of loading full model
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None)
                    loaded_model = torch.load(expert_configs['GGCNN']['weight_path'], map_location=device, weights_only=False)
                    ggcnn_model.load_state_dict(loaded_model.state_dict())
                    logger.info(f"GGCNN loaded successfully as full model.")
                ggcnn_model = ggcnn_model.to(device)
            except Exception as e:
                logger.error(f"Failed to load GGCNN: {e}", exc_info=True)
                logger.warning("GGCNN will be set to None - performance will be poor!")
                ggcnn_model = None

            # Load GRCNN model
            try:
                logger.info(f"Loading GRCNN from: {expert_configs['GRCNN']['weight_path']}")
                if os.path.exists(expert_configs['GRCNN']['weight_path']):
                    if expert_configs['GRCNN']['weight_path'].endswith('.pth'):
                        logger.info("Detected '.pth' file – loading GRCNN as state_dict and creating model.")
                        grcnn_model = create_model(expert_configs['GRCNN']['model_name'], 4, 300, 300, logger, adapted_experts=None)
                        state_dict = torch.load(expert_configs['GRCNN']['weight_path'], map_location=device)
                        if any(k.startswith('module.') for k in state_dict.keys()):
                            from collections import OrderedDict
                            new_state_dict = OrderedDict()
                            for k, v in state_dict.items():
                                new_state_dict[k.replace('module.', '')] = v
                            state_dict = new_state_dict
                        grcnn_model.load_state_dict(state_dict)
                        logger.info(f"GRCNN loaded successfully as state_dict.")
                    else:
                        grcnn_model = torch.load(expert_configs['GRCNN']['weight_path'], map_location=device, weights_only=False)
                        logger.info(f"GRCNN loaded successfully as full model.")
                    
                    grcnn_model = grcnn_model.to(device)
                    grcnn_model.eval()
                    logger.info(f"GRCNN loaded successfully and set to evaluation mode.")
                else:
                    logger.error(f"GRCNN weight file not found: {expert_configs['GRCNN']['weight_path']}")
                    grcnn_model = None
            except Exception as e:
                logger.error(f"Failed to load GRCNN: {e}", exc_info=True)
                logger.warning("GRCNN will be set to None - performance will be poor!")
                grcnn_model = None

            # Load GPNN model
            try:
                logger.info(f"Loading GPNN from: {expert_configs['GPNN']['weight_path']}")
                if os.path.exists(expert_configs['GPNN']['weight_path']):
                    if expert_configs['GPNN']['weight_path'].endswith('.pth'):
                        logger.info("Detected '.pth' file – loading GPNN as state_dict and creating model.")
                        gpnn_model = create_model(expert_configs['GPNN']['model_name'], 4, 300, 300, logger, adapted_experts=None)
                        state_dict = torch.load(expert_configs['GPNN']['weight_path'], map_location=device)
                        if any(k.startswith('module.') for k in state_dict.keys()):
                            from collections import OrderedDict
                            new_state_dict = OrderedDict()
                            for k, v in state_dict.items():
                                new_state_dict[k.replace('module.', '')] = v
                            state_dict = new_state_dict
                        gpnn_model.load_state_dict(state_dict)
                        logger.info(f"GPNN loaded successfully as state_dict.")
                    else:
                        gpnn_model = torch.load(expert_configs['GPNN']['weight_path'], map_location=device, weights_only=False)
                        logger.info(f"GPNN loaded successfully as full model.")
                    
                    gpnn_model = gpnn_model.to(device)
                    gpnn_model.eval()
                    logger.info(f"GPNN loaded successfully and set to evaluation mode.")
                else:
                    logger.error(f"GPNN weight file not found: {expert_configs['GPNN']['weight_path']}")
                    gpnn_model = None
            except Exception as e:
                logger.error(f"Failed to load GPNN: {e}", exc_info=True)
                logger.warning("GPNN will be set to None - performance will be poor!")
                gpnn_model = None

            # Check how many experts loaded successfully
            loaded_experts = [name for name, model in [('GGCNN', ggcnn_model), ('GRCNN', grcnn_model), ('GPNN', gpnn_model)] if model is not None]
            failed_experts = [name for name, model in [('GGCNN', ggcnn_model), ('GRCNN', grcnn_model), ('GPNN', gpnn_model)] if model is None]
            
            logger.info(f"Successfully loaded experts: {loaded_experts}")
            if failed_experts:
                logger.warning(f"Failed to load experts: {failed_experts}")
            
            if len(loaded_experts) == 0:
                logger.error("No expert models loaded successfully. Cannot proceed.")
                sys.exit(1)
            elif len(loaded_experts) < 3:
                logger.warning(f"Only {len(loaded_experts)}/3 experts loaded. Continuing with available experts.")

            adapted_experts = setup_expert_adapters(ggcnn_model, grcnn_model, gpnn_model, device)
            logger.info("Expert adapters created successfully")

        elif args.net_type == 'expert':
            # Pass relevant args to JacquardDataset, e.g., output_size
            # output_size = getattr(args, 'jacquard_output_size', 300) # Example
            full_dataset = JacquardDataset(args.dataset_path, output_size=(300, 300), dep=True, rgb=True) #, output_size=output_size)
        else:
            raise ValueError(f"Invalid network type '{args.net_type}'")
        logger.info(f"Dataset loaded: {type(full_dataset).__name__}, Samples: {len(full_dataset)}")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}", exc_info=True); sys.exit(1)

    logger.info("Creating data splits...")
    test_indices, fold_splits = create_data_splits(
        full_dataset, train_split=args.train_split_ratio, seed=args.seed,
        images_per_object=args.images_per_object, n_folds=args.n_folds
    )

    if not fold_splits: logger.error("No K-Fold splits generated. Cannot proceed."); sys.exit(1)
    test_dataset = Subset(full_dataset, test_indices) if test_indices else None
    logger.info(f"Data splits: Test samples: {len(test_dataset) if test_dataset else 0}, Folds: {len(fold_splits)}")
    # idx = 0
    # logger.info(full_dataset.col_imgs[idx])
    # logger.info(full_dataset.get_object_id_for_split(idx))
    # # Quick sanity check
    # train_set = set(range(len(full_dataset))) - set(test_indices)
    # overlap = 0
    # for tidx in test_indices:
    #     # real object id from file name, e.g. '000123'
    #     obj_id = full_dataset.get_object_id_for_split(tidx)
    #     # does this object also appear in train?
    #     for tr in train_set:
    #         if full_dataset.get_object_id_for_split(tr) == obj_id:
    #             overlap += 1
    #             break
    # logger.info(f"Images whose real object also appears in train: {overlap} / {len(test_indices)}")

    study_name_prefix = f"{args.model}_{args.net_type}_{curr_time}"
    db_path = os.path.join(args.log_base_dir, "optuna_studies")
    os.makedirs(db_path, exist_ok=True)
    storage_name = f"sqlite:///{os.path.join(db_path, study_name_prefix + '.db')}"
    logger.info(f"Optuna study storage: {storage_name}")

    import pickle
    splits_save_dir = os.path.join(args.log_base_dir, study_name_prefix)
    os.makedirs(splits_save_dir, exist_ok=True)
    splits_filename = os.path.join(splits_save_dir, "data_splits.pkl")
    splits_to_save = {
        'test_indices': test_indices,
        'fold_splits': fold_splits,
        'train_split_ratio': args.train_split_ratio,
        'seed': args.seed,
        'images_per_object': args.images_per_object,
        'n_folds': args.n_folds
    }
    with open(splits_filename, 'wb') as f:
        pickle.dump(splits_to_save, f)
    logger.info(f"Data splits saved to {splits_filename}")
    
    study = optuna.create_study(
        study_name=study_name_prefix, direction="maximize",
        storage=storage_name, load_if_exists=True, # Allows resuming
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=max(1, args.min_epochs_trial // 2), interval_steps=1)
    )

    logger.info(f"Starting/Resuming Optuna study: {study_name_prefix} ({args.n_trials_per_fold} trials/fold for {len(fold_splits)} folds).")

    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        current_fold_id = fold_idx + 1
        logger.info(f"\n──────── Fold {current_fold_id}/{len(fold_splits)} ────────")
        if not train_idx or not val_idx:
            logger.warning(f"Fold {current_fold_id} has empty train ({len(train_idx)}) or val ({len(val_idx)}) indices. Skipping."); continue

        train_dataset_fold = Subset(full_dataset, train_idx)
        val_dataset_fold = Subset(full_dataset, val_idx)
        logger.info(f"Fold {current_fold_id}: Train: {len(train_dataset_fold)}, Val: {len(val_dataset_fold)}")

        # Check if this fold has already been processed sufficiently in a resumed study
        # This is a simple check; more sophisticated logic might be needed for partial completion.
        completed_trials_for_fold = [
            t for t in study.trials 
            if t.user_attrs.get("fold_id") == current_fold_id and t.state == optuna.trial.TrialState.COMPLETE
        ]
        if len(completed_trials_for_fold) >= args.n_trials_per_fold:
            logger.info(f"Fold {current_fold_id} already has {len(completed_trials_for_fold)} completed trials (target: {args.n_trials_per_fold}). Skipping Optuna optimize for this fold.")
            continue
        
        remaining_trials_for_fold = args.n_trials_per_fold - len(completed_trials_for_fold)
        if remaining_trials_for_fold <= 0: # Should be caught by above, but safety.
            logger.info(f"Fold {current_fold_id} has enough trials. Skipping.")
            continue
        
        # adapted_experts = setup_expert_adapters(ggcnn_model, grcnn_model, gpnn_model, device)
        logger.info(f"Optimizing {remaining_trials_for_fold} trials for Fold {current_fold_id}.")
        objective_with_args = lambda trial_obj: objective(trial_obj, train_dataset_fold, val_dataset_fold, args, study_name_prefix, device, 
                                                            current_fold_id, ggcnn_model, grcnn_model, gpnn_model, adapted_experts)   #, ggcnn_model, grcnn_model, gpnn_model
        
        try:
            # Timeout can be set per study.optimize call if needed (e.g., HPC job time limit per fold)
            # timeout_seconds = (120 * 3600) // args.n_folds # Example: distribute total time
            study.optimize(objective_with_args, n_trials=remaining_trials_for_fold, timeout=None) 
        except Exception as e:
            logger.error(f"Error during Optuna study for fold {current_fold_id}: {e}", exc_info=True)

    if not study.trials: logger.warning("No trials run in Optuna study."); sys.exit(1)

    logger.info("\n--- Optuna Study Completed Across All Folds ---")
    overall_best_model_path, best_trial_overall = None, None
    try:
        best_trial_overall = study.best_trial
        logger.info(f"Best Trial Overall: #{best_trial_overall.number}, Value (Val GIoU@0.50): {best_trial_overall.value:.4f}")
        logger.info(f"  Params: {best_trial_overall.params}")
        logger.info(f"  User Attrs: {best_trial_overall.user_attrs}")
        overall_best_model_path = best_trial_overall.user_attrs.get("best_model_path_for_trial")
        if overall_best_model_path: logger.info(f"  Best Model Path: {overall_best_model_path}")
        else: logger.warning("  'best_model_path_for_trial' not found in best trial's user_attrs.")
    except optuna.exceptions.OptunaError: logger.warning("No best trial found (e.g., all trials failed/pruned).")
    except ValueError: logger.warning("No trials in study, cannot determine best trial.")


    if overall_best_model_path and os.path.exists(overall_best_model_path) and best_trial_overall:
        logger.info("\n--- Evaluating Overall Best Model on Test Set ---")
        try:
            # Use a temporary DataLoader for shape inference if test_dataset is valid
            temp_loader_for_shape = None
            if test_dataset and len(test_dataset) > 0:
                temp_loader_for_shape = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)
            elif len(full_dataset) > 0: # Fallback to full_dataset for shape
                logger.warning("Test dataset empty or invalid, using full_dataset for model shape inference for test eval.")
                temp_loader_for_shape = DataLoader(full_dataset, batch_size=1, shuffle=False, num_workers=1)
            
            if not temp_loader_for_shape:
                raise ValueError("Cannot determine model input shape as both test and full datasets are problematic for test eval.")

            input_channels_test, img_height_test, img_width_test = get_model_input_details(temp_loader_for_shape, device)
            del temp_loader_for_shape; gc.collect()

            final_model_for_test = create_model(args.model, input_channels_test, img_height_test, img_width_test, logger, adapted_experts=adapted_experts)
            final_model_for_test.load_state_dict(torch.load(overall_best_model_path, map_location=device))
            
            if torch.cuda.device_count() > 1 and not isinstance(final_model_for_test, nn.DataParallel) :
                final_model_for_test = nn.DataParallel(final_model_for_test)
            final_model_for_test = final_model_for_test.to(device)
            final_model_for_test.eval()

            if test_dataset and len(test_dataset) > 0:
                eval_bs = best_trial_overall.params.get('batch_size', args.fixed_bs if args.fixed_bs is not None else 16)
                test_loader = DataLoader(test_dataset, batch_size=eval_bs, shuffle=False, num_workers=0, pin_memory=False)
                logger.info(f"Test loader: {len(test_loader)} batches, BS: {eval_bs}")
                
                test_results = evaluate(
                    final_model_for_test, 0, 0, test_loader, adapted_experts, 
                    ggcnn_model, grcnn_model, gpnn_model, device, "final_test", args.use_amp
                )
                logger.info(f"Final Test Results (Model: {overall_best_model_path}):")
                logger.info(f"  Loss: {test_results['loss']:.4f}")
                logger.info(f"  IOU@0.25: {test_results['iou_025']:.4f}, IOU@0.50: {test_results['iou_050']:.4f}")
                logger.info(f"  GIoU@0.25: {test_results['giou_025']:.4f}, GIoU@0.50: {test_results['giou_050']:.4f}")
                eval_results_dir = os.path.join(args.log_base_dir, study_name_prefix, "test_results")
                os.makedirs(eval_results_dir, exist_ok=True)
                test_df_path = os.path.join(eval_results_dir, f"test_results_{args.model}_{curr_time}.csv")
                test_results['detailed_results_df'].to_csv(test_df_path, index=False)
                logger.info(f"Saved test evaluation DataFrame to {test_df_path}")
            
                if wandb.run: 
                    wandb.run.summary.update({
                        'overall_best_trial_num': best_trial_overall.number,
                        'overall_best_trial_value_iou': best_trial_overall.value,
                        'overall_best_model_path': overall_best_model_path,
                        'final_test_loss': test_results['loss'],
                        'final_test_iou_025': test_results['iou_025'],
                        'final_test_iou_050': test_results['iou_050'],
                        'final_test_giou_025': test_results['giou_025'],
                        'final_test_giou_050': test_results['giou_050']
                    })
            else:
                logger.warning("Test dataset is empty. Skipping final test set evaluation.")
            
            # Clean up model used for test evaluation to free memory if needed,
            # though we might reload it if shapes are identical for full dataset.
            # For simplicity, we'll re-create and load for full dataset eval.
            del final_model_for_test
            if 'test_loader' in locals(): del test_loader
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        except Exception as e:
            logger.error(f"Failed to load/evaluate best model on test set {overall_best_model_path}: {e}", exc_info=True)
            
        logger.info("\n--- Evaluating Overall Best Model on ENTIRE Full Dataset ---")
        if full_dataset and len(full_dataset) > 0:
            try:
                # Shape inference from full_dataset
                # This assumes the input shape for the model is consistent across all data.
                # If ExpertOutDataset concatenates features, its `get_model_input_details`
                # needs to correctly reflect the channel count from `full_dataset`.
                temp_loader_full = DataLoader(full_dataset, batch_size=1, shuffle=False, num_workers=0)
                input_channels_full, img_height_full, img_width_full = get_model_input_details(temp_loader_full, device)
                del temp_loader_full; gc.collect()

                # Re-create and load the model. This is safer if there's any doubt about
                # the state of the model object after test evaluation or if input shapes might differ.
                model_for_full_eval = create_model(args.model, input_channels_full, img_height_full, img_width_full, logger, adapted_experts=adapted_experts)
                model_for_full_eval.load_state_dict(torch.load(overall_best_model_path, map_location=device))

                if torch.cuda.device_count() > 1 and not isinstance(model_for_full_eval, nn.DataParallel):
                    model_for_full_eval = nn.DataParallel(model_for_full_eval)
                model_for_full_eval = model_for_full_eval.to(device)
                model_for_full_eval.eval()

                eval_bs_full = best_trial_overall.params.get('batch_size', args.fixed_bs if args.fixed_bs is not None else 16)
                full_dataset_loader = DataLoader(full_dataset, batch_size=eval_bs_full, shuffle=False, num_workers=0, pin_memory=False)
                logger.info(f"Full dataset loader for final evaluation: {len(full_dataset_loader)} batches, BS: {eval_bs_full}")

                full_dataset_eval_results = evaluate(
                    model_for_full_eval, 0, 0, full_dataset_loader, adapted_experts,
                    ggcnn_model, grcnn_model, gpnn_model, device, "final_full_dataset_eval", args.use_amp
                )
                logger.info(f"FINAL FULL DATASET Evaluation Results (Model: {overall_best_model_path}):")
                logger.info(f"  Loss: {full_dataset_eval_results['loss']:.4f}")
                logger.info(f"  IOU@0.25: {full_dataset_eval_results['iou_025']:.4f}, IOU@0.50: {full_dataset_eval_results['iou_050']:.4f}")
                logger.info(f"  GIoU@0.25: {full_dataset_eval_results['giou_025']:.4f}, GIoU@0.50: {full_dataset_eval_results['giou_050']:.4f}")
                full_df_path = os.path.join(eval_results_dir, f"full_dataset_results_{args.model}_{curr_time}.csv")
                full_dataset_eval_results['detailed_results_df'].to_csv(full_df_path, index=False)
                logger.info(f"Saved full dataset evaluation DataFrame to {full_df_path}")

                if wandb.run:
                  wandb.run.summary.update({
                  'final_full_dataset_loss': full_dataset_eval_results['loss'],
                  'final_full_dataset_iou_025': full_dataset_eval_results['iou_025'],
                  'final_full_dataset_iou_050': full_dataset_eval_results['iou_050'],
                  'final_full_dataset_giou_025': full_dataset_eval_results['giou_025'],
                  'final_full_dataset_giou_050': full_dataset_eval_results['giou_050'],
                  })
                
                del model_for_full_eval, full_dataset_loader
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()

            except Exception as e:
                logger.error(f"Failed to evaluate best model on the full dataset: {e}", exc_info=True)
        else:
            logger.warning("Full dataset is empty or None. Skipping final full dataset evaluation.")
        # --- END: NEW BLOCK FOR FULL DATASET EVALUATION ---

    else:
        logger.warning("Skipping final test set AND full dataset evaluation: No best model path/trial found or model file missing.")

    logger.info(f"--- Script Finished at {datetime.now().strftime('%Y%m%d_%H%M%S')} ---")

