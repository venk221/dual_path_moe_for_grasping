import argparse
import os
import sys
import logging
from datetime import datetime
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np
from collections import defaultdict
from sklearn.model_selection import KFold # Used by create_data_splits if splits file fails
import wandb # Optional: if you want to log to WandB
import gc
from tqdm import tqdm
import inspect # For create_model
import pandas as pd
from utils.dataset_processing import grasp 
import matplotlib.pyplot as plt
from torch.nn import DataParallel

# --- Your Dataset and Model Imports ---
# Ensure these paths are correct and modules exist
from Datasets.expert_out_alt_2 import ExpertOutDataset
from Datasets.jacquard import JacquardDataset
from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.weighted_model import FGWENN
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Unet_pp.Unet_3Plus import UNet_3Plus
from Ensembles.HiFormer.HiFormer import HiFormer # Ensure this path is correct
from Ensembles.TransUnet.networks.vit_seg_modeling import VisionTransformer as Trans_Vit, CONFIGS
from Experts.STAVSSMamba.unet.unet_stvit import UNet_STA_Mamba
from Experts.STA_Unet.unet.unet_stvit import UNet_STA
from Experts.Mamba.vmunet import VMUNet
from Experts.GPNN.model import GatedPixelCNN
from Experts.Generative.models.ggcnn import GGCNN
from Experts.Residual.inference.models.grconvnet import GenerativeResnet
from Ensembles.feature_ensemble.feature_ensembles_v2 import ImprovedOptimizedEnsemble, OptimizedFrozenExpertsEnsemble, ExpertAdapter, verify_expert_shapes
from Ensembles.feature_ensemble.feature_ensembles_v5 import CBAMEnsemble, ExpertAdapter, verify_expert_shapes, smoke_test_ensemble, setup_training_curriculum, create_ensemble

# --- Your Utility Function Imports ---
# Ensure these paths are correct and modules exist
from utils.dataset_processing import evaluation
from utils_giou import calculate_giou
from eval_utils import post_process_output, visualize_grasps
from utils.dataset_processing import grasp
torch.serialization.add_safe_globals([GGCNN, GenerativeResnet, GatedPixelCNN, HiFormer])
# --- Global Configuration ---
torch.backends.cudnn.benchmark = True
logger = logging.getLogger(__name__)

sys.path.append('Experts/Generative')
sys.path.append('Experts/Residual')
sys.path.append('Experts/GPNN')
sys.path.append('Ensembles/FullyGenerative')
sys.path.append('Ensembles/HiFormer')

# --- Helper Functions ---

def setup_logging_evaluation(base_log_dir, net_type, model_name, timestamp):
    """Sets up dedicated logging for an evaluation run."""
    specific_log_dir = os.path.join(base_log_dir, net_type, model_name, f"eval_{timestamp}")
    os.makedirs(specific_log_dir, exist_ok=True)
    log_filename = os.path.join(specific_log_dir, f"evaluation_report_{model_name}_{timestamp}.log")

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

    logger.info(f"Evaluation logging configured. Log file: {log_filename}")


def create_data_splits(dataset, train_split=0.9, seed=42, images_per_object=5, n_folds_for_val=5):
    """
    (This function is mainly a fallback if splits_file is not found or fails)
    Splits dataset into a fixed test set. `n_folds_for_val` is kept for signature consistency
    if this function was also used to generate K-Fold validation splits in training.
    For pure test set generation, KFold logic isn't strictly necessary if `n_folds_for_val` is 0 or 1.
    Returns test indices and (empty) fold_splits list.
    """
    logger.info(f"Fallback/Recompute: Creating data splits with train_split={train_split}, seed={seed}, images_per_object={images_per_object}")
    object_to_indices = defaultdict(list)

    for dataset_idx in range(len(dataset)):
        object_id = None
        try:
            if hasattr(dataset, 'get_object_id_for_split'):
                object_id = dataset.get_object_id_for_split(dataset_idx)
            elif isinstance(dataset, Subset) and hasattr(dataset.dataset, 'get_object_id_for_split'):
                original_idx = dataset.indices[dataset_idx] # Get original index from Subset
                object_id = dataset.dataset.get_object_id_for_split(original_idx)
            
            if object_id is None:
                object_id = dataset_idx // images_per_object
                if dataset_idx == 0:
                    logger.warning(f"Using fallback object ID logic (idx // {images_per_object}). "
                                   f"Ensure your dataset implements 'get_object_id_for_split(idx)' for robust splitting.")
            object_to_indices[object_id].append(dataset_idx)
        except Exception as e:
            logger.error(f"Could not determine object_id for index {dataset_idx}. Error: {e}. Using index as object_id.")
            object_to_indices[dataset_idx].append(dataset_idx) # Fallback to unique object per image

    all_object_ids = sorted(list(object_to_indices.keys()))
    if not all_object_ids:
        logger.error("No objects found from dataset based on ID logic. Splitting will fail.")
        return [], []

    np.random.seed(seed)
    # If objects were shuffled before splitting in training, replicate here:
    # np.random.shuffle(all_object_ids) # This needs to match training if it was done

    num_objects = len(all_object_ids)
    test_size_objects = int((1 - train_split) * num_objects)
    
    if num_objects > 0 and test_size_objects == 0 and (1-train_split) > 0:
        test_size_objects = 1 if num_objects > (n_folds_for_val if n_folds_for_val > 0 else 1) else 0
        logger.warning(f"Calculated test_size_objects is 0. Adjusted to {test_size_objects}.")
    if test_size_objects >= num_objects and num_objects > 0 : # Ensure we don't take all for test
        test_size_objects = max(0, num_objects - 1)
        logger.warning(f"Calculated test_size_objects {test_size_objects} is too large. Adjusted to {test_size_objects}.")

    # Standard way: test set from one end of (potentially shuffled) object IDs
    # train_val_ids_obj = all_object_ids[:-test_size_objects if test_size_objects > 0 else num_objects] # Not used for just test_indices
    test_ids_obj = all_object_ids[-test_size_objects:] if test_size_objects > 0 else []

    test_indices = sorted([i for oid in test_ids_obj for i in object_to_indices[oid]])
    
    # KFold logic for validation splits is not needed for this evaluation script's primary path.
    # Return empty fold_splits.
    return test_indices, []

def setup_expert_adapters(ggcnn_model, grcnn_model, gpnn_model, device):
    """
    Setup expert adapters for feature extraction.
    This is REQUIRED for OptimizedFrozenExpertsEnsemble.
    """
    
    # Define feature extraction layers for each expert
    GRCNN_FEAT_LAYER = 'res5'      # Adjust based on your model
    GGCNN_FEAT_LAYER = 'conv3'     # Adjust based on your model  
    GPNN_FEAT_LAYER = '_head.2'    # Adjust based on your model

    adapted_experts = {}
    
    if grcnn_model:
        adapted_experts['gr'] = ExpertAdapter(grcnn_model, GRCNN_FEAT_LAYER)
        logger.info(f"GRCNN wrapped with ExpertAdapter on layer '{GRCNN_FEAT_LAYER}'")
    
    if ggcnn_model:
        adapted_experts['gg'] = ExpertAdapter(ggcnn_model, GGCNN_FEAT_LAYER)
        logger.info(f"GGCNN wrapped with ExpertAdapter on layer '{GGCNN_FEAT_LAYER}'")
    
    if gpnn_model:
        adapted_experts['gp'] = ExpertAdapter(gpnn_model, GPNN_FEAT_LAYER)
        logger.info(f"GPNN wrapped with ExpertAdapter on layer '{GPNN_FEAT_LAYER}'")
    
    if len(adapted_experts) < 3:
        logger.error(f"Only {len(adapted_experts)}/3 experts were successfully wrapped")
        raise ValueError("OptimizedFrozenExpertsEnsemble requires all three experts")
    
    return adapted_experts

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

@torch.no_grad()
def evaluate(net, 
            data_loader,
            adapted_experts: dict,
            ggcnn_model, grcnn_model, gpnn_model, 
            device, 
            out_dir, 
            prefix, 
            split_name: str = "validation",
            use_amp: bool = False):
    """Evaluate the model on the given dataset split."""
    net.eval()  
    if adapted_experts:
        logger.info(f"WE HAVE ADAPTED EXPERTS: {adapted_experts.keys()}")
        for expert in adapted_experts.values():
            expert.eval()

    metrics = _metric_containers()
    total_samples = 0
    cur_item = 0
    per_image_eval_data = []
    if prefix == 0:
        model_name = 'GGCNN'
    elif prefix == 1:
        model_name = 'GRCNN'
    elif prefix == 2:
        model_name = 'GPNN'
    else:
        model_name = net.__class__.__name__ if hasattr(net, '__class__') else str(type(net))
    logger.info(f"Evaluating model: {model_name} on {split_name} set with prefix {prefix} on device {device}")
    try:
        with torch.no_grad():
            for batch_id, batch_data in tqdm(enumerate(data_loader), desc=f"Evaluating {split_name}", leave=False):
                try:
                    x, y_list, didx, *_ = batch_data 
                except ValueError:
                    logger.error(f"Unexpected batch data structure in {split_name}. Batch items: {len(batch_data)}. Skipping.")
                    continue

                xc = x.to(device, non_blocking=True)
                yc = [yy.to(device, non_blocking=True) for yy in y_list]
                net_model = net.module if isinstance(net, DataParallel) else net
                if net_model.__class__.__name__ == "GGCNN":
                    # print(f"[Fallback] Detected GGCNN. Original input shape: {xc.shape}")
                    xc = xc[:, :1, :, :]
                    # print(f"[Fallback] Input shape after trimming to depth: {xc.shape}")
                # logger.info(f"Processing Model: {model_name}, Split: {split_name}, Batch Size: {xc.size(0)}, InputImage: {xc.shape}, Device: {device}")
                batch_size = xc.size(0)
                if adapted_experts and ggcnn_model and grcnn_model and gpnn_model:
                    expert_models = {
                        0: ('GG-CNN', ggcnn_model),
                        1: ('GR-CNN', grcnn_model),
                        2: ('GP-NN', gpnn_model)
                    }
                    num_experts = len(expert_models)
                else:
                    expert_outputs = None
                    num_experts = 0
                logger.info(f"NUM OF EXPERTS: {num_experts}")
                H, W = 300, 300
                expert_outputs = torch.zeros(batch_size, num_experts, 3, H, W, device=device)
                # logger.info(f"Expert outputs shape: {expert_outputs.shape} for batch size {batch_size}, num_experts {num_experts}, H {H}, W {W}")
                with torch.no_grad():
                    for e_idx, (name, model) in expert_models.items():
                        if model is None:
                            continue
                        model.eval()

                        try:
                            expert_loss = model.module.compute_loss(xc, yc) if isinstance(model, nn.DataParallel) else model.compute_loss(xc, yc)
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
                    loss_dict = model_instance.compute_loss(
                        xc, yc, adapted_experts, epoch=0, total_epochs=0
                    )
                
                if 'loss' not in loss_dict or not torch.isfinite(loss_dict['loss']):
                    continue
                
                if 'loss' not in loss_dict or not torch.isfinite(loss_dict['loss']):
                    err_val = loss_dict.get('loss', float('nan'))
                    logger.warning(f"Non-finite or missing loss ({err_val}) in batch during {split_name}. Skipping.")
                    continue

                loss = loss_dict['loss']
                metrics['loss'] += loss.item() * batch_size
                total_samples += batch_size

                q_out, ang_out, w_out = post_process_output(
                    loss_dict['pred']['pos'],
                    loss_dict['pred']['cos'],
                    loss_dict['pred']['sin'],
                    loss_dict['pred']['width']
                )

                # Evaluation Loop"
                for i in range(batch_size):
                    img_id_tensor = didx[i]
                    img_id = img_id_tensor.item() if isinstance(img_id_tensor, torch.Tensor) else img_id_tensor
                    cur_item += 1
                    iou_success_025 = False
                    iou_success_050 = False
                    giou_success_025 = False
                    giou_success_050 = False
                    # target_dir = os.path.join(out_dir, str(cur_item))
                    # if split_name != "FULL_DATASET":
                    #     os.makedirs(target_dir, exist_ok=True)
                    #     np.save(os.path.join(target_dir, f'{prefix}q.npy'), q_out[i])
                    #     np.save(os.path.join(target_dir, f'{prefix}a.npy'), ang_out[i])
                    #     np.save(os.path.join(target_dir, f'{prefix}w.npy'), w_out[i])

                    current_dataset_access = data_loader.dataset
                    while isinstance(current_dataset_access, Subset): # Peel Subset layers
                        current_dataset_access = current_dataset_access.dataset
                    
                    grasps_gt = get_ground_truth_grasps(current_dataset_access, img_id)
                    try:# Experts Outputs 
                        for e in range(num_experts):
                            q_e = expert_outputs[i, e, 0].detach().cpu().numpy()
                            ang_e = expert_outputs[i, e, 1].detach().cpu().numpy()
                            width_e = expert_outputs[i, e, 2].detach().cpu().numpy()
                            iou_expert_025 = evaluation.calculate_iou_match(q_e, ang_e, grasps_gt, no_grasps=2, grasp_width=width_e, iou=0.25)
                            iou_expert_050 = evaluation.calculate_iou_match(q_e, ang_e, grasps_gt, no_grasps=2, grasp_width=width_e, iou=0.50)
                            ang_batch = np.zeros((batch_size, 300, 300))
                            q_batch = np.zeros((batch_size, 300, 300))  
                            w_batch = np.zeros((batch_size, 300, 300))

                            ang_batch[i] = ang_e
                            q_batch[i] = q_e
                            w_batch[i] = width_e
                            giou_dict_expert = calculate_giou(
                            img_id, i, ang_batch, q_batch, w_batch, grasps_gt, device, giou_thresholds=[0.25, 0.50]
                            )
                            giou_expert_025 = giou_dict_expert.get(0.25, False)
                            giou_expert_050 = giou_dict_expert.get(0.50, False)
                            expert_names = ['GG-CNN', 'GR-CNN', 'GP-NN']
                            expert_name = expert_names[e]
                            # logger.info(f"[Expert {expert_name} for image {img_id}] IOU@0.25: {iou_expert_025}, IOU@0.50: {iou_expert_050}")
                            # logger.info(f"[Expert {expert_name} for image {img_id}] GIOU@0.25: {giou_expert_025}, GIOU@0.50: {giou_expert_050}")
                    except Exception as e:
                        logger.error(f"Error processing expert outputs for image {img_id} in {split_name}: {str(e)}")
                        continue

                    try: # IOU Calculation
                        iou_success_025 = evaluation.calculate_iou_match(
                                            q_out[i], ang_out[i], grasps_gt,
                                            no_grasps=2,
                                            grasp_width=w_out[i],
                                            iou=0.25)
                        
                        iou_success_050 = evaluation.calculate_iou_match(
                                            q_out[i], ang_out[i], grasps_gt,
                                            no_grasps=2,
                                            grasp_width=w_out[i],
                                            iou=0.50)

                        # GIOU calculations
                        giou_dict = calculate_giou(
                            img_id, i, ang_out, q_out, w_out, grasps_gt, device,
                            giou_thresholds=[0.25, 0.50])
                        giou_success_025 = giou_dict.get(0.25, False)
                        giou_success_050 = giou_dict.get(0.50, False)
                        logger.info(f"[Ensemble for image {img_id}] IOU@0.25: {iou_success_025}, IOU@0.50: {iou_success_050}")
                        logger.info(f"[Ensemble for image {img_id}] GIOU@0.25: {giou_success_025}, GIOU@0.50: {giou_success_050}")
                    
                    
                        # visualize_all_networks_composite(
                        #         image_tensor=x[i],
                        #         pred_maps_dict={
                        #             'ggcnn': {
                        #                 'q': expert_outputs[i, 0, 0].detach().cpu().numpy(),
                        #                 'ang': expert_outputs[i, 0, 1].detach().cpu().numpy(),
                        #                 'width': expert_outputs[i, 0, 2].detach().cpu().numpy()
                        #             },
                        #             'grcnn': {
                        #                 'q': expert_outputs[i, 1, 0].detach().cpu().numpy(),
                        #                 'ang': expert_outputs[i, 1, 1].detach().cpu().numpy(),
                        #                 'width': expert_outputs[i, 1, 2].detach().cpu().numpy()
                        #             },
                        #             'gpnn': {
                        #                 'q': expert_outputs[i, 2, 0].detach().cpu().numpy(),
                        #                 'ang': expert_outputs[i, 2, 1].detach().cpu().numpy(),
                        #                 'width': expert_outputs[i, 2, 2].detach().cpu().numpy()
                        #             },
                        #             'ensemble': {
                        #                 'q': q_out[i],
                        #                 'ang': ang_out[i],
                        #                 'width': w_out[i]
                        #             }
                        #         },
                        #         gt_grasps=grasps_gt,
                        #         img_id=didx[i].item(),
                        #         epoch=batch_id,
                        #         batch_id=batch_id,
                        #         device=device
                        #     )

                    except Exception as e:
                        logger.debug(f"Error evaluating IoU or GIoU for sample {img_id} in {split_name}: {str(e)}")
                        iou_success_025 = False
                        iou_success_050 = False
                        giou_success_025 = False
                        giou_success_050 = False
                    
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

        
        if total_samples == 0:
            logger.warning(f"No samples processed during {split_name} evaluation.")
            return {'loss': float('inf'), 'iou_025': 0.0, 'iou_050': 0.0, 'giou_025': 0.0,
                    'giou_050': 0.0, 'correct_iou_025': 0.0, 'failed_iou_025': 0.0,  
                    'detailed_results_df': 0.0}

        df_detailed_results = pd.DataFrame(per_image_eval_data)
        avg_loss = metrics['loss'] / total_samples if total_samples else float('inf')

        if wandb.run and batch_id % 50 == 0:
            # Log the primary training metrics first
            wandb.log({
                "train/batch_loss": loss.item(),
                "train/avg_loss": avg_loss
            })

            # Now, log all the rich diagnostic metrics from the router
            if 'metrics' in loss_dict:
                batch_metrics = loss_dict['metrics']
                
                # --- Prepare data for logging ---
                usage = batch_metrics.get('expert_usage', torch.tensor([-1.0, -1.0, -1.0])).tolist()
                true_oracle = batch_metrics.get('true_oracle_dist', torch.tensor([-1.0, -1.0, -1.0])).tolist()

                # Create a dictionary for W&B with a "RouterHealth/" prefix for grouping
                router_health_logs = {
                    # Core Health Metrics
                    'RouterHealth/1.Routing_Entropy': batch_metrics.get('routing_entropy', -1.0),
                    'RouterHealth/2.Gate_Confidence': batch_metrics.get('gate_confidence', -1.0),
                    'RouterHealth/3.Router_Hit_Rate': batch_metrics.get('router_hit_rate', -1.0),
                    
                    # Loss Ratio
                    'RouterHealth/4.Loss_Ratio_Oracle_vs_Main': batch_metrics.get('loss_ratio_oracle_div_main', -1.0),

                    # Expert Usage (Individual)
                    'ExpertUsage/Usage_GR': usage[0],
                    'ExpertUsage/Usage_GG': usage[1],
                    'ExpertUsage/Usage_GP': usage[2],

                    # Oracle Distribution (The "Ground Truth" for the router)
                    'Oracle/True_Best_GR': true_oracle[0],
                    'Oracle/True_Best_GG': true_oracle[1],
                    'Oracle/True_Best_GP': true_oracle[2],

                    # Routing Combination Weights
                    'RoutingWeights/Global_Weight': batch_metrics.get('routing_weights_global', -1.0),
                    'RoutingWeights/Local_Weight': batch_metrics.get('routing_weights_local', -1.0)
                }
                
                # Log everything to W&B
                wandb.log(router_health_logs)

                usage_str = f"[{usage[0]:.2f}, {usage[1]:.2f}, {usage[2]:.2f}]"

                # --- START: THE FIX FOR LOGGING ---
                # Get the NEW soft oracle mean from the metrics dict for logging
                soft_oracle_list = batch_metrics.get('soft_oracle_mean', torch.tensor([-1.0]*3)).tolist()
                soft_oracle_str = f"[{soft_oracle_list[0]:.2f}, {soft_oracle_list[1]:.2f}, {soft_oracle_list[2]:.2f}]"
                # --- END: THE FIX FOR LOGGING ---

                entropy = batch_metrics.get('routing_entropy', -1.0)
                hit_rate = batch_metrics.get('router_hit_rate', -1.0)
                gate_conf = batch_metrics.get('gate_confidence', -1.0)
                loss_ratio = batch_metrics.get('loss_ratio_oracle_div_main', -1.0)

                # 2. Print the multi-line, detailed log message with the CORRECTED label
                logger.info(
                    f"  └── Router Health (Batch {batch_id}):\n"
                    f"      ├── Core Stats  : Entropy={entropy:.3f}, HitRate={hit_rate:.3f}, Confidence={gate_conf:.3f}\n"
                    f"      ├── Actual Usage: {usage_str}  <-- What the router DID\n"
                    f"      ├── Soft Target : {soft_oracle_str}  <-- What the loss function SAW\n" 
                    f"      └── Loss Ratio  : Oracle/Main = {loss_ratio:.3f}"
                )



        def _ratio(correct, failed): 
            return correct / (correct + failed) if (correct + failed) else 0.
        
        iou_025_accuracy = _ratio(metrics['iou_025_correct'], metrics['iou_025_failed'])
        iou_050_accuracy = _ratio(metrics['iou_050_correct'], metrics['iou_050_failed'])
        giou_025_accuracy = _ratio(metrics['giou_025_correct'], metrics['giou_025_failed'])
        giou_050_accuracy = _ratio(metrics['giou_050_correct'], metrics['giou_050_failed'])

        logger.info(f"{split_name.capitalize()} Set Results: Samples: {total_samples}, Loss: {avg_loss:.4f}")
        logger.info(f"  IOU@0.25: {iou_025_accuracy:.4f}, IOU@0.50: {iou_050_accuracy:.4f}")
        logger.info(f"  GIOU@0.25: {giou_025_accuracy:.4f}, GIOU@0.50: {giou_050_accuracy:.4f}")

    except Exception as e:
            logger.error(f"Critical error during {split_name} evaluation: {str(e)}", exc_info=True)
            return {'loss': float('inf'), 'iou_025': 0.0, 'iou_050': 0.0, 'giou_025': 0.0,
                    'giou_050': 0.0, 'correct_iou_025': 0.0, 'failed_iou_025': 0.0,  
                    'detailed_results_df': 0.0}


    return {
      'loss': avg_loss,
      'iou_025': iou_025_accuracy,
      'iou_050': iou_050_accuracy,
      'giou_025': giou_025_accuracy,
      'giou_050': giou_050_accuracy,
      'correct_iou_025': metrics['iou_025_correct'], 
      'failed_iou_025': metrics['iou_025_failed'],  
      'detailed_results_df': df_detailed_results 
      }


def visualize_all_networks_composite(
    image_tensor,
    pred_maps_dict,
    gt_grasps,
    img_id,
    epoch,
    batch_id,
    device,
    save_dir="./eval_composite_grasp_visualizations_v3"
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
    # print(f"✅ Saved composite image: {out_path}")


def get_model_input_details(data_loader, device):
    """Derives input_channels, height, and width from the first batch of data."""
    try:
        sample_x, _, _, *_ = next(iter(data_loader)) # Get first batch
        input_channels = sample_x.shape[1]
        img_height, img_width = sample_x.shape[2], sample_x.shape[3]
        logger.info(f"Derived model input details: C={input_channels}, H={img_height}, W={img_width}")
        return input_channels, img_height, img_width
    except Exception as e:
        logger.error(f"Could not get model input details from DataLoader: {e}", exc_info=True)
        raise ValueError("Failed to determine model input shape from DataLoader.") from e

def create_model(model_name, input_channels, img_height, img_width, logger_instance, adapted_experts=None, device=None):
    """Creates and returns a model instance."""
    model_class_map = {
        'FGENN': FGENN, 'FGWENN': FGWENN, 'UNetENN': UNetENN,
        'GRCNN': GenerativeResnet, 'GPNN': GatedPixelCNN, 'GGCNN': GGCNN,
        'HiFormer': HiFormer, 'UNet_3Plus': UNet_3Plus, 'TransUnet': Trans_Vit,
        'UNet_STA_Mamba': UNet_STA_Mamba, 'UNet_STA': UNet_STA, 'VMUnet': VMUNet,
        'OptimizedFrozenExpertsEnsemble': OptimizedFrozenExpertsEnsemble, 
        'ImprovedOptimizedEnsemble': ImprovedOptimizedEnsemble, 
        'CBAMEnsemble': CBAMEnsemble
    }
    model_class = model_class_map.get(model_name)
    if not model_class:
        raise ValueError(f"Unrecognized model: {model_name}")
    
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

def get_ground_truth_grasps(dataset, img_id):
    """
    Returns a list of Rectangle objects (ground truth grasps) for the given image ID.
    Automatically handles datasets like Jacquard (via .grasp_arr) or others (via .get_grasps).
    """
    item = dataset.get_by_id(img_id)
    if hasattr(item, 'grasp_arr'):
        return item.grasp_arr
    else:
        return dataset.get_grasps(img_id)


# --- Main Evaluation Script Execution ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate Pre-trained Grasping Models")

    # --- Required Arguments ---
    parser.add_argument('--model-weights-path', type=str, required=True, help='Path to pre-trained model .pth file')
    parser.add_argument('--model', type=str, required=True, help='Model architecture name (e.g., HiFormer, GGCNN)')
    parser.add_argument('--dataset-path', type=str, required=True, help='Path to the dataset directory')
    parser.add_argument('--net-type', type=str, required=True, choices=['ensemble', 'expert'],
                        help='Type of network, typically influences dataset choice (e.g., "expert" for Jacquard)')
    parser.add_argument('--out-dir', type=str, default='./evaluation_output')

    # --- Data Split Arguments ---
    parser.add_argument('--splits-file', type=str,
                        help='Path to .pkl file containing pre-saved data splits (test_indices). Highly recommended for reproducibility.')
    parser.add_argument('--train-split-ratio', type=float, default=0.8,
                        help='Ratio for train+val vs test split (used if recomputing splits)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for data splitting (used if recomputing splits)')
    parser.add_argument('--images-per-object', type=int, default=5,
                        help='Images per object for fallback splitting logic (used if recomputing splits and dataset lacks get_object_id_for_split)')
    parser.add_argument('--n-folds-for-val', type=int, default=5,
                        help='Number of K-Folds originally used for validation (used if recomputing splits)')

    # --- Evaluation Configuration ---
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size for evaluation loaders')
    parser.add_argument('--num-workers', type=int, default=0,
                        help='Number of DataLoader workers')
    parser.add_argument('--use-amp', action='store_true', help='Enable Automatic Mixed Precision during evaluation')
    parser.add_argument('--log-base-dir', type=str, default='./evaluation_logs_output',
                        help='Base directory for saving evaluation logs')

    args = parser.parse_args()

    curr_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging_evaluation(args.log_base_dir, args.net_type, args.model, curr_time)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"--- Evaluation Script Started: {curr_time} ---")
    logger.info(f"Device: {device}, PyTorch: {torch.__version__}")
    logger.info(f"Evaluation Arguments: {vars(args)}")

    # --- Load Full Dataset ---
    logger.info("Loading full dataset...")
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
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None, device=device)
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
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None, device=device)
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
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None, device=device)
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
                        grcnn_model = create_model(expert_configs['GRCNN']['model_name'], 4, 300, 300, logger, adapted_experts=None, device=device)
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
                        gpnn_model = create_model(expert_configs['GPNN']['model_name'], 4, 300, 300, logger, adapted_experts=None, device=device)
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
            full_dataset = JacquardDataset(args.dataset_path, output_size=(300, 300), dep=True, rgb=True)
        else:
            raise ValueError(f"Invalid net_type '{args.net_type}' for dataset loading.")
        logger.info(f"Full dataset loaded: {type(full_dataset).__name__}, Total Samples: {len(full_dataset)}")
        logger.info(f"Dataset size: {len(full_dataset)}")
        logger.info(f"Object ID for idx 0: {full_dataset.get_by_id(0)}")
        x, *_ = full_dataset[0]
        print(x.shape)
    except Exception as e:
        logger.error(f"Failed to load dataset from path '{args.dataset_path}': {e}", exc_info=True)
        sys.exit(1)

    # --- Determine Test Set Indices ---
    test_indices = None
    if args.splits_file and os.path.exists(args.splits_file):
        logger.info(f"Attempting to load data splits from: {args.splits_file}")
        try:
            with open(args.splits_file, 'rb') as f:
                splits_data = pickle.load(f)
            if 'test_indices' in splits_data:
                test_indices = splits_data['test_indices']
                logger.info(f"Successfully loaded 'test_indices' from splits file: {len(test_indices)} indices.")
            else:
                logger.error(f"'test_indices' key not found in splits file: {args.splits_file}")
        except Exception as e:
            logger.error(f"Failed to load or parse splits file '{args.splits_file}': {e}", exc_info=True)
    
    if test_indices is None:
        logger.warning("Test indices not loaded from file. Recomputing splits using provided parameters (seed, ratio, etc.).")
        test_indices, _ = create_data_splits(
            full_dataset,
            train_split=args.train_split_ratio,
            seed=args.seed,
            images_per_object=args.images_per_object,
            n_folds_for_val=args.n_folds_for_val
        )
        logger.info(f"Recomputed test set: {len(test_indices)} indices.")

    test_dataset = Subset(full_dataset, test_indices) if test_indices and len(test_indices) > 0 else None
    # Quick sanity check
    train_set = set(range(len(full_dataset))) - set(test_indices)
    # overlap = 0
    # for tidx in test_indices:
    #     # real object id from file name, e.g. '000123'
    #     obj_id = full_dataset.get_object_id_for_split(tidx)
    #     # does this object also appear in train?
    #     for tr in train_set:
    #         if full_dataset.get_object_id_for_split(tr) == obj_id:
    #             overlap += 1
    #             break
    # print(f"Images whose real object also appears in train: {overlap} / {len(test_indices)}")

    # --- WandB Initialization ---
    WANDB_PROJECT = os.getenv("WANDB_PROJECT", "ensemble_learning")
    WANDB_ENTITY = os.getenv("WANDB_ENTITY", "vkapoor-wpi")
    wandb_run = None
    if WANDB_PROJECT and WANDB_ENTITY:
        try:
            wandb_run = wandb.init(
                project=WANDB_PROJECT,
                entity=WANDB_ENTITY,
                name=f"eval_{args.model}_{curr_time}",
                job_type="evaluation",
                config=vars(args),
                reinit=True
            )
            logger.info(f"WandB run initialized: {wandb_run.name if wandb_run else 'Failed'}")
        except Exception as e:
            logger.error(f"Failed to initialize WandB: {e}. Evaluation will continue without WandB logging.")
    else:
        logger.warning("WANDB_PROJECT or WANDB_ENTITY not set. Skipping WandB logging. Set them as environment variables.")

    # --- Load Model ---
    logger.info(f"\n--- Loading model '{args.model}' from: {args.model_weights_path} ---")
    try:
        if not full_dataset or len(full_dataset) == 0:
            logger.error("Full dataset is empty. Cannot infer model input shape for model creation.")
            sys.exit(1)
        
        # Use a temporary DataLoader on full_dataset for shape inference
        temp_loader_shape = DataLoader(full_dataset, batch_size=1, shuffle=False, num_workers=0)
        input_c, input_h, input_w = get_model_input_details(temp_loader_shape, device)
        del temp_loader_shape
        gc.collect()

        # Create model using the same method as training script
        # model = create_model(args.model, input_c, input_h, input_w, logger, adapted_experts=None, device=device)
        # Load weights using state_dict, as done in training script
        try:
            if args.model_weights_path.endswith('.pth'):
                logger.info("Detected '.pth' file – loading as state_dict and creating model.")
                adapted_experts = setup_expert_adapters(ggcnn_model, grcnn_model, gpnn_model, device)
                logger.info("Expert adapters created successfully")
                model = create_model(args.model, input_c, input_h, input_w, logger, adapted_experts=adapted_experts, device=device)
                state_dict = torch.load(args.model_weights_path, map_location=device)
                if any(k.startswith('module.') for k in state_dict.keys()):
                    from collections import OrderedDict
                    new_state_dict = OrderedDict()
                    for k, v in state_dict.items():
                        new_state_dict[k.replace('module.', '')] = v
                    state_dict = new_state_dict

                model.load_state_dict(state_dict)
                logger.info(f"Model {args.model} loaded successfully from {args.model_weights_path} as state_dict.")
            
            else:
                model = torch.load(args.model_weights_path, map_location=device, weights_only=False)
                logger.info(f"Model {args.model} loaded successfully from {args.model_weights_path} as full model.")
            # if torch.cuda.device_count() > 1 and not isinstance(model, nn.DataParallel):
            #     logger.info(f"Using {torch.cuda.device_count()} GPUs via nn.DataParallel.")
            #     model = nn.DataParallel(model)
            model = model.to(device)
            model.eval()
            logger.info(f"Model '{args.model}' loaded successfully from '{args.model_weights_path}' and set to evaluation mode.")
        except Exception as e:
            logger.error(f"Failed to load or prepare model: {e}", exc_info=True)
            sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to load or prepare model: {e}", exc_info=True)
        sys.exit(1)

    if args.model == 'GGCNN':
        prefix = 0
    elif args.model == 'GRCNN':
        prefix = 1
    elif args.model == 'GPNN':
        prefix = 2
    else:
        prefix = 3
    logger.info(f"Model prefix set to {prefix} for evaluation.")

    # # --- Evaluate on Test Set ---
    if test_dataset and len(test_dataset) > 0:
        logger.info("\n--- Evaluating Model on RECREATED/LOADED Test Set ---")
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=0, pin_memory=False, drop_last=True)
        logger.info(f"Test Loader: {len(test_loader)} batches, {len(test_dataset)} samples.")
        test_results = evaluate(model, test_loader, adapted_experts, ggcnn_model, grcnn_model, gpnn_model,
                                 device, args.out_dir, prefix, "TEST", args.use_amp)
        eval_results_dir = os.path.join(args.log_base_dir, args.model, "test_results")
        os.makedirs(eval_results_dir, exist_ok=True)
        test_df_path = os.path.join(eval_results_dir, f"test_results_{args.model}_{curr_time}.csv")
        if isinstance(test_results.get('detailed_results_df'), pd.DataFrame):
            test_results['detailed_results_df'].to_csv(test_df_path, index=False)
        else:
            logger.warning("Test results did not return a valid DataFrame. Skipping CSV write.")
        logger.info(f"Saved test evaluation DataFrame to {test_df_path}")
        if wandb_run and test_results:
            wandb_run.summary.update({
                'test_loss': test_results['loss'],
                'test_IOU_025': test_results['iou_025'],
                'test_IOU_050': test_results['iou_050'],
                'test_GIOU_025': test_results['giou_025'],
                'test_GIOU_050': test_results['giou_050'],
            })
        del test_loader
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    else:
        logger.warning("Test dataset is empty or not defined. Skipping test set evaluation.")
    import gc
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # --- Evaluate on Full Dataset ---
    if full_dataset and len(full_dataset) > 0:
        logger.info("\n--- Evaluating Model on ENTIRE Full Dataset ---")
        full_loader = DataLoader(full_dataset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=0, pin_memory=False, drop_last=True)
        logger.info(f"Full Dataset Loader: {len(full_loader)} batches, {len(full_dataset)} samples.")
        full_results = evaluate(model, full_loader, adapted_experts, ggcnn_model, grcnn_model, gpnn_model, device, args.out_dir, prefix, "FULL_DATASET", args.use_amp)
        eval_results_dir = os.path.join(args.log_base_dir, args.model, "test_results")
        full_df_path = os.path.join(eval_results_dir, f"full_dataset_results_{args.model}_{curr_time}.csv")
        if isinstance(full_results.get('detailed_results_df'), pd.DataFrame):
            full_results['detailed_results_df'].to_csv(full_df_path, index=False)
        else:
            logger.warning("Full Dataset results did not return a valid DataFrame. Skipping CSV write.")
        logger.info(f"Saved full dataset evaluation DataFrame to {full_df_path}")
        if wandb_run and full_results:
            wandb_run.summary.update({
                'full_results_loss': full_results['loss'],
                'full_results_IOU_025': full_results['iou_025'],
                'full_results_IOU_050': full_results['iou_050'],
                'full_results_GIOU_025': full_results['giou_025'],
                'full_results_GIOU_050': full_results['giou_050'],
            })
        del full_loader
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    else:
        logger.warning("Full dataset is empty. Skipping full dataset evaluation.")

    if wandb_run:
        wandb_run.finish(quiet=True)
    logger.info(f"--- Evaluation Script Finished at {datetime.now().strftime('%Y%m%d_%H%M%S')} ---")  