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


def evaluate(net, data_loader, device, out_dir, prefix, split_name="test", use_amp=False):
    """Evaluate the model on the given dataset split."""
    net.eval()
    results = {
      'loss': 0,
      'iou_correct_025': 0, 'iou_failed_025': 0,
      'iou_correct_050': 0, 'iou_failed_050': 0,
      'giou_correct_025': 0, 'giou_failed_025': 0,
      'giou_correct_050': 0, 'giou_failed_050': 0,
            }
    total_samples = 0
    cur_item = 0
    avg_loss = float('inf')
    iou_025_accuracy = 0.0
    iou_050_accuracy = 0.0
    giou_025_accuracy = 0.0
    giou_050_accuracy = 0.0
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
            for batch_data in tqdm(data_loader, desc=f"Evaluating {split_name}", leave=False):
                try:
                    x, y_list, didx, *_ = batch_data # Assuming y is a list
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
                with torch.cuda.amp.autocast(enabled=use_amp):
                    if isinstance(net, nn.DataParallel):
                        lossd = net.module.compute_loss(xc, yc)
                    else:
                        lossd = net.compute_loss(xc, yc)
                
                if 'loss' not in lossd or not torch.isfinite(lossd['loss']):
                    err_val = lossd.get('loss', float('nan'))
                    logger.warning(f"Non-finite or missing loss ({err_val}) in batch during {split_name}. Skipping.")
                    continue

                batch_size = xc.size(0)
                results['loss'] += lossd['loss'].item() * batch_size
                total_samples += batch_size

                q_out, ang_out, w_out = post_process_output(
                    lossd['pred']['pos'], lossd['pred']['cos'],
                    lossd['pred']['sin'], lossd['pred']['width']
                )
                
                for i in range(batch_size):
                    # import ipdb; ipdb.set_trace()
                    img_id_tensor = didx[i]
                    img_id = img_id_tensor.item() if isinstance(img_id_tensor, torch.Tensor) else img_id_tensor
                    cur_item += 1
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
                    iou_success_025 = False
                    iou_success_050 = False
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

                        if iou_success_025: results['iou_correct_025'] += 1
                        else: results['iou_failed_025'] += 1

                        if iou_success_050: results['iou_correct_050'] += 1
                        else: results['iou_failed_050'] += 1
                    except Exception as e:
                        logger.debug(f"Error evaluating IOU for sample {img_id} in {split_name}: {str(e)}")
                        results['iou_failed_025'] += 1 
                        results['iou_failed_050'] += 1

                    giou_success_025 = False
                    giou_success_050 = False
                    try:  # GIoU Calculation
                        giou_img_results_dict = calculate_giou(
                            img_id, i, ang_out, q_out, w_out, grasps_gt, device,
                            giou_thresholds=[0.25, 0.50] 
                        )

                        giou_success_025 = giou_img_results_dict.get(0.25, False)
                        giou_success_050 = giou_img_results_dict.get(0.50, False)

                        if giou_success_025: results['giou_correct_025'] += 1
                        else: results['giou_failed_025'] += 1

                        if giou_success_050: results['giou_correct_050'] += 1
                        else: results['giou_failed_050'] += 1

                    except Exception as e:
                        logger.debug(f"Error evaluating GIoU for sample {img_id} in {split_name}: {str(e)}")
                        results['giou_failed_025'] += 1 
                        results['giou_failed_050'] += 1

                    # print(f"Visualizing for train img_id: {img_id} (img_id {img_id}")
                    # gs_viz = grasp.detect_grasps(q_out[i], ang_out[i], width_img=w_out[i], no_grasps=2)
                    # if gs_viz:
                    #     # For visualize_grasps, pred_grasps is expected as a list of [X,Y] point arrays
                    #     prediction_grs_viz = [gr.as_gr.points[:, [1, 0]] for gr in gs_viz]
                        
                    #     visualize_grasps(
                    #           xc[i],       # Image tensor for the current sample
                    #           grasps_gt,      # GT grasps (list of GraspRectangle) for current sample
                    #           prediction_grs_viz, # List of predicted grasp points [X,Y] for current sample
                    #           f"{model_name}_{split_name}_{img_id}", # Unique filename
                    #           device,
                    #           iou=iou_success_025,  # Or iou_success_050_sample
                    #           giou=giou_success_025 # Or giou_success_050_sample
                    #     )
                    # else:
                    #     print(f"No predicted grasps (gs_viz) for visualization for train img_id: {img_id}")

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
        avg_loss = results['loss'] / total_samples if total_samples > 0 else float('inf')
        iou_025_accuracy = results['iou_correct_025'] / total_samples if total_samples > 0 else 0.0
        iou_050_accuracy = results['iou_correct_050'] / total_samples if total_samples > 0 else 0.0
        giou_025_accuracy = results['giou_correct_025'] / total_samples if total_samples > 0 else 0.0
        giou_050_accuracy = results['giou_correct_050'] / total_samples if total_samples > 0 else 0.0

        logger.info(f"{split_name.capitalize()} Set Results: Samples: {total_samples}, Loss: {avg_loss:.4f}")
        logger.info(f"  IOU@0.25: {iou_025_accuracy:.4f} (C:{results['iou_correct_025']}/F:{results['iou_failed_025']})")
        logger.info(f"  IOU@0.50: {iou_050_accuracy:.4f} (C:{results['iou_correct_050']}/F:{results['iou_failed_050']})")
        logger.info(f"  GIoU@0.25: {giou_025_accuracy:.4f} (C:{results['giou_correct_025']}/F:{results['giou_failed_025']})")
        logger.info(f"  GIoU@0.50: {giou_050_accuracy:.4f} (C:{results['giou_correct_050']}/F:{results['giou_failed_050']})")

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
      'correct_iou_025': results['iou_correct_025'], 
      'failed_iou_025': results['iou_failed_025'],  
      'detailed_results_df': df_detailed_results 
      }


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

def create_model(model_name, input_channels, img_height, img_width, logger_instance):
    """Creates and returns a model instance based on its name and input shape."""
    model_class_map = {
        'FGENN': FGENN, 'FGWENN': FGWENN, 'UNetENN': UNetENN,
        'GRCNN': GenerativeResnet, 'GPNN': GatedPixelCNN, 'GGCNN': GGCNN,
        'HiFormer': HiFormer, 'UNet_3Plus': UNet_3Plus, 'TransUnet': Trans_Vit,
        'UNet_STA_Mamba': UNet_STA_Mamba, 'UNet_STA': UNet_STA, 'VMUnet': VMUNet
    }
    model_class = model_class_map.get(model_name)
    if not model_class:
        raise ValueError(f"Unrecognized model name: {model_name}")

    model_kwargs = {}
    sig = inspect.signature(model_class.__init__)

    # --- Model-specific kwarg logic ---
    if model_name in ['FGENN', 'UNetENN', 'UNet_STA_Mamba', 'UNet_STA', 'VMUnet']:
        model_kwargs['input_channels'] = input_channels
    elif model_name == 'FGWENN':
        logger_instance.warning(f"FGWENN kwarg logic is an example. Verify 'output_channels' and 'num_experts_channels' for C={input_channels}.")
        model_kwargs['output_channels'] = 4 # Placeholder
        model_kwargs['num_experts_channels'] = (input_channels - 4) # Placeholder
    elif model_name == 'GRCNN':
        print(f"Input channels: {input_channels}")
        model_kwargs['input_channels'] = input_channels
        if 'output_channels' in sig.parameters: model_kwargs['output_channels'] = 4
    elif model_name == 'GPNN':
        # GPNN might expect 'in_channels'
        if 'in_channels' in sig.parameters: model_kwargs['in_channels'] = input_channels
        else: model_kwargs['input_channels'] = input_channels # Fallback
    elif model_name == 'GGCNN':
        model_kwargs['input_channels'] = input_channels
    # elif model_name == "HiFormer":
    #     model_kwargs['in_chans'] = input_channels # HiFormer often uses 'in_chans'
    #     if 'img_size' in sig.parameters: model_kwargs['img_size'] = img_height # Assuming square input for simplicity
    #     if 'num_classes' in sig.parameters: model_kwargs['num_classes'] = 4 # For grasp: pos, sin, cos, width
    #     # Add other HiFormer specific args if needed and they don't have good defaults
    elif model_name == "HiFormer":
        # ✅ Force valid input size if needed
        if img_height % 32 != 0 or img_width % 32 != 0:
            logger.warning(f"[HiFormer] Input size {img_height}x{img_width} not divisible by 32. Overriding to 224x224.")
            img_height = img_width = 224

        model_kwargs['in_chans'] = input_channels

        if 'img_size' in sig.parameters:
            model_kwargs['img_size'] = img_height  # Assume square image
        if 'num_classes' in sig.parameters:
            model_kwargs['num_classes'] = 4

    elif model_name == 'UNet_3Plus':
        model_kwargs['in_channels'] = input_channels
        if 'n_classes' in sig.parameters: model_kwargs['n_classes'] = 4
    elif model_name == 'TransUnet':
        config_vit = CONFIGS.get('R50-ViT-B_16', CONFIGS[list(CONFIGS.keys())[0]]) # Default config
        config_vit.n_classes = 4 # Output classes for grasp parameters
        config_vit.n_skip = 3     # Number of skip connections
        # config_vit.patches.grid = (int(img_height / 16), int(img_width / 16)) # If patch size is 16
        model_kwargs['config'] = config_vit
        model_kwargs['img_size'] = img_height # Or pass tuple (img_height, img_width)
        model_kwargs['in_channels'] = input_channels
        # TransUnet might be instantiated directly due to its unique config handling
        network = Trans_Vit(**model_kwargs)
        logger_instance.info(f"Initialized TransUnet with dynamic config, img_size: {model_kwargs['img_size']}, in_channels: {input_channels}")
        return network
    
    # Generic handling for 'input_channels' vs 'in_channels'/'in_chans' if not explicitly handled above
    if 'input_channels' in model_kwargs and 'input_channels' not in sig.parameters:
        if 'in_channels' in sig.parameters:
            model_kwargs['in_channels'] = model_kwargs.pop('input_channels')
        elif 'in_chans' in sig.parameters and 'in_chans' not in model_kwargs: # Check if 'in_chans' isn't already set
             model_kwargs['in_chans'] = model_kwargs.pop('input_channels')
    
    # Filter kwargs to only those accepted by the model's __init__
    valid_kwargs = {k: v for k, v in model_kwargs.items() if k in sig.parameters}
    
    # Check for missing required arguments
    missing_args = [p_name for p_name, p_val in sig.parameters.items() 
                    if p_val.default == inspect.Parameter.empty and p_name not in valid_kwargs and p_name != 'self']
    if missing_args:
        logger_instance.warning(f"Model {model_name} missing required arguments not provided: {missing_args}. "
                                f"Attempting initialization with provided valid kwargs: {valid_kwargs}")

    try:
        network = model_class(**valid_kwargs)
        logger_instance.info(f"Initialized model: {model_name} with kwargs: {valid_kwargs}")
    except TypeError as e:
        logger_instance.error(f"Error initializing {model_name} with kwargs {valid_kwargs}. "
                              f"Expected signature: {sig}. Error: {e}", exc_info=True)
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
            full_dataset = ExpertOutDataset(args.dataset_path)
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
        # model = create_model(args.model, input_c, input_h, input_w, logger)
        # Load weights using state_dict, as done in training script
        try:
            if args.model_weights_path.endswith('.pth'):
                logger.info("Detected '.pth' file – loading as state_dict and creating model.")
                model = create_model(args.model, input_c, input_h, input_w, logger)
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

    # --- Evaluate on Test Set ---
    if test_dataset and len(test_dataset) > 0:
        logger.info("\n--- Evaluating Model on RECREATED/LOADED Test Set ---")
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=0, pin_memory=False, drop_last=True)
        logger.info(f"Test Loader: {len(test_loader)} batches, {len(test_dataset)} samples.")
        test_results = evaluate(model, test_loader, device, args.out_dir, prefix, "TEST", args.use_amp)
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
        full_results = evaluate(model, full_loader, device, args.out_dir, prefix, "FULL_DATASET", args.use_amp)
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