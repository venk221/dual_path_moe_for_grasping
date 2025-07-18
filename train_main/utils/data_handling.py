# File: utils/data_handling.py
import logging
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import Subset
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)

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
            
            if object_id is None:
                object_id = dataset_idx // images_per_object
                if dataset_idx == 0:
                    logger.warning(f"Using fallback object ID logic (idx // {images_per_object}). "
                                   f"Ensure your dataset implements 'get_object_id_for_split(idx)' for robust splitting.")
            object_to_indices[object_id].append(dataset_idx)
        except Exception as e:
            logger.error(f"Could not determine object_id for index {dataset_idx}. Error: {e}. Using index as object_id.")
            object_to_indices[dataset_idx].append(dataset_idx)

    all_object_ids = sorted(list(object_to_indices.keys()))
    if not all_object_ids:
        logger.error("No objects found from dataset based on ID logic. Splitting will fail.")
        return [], []

    np.random.seed(seed)
    np.random.shuffle(all_object_ids)

    num_objects = len(all_object_ids)
    test_size_objects = int((1 - train_split) * num_objects)
    
    if num_objects > 0 and test_size_objects == 0 and (1-train_split) > 0:
        test_size_objects = 1 if num_objects > n_folds else 0
        logger.warning(f"Calculated test_size_objects is 0. Adjusted to {test_size_objects}.")
    if test_size_objects >= num_objects:
        test_size_objects = max(0, num_objects - 1)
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
        logger.warning(f"Cannot perform K-Fold with {actual_n_folds} folds (need at least 2). Creating a single train/val split.")
        if len(train_val_ids_obj) > 0:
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
        return test_indices, fold_splits

    kfold = KFold(n_splits=actual_n_folds, shuffle=True, random_state=seed)
    for fold_idx, (train_obj_indices_k, val_obj_indices_k) in enumerate(kfold.split(train_val_ids_obj)):
        fold_train_ids = [train_val_ids_obj[i] for i in train_obj_indices_k]
        fold_val_ids = [train_val_ids_obj[i] for i in val_obj_indices_k]
        
        fold_train_indices = sorted([i for oid in fold_train_ids for i in object_to_indices[oid]])
        fold_val_indices = sorted([i for oid in fold_val_ids for i in object_to_indices[oid]])
        
        fold_splits.append((fold_train_indices, fold_val_indices))
    
    return test_indices, fold_splits

def get_model_input_details(data_loader, device):
    """Derives model input details from a data loader."""
    try:
        sample_x, _, _, *_ = next(iter(data_loader))
        input_channels = sample_x.shape[1]
        img_height, img_width = sample_x.shape[2], sample_x.shape[3]
        logger.info(f"Derived model input details: channels={input_channels}, H={img_height}, W={img_width}")
        return input_channels, img_height, img_width
    except Exception as e:
        logger.error(f"Could not get model input details from DataLoader: {e}", exc_info=True)
        raise ValueError("Failed to determine model input shape from DataLoader.") from e

def get_ground_truth_grasps(dataset, img_id):
    """Get ground truth grasps for image ID."""
    current_dataset = dataset
    while hasattr(current_dataset, 'dataset'):
        current_dataset = current_dataset.dataset
    
    item = current_dataset.get_by_id(img_id)
    if hasattr(item, 'grasp_arr'):
        return item.grasp_arr
    else:
        return current_dataset.get_grasps(img_id)