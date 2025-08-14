# File: train.py
import os
if os.environ.get("RANK", "0") != "0":
    os.environ["WANDB_MODE"] = "disabled"
import sys
import logging
import gc
import pickle
from datetime import datetime
from collections import OrderedDict

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import optuna
import wandb



# --- Project and Expert Model Path Setup ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

sys.path.append('/home/vmullur/en_learning_mer/ensemble_learning/Experts/Generative')
sys.path.append('/home/vmullur/en_learning_mer/ensemble_learning/Experts/Residual')

# --- Local Imports ---
from Datasets.jacquard import JacquardDataset
from Datasets.combined_alt_2 import Dataset as CJDataset
from train_main_ddp.config import parse_args
from train_main_ddp.engine import objective, evaluate
from train_main_ddp.models.factory import create_model, setup_expert_adapters
from train_main_ddp.utils.logging_setup import setup_logging
from train_main_ddp.utils.data_handling import create_data_splits, get_model_input_details
from train_main_ddp.utils.system_helpers import set_seed
from train_main_ddp.utils.ddp_setup import init as init_ddp

logger = logging.getLogger(__name__)


# ==============================================================================
# === HELPER FUNCTIONS =========================================================
# ==============================================================================

def _strip_module_prefix(state_dict):
    """Removes the 'module.' prefix from state_dict keys if present."""
    if not any(k.startswith('module.') for k in state_dict.keys()):
        return state_dict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_state_dict[k.replace('module.', '', 1)] = v
    return new_state_dict

# def load_expert_from_config(config, device, logger):
#     """
#     Loads a single expert model using a configuration dictionary.
#     This function precisely implements the user's original, correct loading logic.
#     """
#     model_name = config['model_name']
#     weight_path = config['weight_path']
#     input_channels = config['input_channels']
    
#     logger.info(f"Attempting to load {model_name} from: {weight_path}")
    
#     if not os.path.exists(weight_path):
#         logger.error(f"Weight file not found: {weight_path}")
#         return None

#     try:
#         if weight_path.endswith('.pth'):
#             logger.info(f"Detected '.pth' file for {model_name}, loading as state_dict.")
#             model = create_model(model_name, input_channels, 300, 300, logger, adapted_experts=None)
#             state_dict = torch.load(weight_path, map_location=device)
#             state_dict = _strip_module_prefix(state_dict)
#             model.load_state_dict(state_dict)
#         else:
#             logger.info(f"Detected full model file for {model_name}, loading directly.")
#             model = torch.load(weight_path, map_location=device, weights_only=False)
        
#         model = model.to(device)
#         model.eval()
#         logger.info(f"{model_name} loaded successfully and set to evaluation mode.")
#         return model

#     except Exception as e:
#         logger.error(f"Failed to load {model_name}: {e}", exc_info=True)
#         logger.warning(f"{model_name} will be set to None - performance may be poor!")
#         return None

import types, importlib, pickle, torch, logging
from torch.serialization import add_safe_globals
from contextlib import suppress

log = logging.getLogger(__name__)

def _allow_dummy(full_name: str):
    """
    Register a no-op class so that legacy pickles don’t explode.
    Nothing will ever run from that class – we only want the tensor dict.
    """
    module_name, cls_name = full_name.rsplit('.', 1)
    module = importlib.import_module(module_name) if module_name in sys.modules \
             else types.ModuleType(module_name)
    if not hasattr(module, cls_name):
        setattr(module, cls_name, type(cls_name, (torch.nn.Module,), {}))
    sys.modules[module_name] = module

def load_expert_from_config(cfg, device, logger):
    name        = cfg["model_name"]
    weights     = cfg["weight_path"]
    in_channels = cfg["input_channels"]

    # 1) First try the modern “weights-only” path  —  safest / fastest
    with suppress(Exception):
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        if isinstance(sd, dict):
            logger.info(f"{name}: loaded state_dict via weights_only=True")
            net = create_model(name, in_channels, 300, 300, logger,
                       adapted_experts=None, model_kwargs=None,
                       device=device)
            net.load_state_dict(sd, strict=False)
            return net.to(device).eval()

    # 2) Legacy pickle: register dummy class & retry (trusted checkpoint!)
    logger.warning(f"{name}: weights_only=True failed; falling back to "
                   f'legacy load with dummy class “models.ggcnn.GGCNN”')

    _allow_dummy("models.ggcnn.GGCNN")  # add more names if needed
    add_safe_globals(["models.ggcnn.GGCNN"])   # tell PyTorch it’s OK

    obj = torch.load(weights, map_location="cpu", weights_only=False)

    # handle both formats: full object or dict-with-key
    sd = obj if isinstance(obj, dict) and all(t.is_tensor() for t in obj.values()) \
         else (obj.state_dict() if hasattr(obj, "state_dict") else obj["state_dict"])

    net = create_model(name, in_channels, 300, 300, logger,
                       adapted_experts=None, model_kwargs=None,
                       device=device)
    net.load_state_dict(sd, strict=False)
    return net.to(device).eval()


def run_final_evaluation(model_path, dataset, args, best_trial_params, adapted_experts, all_loaded_experts, device, eval_name):
    """Encapsulates the logic for evaluating a trained model on a given dataset."""
    if not dataset or len(dataset) == 0:
        logger.warning(f"Dataset for '{eval_name}' is empty. Skipping."); return None
    if not model_path or not os.path.exists(model_path):
        logger.error(f"Model path for '{eval_name}' not found: {model_path}. Skipping."); return None

    logger.info(f"\n--- Evaluating Best Model on '{eval_name}' Dataset ---")
    try:
        temp_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        input_channels, height, width = get_model_input_details(temp_loader, device)
        del temp_loader

        model = create_model(args.model, input_channels, height, width, logger,
                         adapted_experts=adapted_experts,
                         device=device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        if torch.cuda.device_count() > 1: model = nn.DataParallel(model)
        model = model.to(device); model.eval()

        eval_bs = best_trial_params.get('batch_size', args.fixed_bs or 16)
        data_loader = DataLoader(dataset, batch_size=eval_bs, shuffle=False, num_workers=0, pin_memory=False)
        
        results = evaluate(
            model, 0, 0, data_loader, adapted_experts, 
            all_loaded_experts, 
            device, f"final_{eval_name}", args.use_amp
        )
        logger.info(f"Final '{eval_name}' Results: Loss: {results['loss']:.4f}, IOU@0.50: {results['iou_050']:.4f}")
        del model, data_loader; gc.collect(); torch.cuda.empty_cache()
        return results
    except Exception as e:
        logger.error(f"Failed to evaluate on '{eval_name}': {e}", exc_info=True); return None


def main():
    args = parse_args()
    
    # --- Setup ---
    curr_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(args, curr_time)
    os.makedirs(args.out_dir, exist_ok=True)
    device = init_ddp(args)                  
    set_seed(args.seed, args.deterministic, args.rank)
    torch.backends.cudnn.benchmark = True
    logger.info(f"Script started: {curr_time}, Device: {device}, Args: {vars(args)}")

    # --- Centralized Master Configuration for ALL Experts ---
    ALL_EXPERT_CONFIGS = {
        'GGCNN_Jacquard': {
            'model_name': 'GGCNN_Jacquard',
            'weight_path': '/home/vmullur/en_learning_mer/ensemble_learning/Experts/Generative/pretrained_weights/jacquard/depth/epoch_34_iou_0.89',
            'input_channels': 1
        },
        'GRCNN_Jacquard': {
            'model_name': 'GRCNN_Jacquard',
            'weight_path': '/home/vmullur/en_learning_mer/ensemble_learning/Experts/Residual/trained-models/jacquard-rgbd-grconvnet3-drop0-ch32/epoch_48_iou_0.93',
            'input_channels': 4
        },
        'GPNN_Jacquard': {
            'model_name': 'GPNN_Jacquard',
            'weight_path': '/home/vmullur/en_learning_mer/ensemble_learning/Experts/GPNN/pretrained_models/jacquard/epoch_48_iou_0.75',
            'input_channels': 4
        },
        'GGCNN_Cornell': {
            'model_name': 'GGCNN_Cornell',
            'weight_path': '/home/vmullur/en_learning_mer/ensemble_learning/Experts/Generative/pretrained_weights/cornell/depth/ggcnn_epoch_23_cornell',
            'input_channels': 1
        },
        'GRCNN_Cornell': {
            'model_name': 'GRCNN_Cornell', 
            'weight_path': '/home/vmullur/en_learning_mer/ensemble_learning/Experts/Residual/trained-models/cornell-randsplit-rgbd-grconvnet3-drop1-ch16/epoch_30_iou_0.97',
            'input_channels': 4
        },
        'GPNN_Cornell': {
            'model_name': 'GPNN_Cornell',
            'weight_path': '/home/vmullur/en_learning_mer/ensemble_learning/Experts/GPNN/pretrained_models/cornell/epoch_40_iou_0.76',
            'input_channels': 4
        }
    }

    # --- Dataset and Expert Model Loading ---
    all_loaded_experts = {}
    active_experts = {}
    adapted_experts = None
    try:
        
        
        if args.net_type == 'ensemble':
            full_dataset = CJDataset(
                data_dir=args.dataset_path,           
                output_size=(300, 300),               
                dep=True,                             
                rgb=True,
                rebalance_datasets=False,              
                seed=args.seed,
                augment=False                         
            )
            # 1. Load ALL 6 experts into a single dictionary.
            logger.info("--- Loading All Available Expert Models ---")
            all_loaded_experts = {}
            for expert_key, config in ALL_EXPERT_CONFIGS.items():
                all_loaded_experts[expert_key] = load_expert_from_config(config, device, logger)
            
            loaded_keys = [key for key, model in all_loaded_experts.items() if model is not None]
            if not loaded_keys:
                logger.error("No expert models could be loaded. Cannot proceed."); sys.exit(1)
                
            logger.info(f"Model Loading Summary: {len(loaded_keys)}/{len(ALL_EXPERT_CONFIGS)} total models loaded.")
            
            # 3. Pass the ENTIRE dictionary of loaded models to the revised adapter setup function.
            adapted_experts = setup_expert_adapters(all_loaded_experts, device)
            logger.info("Expert adapters created for active models.")
            if args.distributed:
                dist.barrier()
                logger.info(f"[Rank {args.rank}] Expert loading barrier passed")
        
        elif args.net_type != 'expert':
            full_dataset = JacquardDataset(args.dataset_path, output_size=(300, 300), dep=True, rgb=True)
            logger.info(f"Loading dataset: {type(full_dataset).__name__}, Samples: {len(full_dataset)}")

    except Exception as e:
        logger.error(f"Failed during initial loading: {e}", exc_info=True); sys.exit(1)

    # --- Data Splitting and Optuna Setup ---
    test_indices, fold_splits = create_data_splits(full_dataset, train_split=args.train_split_ratio, seed=args.seed, images_per_object=args.images_per_object, n_folds=args.n_folds)
    test_dataset = Subset(full_dataset, test_indices) if test_indices else None
    study_name_prefix = f"{args.model}_{args.net_type}_{curr_time}"
    storage_name = f"sqlite:///{os.path.join(args.log_base_dir, 'optuna_studies', study_name_prefix + '.db')}"
    os.makedirs(os.path.dirname(storage_name.replace("sqlite:///", "")), exist_ok=True)
    study = optuna.create_study(study_name=study_name_prefix, direction="maximize", storage=storage_name, load_if_exists=True, pruner=optuna.pruners.MedianPruner())
    
    # --- K-Fold Cross-Validation ---
    logger.info(f"Starting/Resuming Optuna study: {study_name_prefix}")
    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        logger.info(f"\n──────── Fold {fold_idx + 1}/{len(fold_splits)} ────────")
        train_dataset_fold = Subset(full_dataset, train_idx)
        val_dataset_fold = Subset(full_dataset, val_idx)
        objective_with_args = lambda trial: objective(
            trial, train_dataset_fold, val_dataset_fold, args, study_name_prefix, device, 
            fold_idx + 1, all_loaded_experts, adapted_experts
        )
        study.optimize(objective_with_args, n_trials=args.n_trials_per_fold)

    # --- Final Evaluation ---
    logger.info("\n--- Optuna Study Completed ---")
    best_trial_overall = study.best_trial
    overall_best_model_path = best_trial_overall.user_attrs.get("best_model_path_for_trial")

    if overall_best_model_path:
        # Evaluate on the test set
        run_final_evaluation(
            overall_best_model_path, test_dataset, args, best_trial_overall.params,
            adapted_experts, all_loaded_experts, device, "test_set"
        )
        # Evaluate on the full dataset
        run_final_evaluation(
            overall_best_model_path, full_dataset, args, best_trial_overall.params,
            adapted_experts, all_loaded_experts, device, "full_dataset"
        )
    else:
        logger.warning("Skipping final evaluation: No best model found.")

    logger.info(f"--- Script Finished at {datetime.now().strftime('%Y%m%d_%H%M%S')} ---")


if __name__ == '__main__':
    main()
