# File: train.py
import os
import sys
import logging
import gc
import pickle
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import optuna
from collections import OrderedDict
import wandb

# Add the project root to the Python path for clean local imports.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Local imports
from train_main.config import parse_args
from train_main.engine import objective, evaluate
from train_main.models.factory import create_model, setup_expert_adapters
from train_main.utils.logging_setup import setup_logging
from train_main.utils.data_handling import create_data_splits, get_model_input_details

# HACK: Add paths to find expert model definitions.
from Datasets.jacquard import JacquardDataset
sys.path.append('/home/vmullur/en_learning/Experts/Generative')
sys.path.append('/home/vmullur/en_learning/Experts/Residual')

logger = logging.getLogger(__name__)

def main():
    args = parse_args()
    
    # Setup directories and logging for this run.
    curr_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.log_base_dir, exist_ok=True)
    setup_logging(args, curr_time)
    os.makedirs(args.out_dir, exist_ok=True)

    # Standard PyTorch setup.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    
    logger.info(f"Script started: {curr_time}, Device: {device}, PyTorch: {torch.__version__}")
    logger.info(f"Arguments: {vars(args)}")

    # --- Dataset and Expert Model Loading ---
    logger.info("Loading dataset...")
    try:
        if args.net_type == 'ensemble':
            full_dataset = JacquardDataset(args.dataset_path, output_size=(300, 300), dep=True, rgb=True)
            # Paths to pre-trained expert models.
            expert_configs = {
                'GGCNN': {
                    'model_name': 'GGCNN',
                    'weight_path': '/home/vmullur/en_learning/Experts/Generative/pretrained_weights/jacquard/depth/epoch_34_iou_0.89'
                },
                'GRCNN': {
                    'model_name': 'GRCNN', 
                    'weight_path': '/home/vmullur/en_learning/Experts/Residual/trained-models/jacquard-rgbd-grconvnet3-drop0-ch32/epoch_48_iou_0.93'
                },
                'GPNN': {
                    'model_name': 'GPNN',
                    'weight_path': '/home/vmullur/en_learning/Experts/GPNN/pretrained_models/jacquard/epoch_48_iou_0.75'
                }
            }

            # Load GGCNN expert model.
            try:
                logger.info(f"Loading GGCNN from: {expert_configs['GGCNN']['weight_path']}")
                if expert_configs['GGCNN']['weight_path'].endswith('.pth'):
                    # Load from a state dictionary file.
                    logger.info("Detected '.pth' file – loading GGCNN as state_dict and creating model.")
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None)
                    state_dict = torch.load(expert_configs['GGCNN']['weight_path'], map_location=device)
                    # Strip 'module.' prefix if saved from DataParallel.
                    if any(k.startswith('module.') for k in state_dict.keys()):
                        from collections import OrderedDict
                        new_state_dict = OrderedDict()
                        for k, v in state_dict.items():
                            new_state_dict[k.replace('module.', '')] = v
                        state_dict = new_state_dict
                    ggcnn_model.load_state_dict(state_dict)
                    logger.info(f"GGCNN loaded successfully as state_dict.")
                else:
                    # Load the entire model object.
                    ggcnn_model = torch.load(expert_configs['GGCNN']['weight_path'], map_location=device, weights_only=False)
                    logger.info(f"GGCNN loaded successfully as full model.")

                # This block appears to be a redundant copy of the one above.
                if expert_configs['GGCNN']['weight_path'].endswith('.pth'):
                    logger.info("Detected '.pth' file – loading GGCNN as state_dict and creating model.")
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None)
                    state_dict = torch.load(expert_configs['GGCNN']['weight_path'], map_location=device)
                    # Strip 'module.' prefix if saved from DataParallel.
                    if any(k.startswith('module.') for k in state_dict.keys()):
                        from collections import OrderedDict
                        new_state_dict = OrderedDict()
                        for k, v in state_dict.items():
                            new_state_dict[k.replace('module.', '')] = v
                        state_dict = new_state_dict
                    ggcnn_model.load_state_dict(state_dict)
                    logger.info(f"GGCNN loaded successfully as state_dict.")
                else:
                    # A safer way to load: create a new model and load its state_dict.
                    ggcnn_model = create_model(expert_configs['GGCNN']['model_name'], 1, 300, 300, logger, adapted_experts=None)
                    loaded_model = torch.load(expert_configs['GGCNN']['weight_path'], map_location=device, weights_only=False)
                    ggcnn_model.load_state_dict(loaded_model.state_dict())
                    logger.info(f"GGCNN loaded successfully as full model.")
                ggcnn_model = ggcnn_model.to(device)
            except Exception as e:
                logger.error(f"Failed to load GGCNN: {e}", exc_info=True)
                logger.warning("GGCNN will be set to None - performance will be poor!")
                ggcnn_model = None

            # Load GRCNN expert model.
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
                    grcnn_model.eval() # Set to evaluation mode.
                    logger.info(f"GRCNN loaded successfully and set to evaluation mode.")
                else:
                    logger.error(f"GRCNN weight file not found: {expert_configs['GRCNN']['weight_path']}")
                    grcnn_model = None
            except Exception as e:
                logger.error(f"Failed to load GRCNN: {e}", exc_info=True)
                logger.warning("GRCNN will be set to None - performance will be poor!")
                grcnn_model = None

            # Load GPNN expert model.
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
                    gpnn_model.eval() # Set to evaluation mode.
                    logger.info(f"GPNN loaded successfully and set to evaluation mode.")
                else:
                    logger.error(f"GPNN weight file not found: {expert_configs['GPNN']['weight_path']}")
                    gpnn_model = None
            except Exception as e:
                logger.error(f"Failed to load GPNN: {e}", exc_info=True)
                logger.warning("GPNN will be set to None - performance will be poor!")
                gpnn_model = None

            # Verify that we have enough expert models to proceed.
            loaded_experts = [name for name, model in [('GGCNN', ggcnn_model), ('GRCNN', grcnn_model), ('GPNN', gpnn_model)] if model is not None]
            failed_experts = [name for name, model in [('GGCNN', ggcnn_model), ('GRCNN', grcnn_model), ('GPNN', gpnn_model)] if model is None]
            
            logger.info(f"Successfully loaded experts: {loaded_experts}")
            if failed_experts:
                logger.warning(f"Failed to load experts: {failed_experts}")
            
            if len(loaded_experts) == 0:
                logger.error("No expert models loaded. Cannot proceed."); sys.exit(1)
            elif len(loaded_experts) < 3:
                logger.warning(f"Only {len(loaded_experts)}/3 experts loaded. Continuing with available experts.")

            # Create adapter layers to process expert model outputs.
            adapted_experts = setup_expert_adapters(ggcnn_model, grcnn_model, gpnn_model, device)
            logger.info("Expert adapters created successfully")

        elif args.net_type == 'expert':
            # Just load the dataset for training a single expert model.
            full_dataset = JacquardDataset(args.dataset_path, output_size=(300, 300), dep=True, rgb=True)
        else:
            raise ValueError(f"Invalid network type '{args.net_type}'")
        logger.info(f"Dataset loaded: {type(full_dataset).__name__}, Samples: {len(full_dataset)}")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}", exc_info=True); sys.exit(1)

    # --- Data Splitting ---
    logger.info("Creating data splits...")
    test_indices, fold_splits = create_data_splits(
        full_dataset, train_split=args.train_split_ratio, seed=args.seed,
        images_per_object=args.images_per_object, n_folds=args.n_folds
    )
    if not fold_splits:
        logger.error("No K-Fold splits generated. Cannot proceed."); sys.exit(1)
    
    test_dataset = Subset(full_dataset, test_indices) if test_indices else None
    logger.info(f"Data splits: Test samples: {len(test_dataset) if test_dataset else 0}, Folds: {len(fold_splits)}")

    # Set up Optuna for hyperparameter optimization.
    study_name_prefix = f"{args.model}_{args.net_type}_{curr_time}"
    db_path = os.path.join(args.log_base_dir, "optuna_studies")
    os.makedirs(db_path, exist_ok=True)
    storage_name = f"sqlite:///{os.path.join(db_path, study_name_prefix + '.db')}" # Use a DB to allow resuming.
    logger.info(f"Optuna study storage: {storage_name}")

    # Save data splits for reproducibility.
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
        storage=storage_name, load_if_exists=True, # Allows resuming a study.
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=max(1, args.min_epochs_trial // 2), interval_steps=1)
    )

    logger.info(f"Starting/Resuming Optuna study: {study_name_prefix} ({args.n_trials_per_fold} trials/fold for {len(fold_splits)} folds).")

    # K-fold cross-validation loop.
    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        current_fold_id = fold_idx + 1
        logger.info(f"\n──────── Fold {current_fold_id}/{len(fold_splits)} ────────")
        if not train_idx or not val_idx:
            logger.warning(f"Fold {current_fold_id} has empty train/val splits. Skipping."); continue

        train_dataset_fold = Subset(full_dataset, train_idx)
        val_dataset_fold = Subset(full_dataset, val_idx)
        logger.info(f"Fold {current_fold_id}: Train: {len(train_dataset_fold)}, Val: {len(val_dataset_fold)}")

        # Check if we already completed enough trials for this fold in a previous run.
        completed_trials_for_fold = [
            t for t in study.trials 
            if t.user_attrs.get("fold_id") == current_fold_id and t.state == optuna.trial.TrialState.COMPLETE
        ]
        if len(completed_trials_for_fold) >= args.n_trials_per_fold:
            logger.info(f"Fold {current_fold_id} already has enough completed trials. Skipping.")
            continue
        
        remaining_trials_for_fold = args.n_trials_per_fold - len(completed_trials_for_fold)
        if remaining_trials_for_fold <= 0:
            logger.info(f"Fold {current_fold_id} has enough trials. Skipping."); continue
        
        logger.info(f"Optimizing {remaining_trials_for_fold} trials for Fold {current_fold_id}.")
        # Use a lambda to pass all required arguments to the objective function.
        objective_with_args = lambda trial_obj: objective(trial_obj, train_dataset_fold, val_dataset_fold, args, study_name_prefix, device, 
                                                            current_fold_id, ggcnn_model, grcnn_model, gpnn_model, adapted_experts)
        
        try:
            # Run the hyperparameter search for this fold.
            study.optimize(objective_with_args, n_trials=remaining_trials_for_fold, timeout=None) 
        except Exception as e:
            logger.error(f"Error during Optuna study for fold {current_fold_id}: {e}", exc_info=True)

    if not study.trials: logger.warning("No trials were run in the Optuna study."); sys.exit(1)

    logger.info("\n--- Optuna Study Completed Across All Folds ---")
    overall_best_model_path, best_trial_overall = None, None
    try:
        # Find and log the best trial from the entire study.
        best_trial_overall = study.best_trial
        logger.info(f"Best Trial Overall: #{best_trial_overall.number}, Value (Val GIoU@0.50): {best_trial_overall.value:.4f}")
        logger.info(f"  Params: {best_trial_overall.params}")
        logger.info(f"  User Attrs: {best_trial_overall.user_attrs}")
        overall_best_model_path = best_trial_overall.user_attrs.get("best_model_path_for_trial")
        if overall_best_model_path: logger.info(f"  Best Model Path: {overall_best_model_path}")
        else: logger.warning("  'best_model_path_for_trial' not found in best trial's user_attrs.")
    except (optuna.exceptions.OptunaError, ValueError): 
        logger.warning("Could not find a best trial (e.g., all trials failed or were pruned).")


    # --- Final Evaluation ---
    if overall_best_model_path and os.path.exists(overall_best_model_path) and best_trial_overall:
        logger.info("\n--- Evaluating Overall Best Model on Test Set ---")
        try:
            # Infer model input shape from a sample of the test data.
            temp_loader_for_shape = None
            if test_dataset and len(test_dataset) > 0:
                temp_loader_for_shape = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)
            elif len(full_dataset) > 0:
                logger.warning("Test set is empty, using full dataset for shape inference.")
                temp_loader_for_shape = DataLoader(full_dataset, batch_size=1, shuffle=False, num_workers=1)
            
            if not temp_loader_for_shape:
                raise ValueError("Cannot determine model input shape; datasets are empty.")

            input_channels_test, img_height_test, img_width_test = get_model_input_details(temp_loader_for_shape, device)
            del temp_loader_for_shape; gc.collect()

            # Create and load the best model for final testing.
            final_model_for_test = create_model(args.model, input_channels_test, img_height_test, img_width_test, logger, adapted_experts=adapted_experts)
            final_model_for_test.load_state_dict(torch.load(overall_best_model_path, map_location=device))
            
            if torch.cuda.device_count() > 1: final_model_for_test = nn.DataParallel(final_model_for_test)
            final_model_for_test = final_model_for_test.to(device)
            final_model_for_test.eval()

            if test_dataset and len(test_dataset) > 0:
                eval_bs = best_trial_overall.params.get('batch_size', args.fixed_bs or 16)
                test_loader = DataLoader(test_dataset, batch_size=eval_bs, shuffle=False, num_workers=0, pin_memory=False)
                logger.info(f"Test loader: {len(test_loader)} batches, BS: {eval_bs}")
                
                # Run evaluation on the unseen test set.
                test_results = evaluate(
                    final_model_for_test, 0, 0, test_loader, adapted_experts, 
                    ggcnn_model, grcnn_model, gpnn_model, device, "final_test", args.use_amp
                )
                logger.info(f"Final Test Results (Model: {overall_best_model_path}):")
                logger.info(f"  Loss: {test_results['loss']:.4f}")
                logger.info(f"  IOU@0.25: {test_results['iou_025']:.4f}, IOU@0.50: {test_results['iou_050']:.4f}")
                logger.info(f"  GIoU@0.25: {test_results['giou_025']:.4f}, GIoU@0.50: {test_results['giou_050']:.4f}")
                
                # Save detailed results to a CSV.
                eval_results_dir = os.path.join(args.log_base_dir, study_name_prefix, "test_results")
                os.makedirs(eval_results_dir, exist_ok=True)
                test_df_path = os.path.join(eval_results_dir, f"test_results_{args.model}_{curr_time}.csv")
                test_results['detailed_results_df'].to_csv(test_df_path, index=False)
                logger.info(f"Saved test evaluation DataFrame to {test_df_path}")
            
                # Update W&B summary with final results.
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
            
            # Clean up GPU memory.
            del final_model_for_test
            if 'test_loader' in locals(): del test_loader
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        except Exception as e:
            logger.error(f"Failed to evaluate best model on test set: {e}", exc_info=True)
            
        logger.info("\n--- Evaluating Overall Best Model on ENTIRE Full Dataset ---")
        if full_dataset and len(full_dataset) > 0:
            try:
                # Infer input shape from the full dataset.
                temp_loader_full = DataLoader(full_dataset, batch_size=1, shuffle=False, num_workers=0)
                input_channels_full, img_height_full, img_width_full = get_model_input_details(temp_loader_full, device)
                del temp_loader_full; gc.collect()

                # Re-create and load the best model again for safety.
                model_for_full_eval = create_model(args.model, input_channels_full, img_height_full, img_width_full, logger, adapted_experts=adapted_experts)
                model_for_full_eval.load_state_dict(torch.load(overall_best_model_path, map_location=device))

                if torch.cuda.device_count() > 1: model_for_full_eval = nn.DataParallel(model_for_full_eval)
                model_for_full_eval = model_for_full_eval.to(device)
                model_for_full_eval.eval()

                eval_bs_full = best_trial_overall.params.get('batch_size', args.fixed_bs or 16)
                full_dataset_loader = DataLoader(full_dataset, batch_size=eval_bs_full, shuffle=False, num_workers=0, pin_memory=False)
                logger.info(f"Full dataset loader for final evaluation: {len(full_dataset_loader)} batches, BS: {eval_bs_full}")

                # Evaluate performance on all available data.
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
                
                # Clean up GPU memory.
                del model_for_full_eval, full_dataset_loader
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()

            except Exception as e:
                logger.error(f"Failed to evaluate best model on the full dataset: {e}", exc_info=True)
        else:
            logger.warning("Full dataset is empty. Skipping final full dataset evaluation.")

    else:
        logger.warning("Skipping final evaluation: No best model found or the model file is missing.")

    logger.info(f"--- Script Finished at {datetime.now().strftime('%Y%m%d_%H%M%S')} ---")

if __name__ == '__main__':
    sys.path.append('/home/vmullur/en_learning')
    main()