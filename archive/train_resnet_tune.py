import argparse
import os
import sys
import time
import logging
import optuna
from optuna import Trial
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
import numpy as np

from Datasets.expert_out_alt_2 import ExpertOutDataset

from Experts.Residual.inference.models.grconvnet import GenerativeResnet

from utils.common import post_process_output
from utils.dataset_processing import evaluation

# Setting up logging
log_filename = f"./logs/training_{int(time.time())}.log"
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler(log_filename, mode='w'),
                        logging.StreamHandler(sys.stdout)
                    ])

logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f'Running on {device}')

def create_data_splits(dataset, train_split=0.8, val_split=0.1, test_split=0.1):
    """Create indices for train, validation, and test splits."""
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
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
    
    logger.info(f"Starting evaluation on {split_name} set")
    
    try:
        with torch.no_grad():
            for id, (x, y, didx) in enumerate(data_loader):
                xc = x.to(device)
                yc = [yy.to(device) for yy in y]
                lossd = net.compute_loss(xc, yc)
                
                q_out, ang_out, w_out = post_process_output(
                    lossd['pred']['pos'], lossd['pred']['cos'],
                    lossd['pred']['sin'], lossd['pred']['width']
                )
                
                s = evaluation.calculate_iou_match(
                    q_out, ang_out,
                    data_loader.dataset.dataset.get_grasps(didx),
                    no_grasps=2,
                    grasp_width=w_out
                )

                if id % 10 == 0:
                    logger.info(f'Evaluated {id} / {len(data_loader)}')
                
                if s:
                    results['correct'] += 1
                else:
                    results['failed'] += 1
                total_samples += 1
                
        iou = results['correct'] / (results['correct'] + results['failed'])
        logger.info(f"{split_name.capitalize()} Set Results:")
        logger.info(f"Total samples: {total_samples}")
        logger.info(f"Correct predictions: {results['correct']}")
        logger.info(f"Failed predictions: {results['failed']}")
        logger.info(f"IOU: {iou:.4f}")
        
    except Exception as e:
        logger.error(f"Error during {split_name} evaluation: {str(e)}", exc_info=True)
        
    return results

def objective(trial: Trial, full_dataset, args):
    """Optuna objective function for hyperparameter optimization."""
    logger.info("Starting new trial with Optuna")
    try:
        # Suggest hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_int("batch_size", 8, 32, step=8)
        epochs = trial.suggest_int("epochs", 10, 22, step=4)
        hyperparams = {
            "learning_rate" : learning_rate,
            "batch_size" : batch_size,
            "epochs" : epochs
        }
        # learning_rate = 0.0005464715143918513
        # batch_size = 32
        # batches_per_epoch = 1250

        train_indices, val_indices, test_indices = create_data_splits(full_dataset, 0.8, 0.1, 0.1)
    
        # Create dataset subsets
        train_dataset = Subset(full_dataset, train_indices)
        val_dataset = Subset(full_dataset, val_indices)
        # test_dataset = Subset(full_dataset, test_indices)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
        # test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        
        logger.info(f"Trial parameters: learning_rate={learning_rate}, batch_size={batch_size}, epochs={epochs}")

        # Initialize model
        # if args.model == 'FGENN':
        #     network = FGENN(train_loader.dataset.dataset[0][0].shape[0])
        # elif args.model == 'FGWENN':
        #     network = FGWENN(4, (train_loader.dataset.dataset[0][0].shape[0] - 4) // 3)
        # elif args.model == 'UNetENN':
        #     network = UNetENN(train_loader.dataset.dataset[0][0].shape[0])
        # elif args.model == 'GraspResnet34':
        #     shape = train_loader.dataset.dataset[0][0].shape
        #     network = GraspResnet34(shape[0], (shape[1], shape[2]))
        # else:
        #     raise ValueError(f"Unrecognized model {args.model}")

        network = GenerativeResnet(input_channels=4)

        network = network.to(device)
        optimizer = optim.AdamW(network.parameters(), lr=learning_rate)
        best_iou = 0.0
        best_model_path = None

        for epoch in range(epochs):
            # Training
            network.train()
            train_results = train(epoch, network, train_loader, optimizer, batches_per_epoch)
            
            # Validation
            val_results = evaluate(network, val_loader, "validation")
            iou = val_results['correct'] / (val_results['correct'] + val_results['failed'])
            
            logger.info(f'Epoch {epoch}: IOU={iou:.4f}')
            
            # Save best model
            if iou > best_iou:
                best_iou = iou
                if not os.path.exists(args.out_dir):
                    os.makedirs(args.out_dir)
                torch.save(network, os.path.join(args.out_dir, 'epoch_%02d_iou_%0.2f' % (epoch, iou)))
                torch.save(network.state_dict(), os.path.join(args.out_dir, 'epoch_%02d_iou_%0.2f_statedict.pt' % (epoch, iou)))
                best_model_path = os.path.join(args.out_dir, f'best_model_iou_{iou:.4f}.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': network.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'iou': iou,
                    'trial_params': trial.params
                }, best_model_path)
                logger.info(f"Saved best model with IOU: {iou:.4f}")

            trial.report(iou, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return best_iou, best_model_path, hyperparams
    
    except Exception as e:
        logger.error(f"Error during trial execution: {str(e)}", exc_info=True)
        raise

def train(epoch, net, train_data, optimizer, batches_per_epoch):
    """Training function for a single epoch."""
    results = {'loss': 0, 'losses': {}}
    net.train()
    batch_idx = 0
    
    # while batch_idx < batches_per_epoch:
    for batch_id, (x, y, _) in enumerate(train_data):
        batch_idx += 1
        # if batch_idx >= batches_per_epoch:
        #     break

        xc = x.to(device)
        yc = [yy.to(device) for yy in y]
        lossd = net.compute_loss(xc, yc)
        loss = lossd['loss']

        results['loss'] += loss.item()
        for ln, l in lossd['losses'].items():
            if ln not in results['losses']:
                results['losses'][ln] = 0
            results['losses'][ln] += l.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch_id % 5 == 0:
            logger.info(f'Epoch: {epoch}, mini Batch: {batch_id}, total mini batches: {len(train_data)} Loss: {loss.item():.8f}')
            # print(f'p_loss: {lossd["losses"]["p_loss"].item()} width_loss: {lossd["losses"]["width_loss"].item()} sin_loss: {lossd["losses"]["sin_loss"].item()} cos_loss: {lossd["losses"]["cos_loss"].item()}')
            print(f'p_loss: {lossd["losses"]["p_loss"].item()} width_loss: {lossd["losses"]["width_loss"].item()} angle_loss: {lossd["losses"]["angle_loss"]}')

    results['loss'] /= batch_idx
    for l in results['losses']:
        results['losses'][l] /= batch_idx

    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, required=True, help='Output directory of trained models')
    parser.add_argument('--dataset-path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size (default; overridden by Optuna)')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs for training')
    parser.add_argument('--model', type=str, default='UNetENN', help='Model to use, one of [FGENN, FGWENN, UNetENN, GraspResnet34]')
    parser.add_argument('--n-trials', type=int, default=20, help='Number of Optuna trials')
    args = parser.parse_args()

    # Load the full dataset
    full_dataset = ExpertOutDataset(args.dataset_path, experts=[])
    
    # Create 80-10-10 splits
    train_indices, val_indices, test_indices = create_data_splits(full_dataset, 0.8, 0.1, 0.1)
    
    # Create dataset subsets
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    logger.info(f"Dataset splits: Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Create and run Optuna study
    study = optuna.create_study(direction="maximize")
    best_iou = 0
    best_model_path = None
    best_hyperparams = None
    for trial_num in range(args.n_trials):
        logger.info(f"Starting trial {trial_num + 1}/{args.n_trials}")
        trial_iou, trial_model_path, trial_hyperparams = objective(study.ask(), full_dataset, args)
        
        if trial_iou > best_iou:
            best_iou = trial_iou
            best_model_path = trial_model_path
            best_hyperparams = trial_hyperparams

    logger.info("Best hyperparams: ")
    logger.info(str(best_hyperparams))
    
    # Load best model and evaluate on test set
    logger.info("\nEvaluating best model on test set...")
    checkpoint = torch.load(best_model_path)
    logger.info(best_model_path)
    
    # Initialize model with best parameters
    if args.model == 'FGENN':
        best_model = FGENN(train_loader.dataset.dataset[0][0].shape[0])
    elif args.model == 'FGWENN':
        best_model = FGWENN(4, (train_loader.dataset.dataset[0][0].shape[0] - 4) // 3)
    elif args.model == 'UNetENN':
        best_model = UNetENN(train_loader.dataset.dataset[0][0].shape[0])
    elif args.model == 'GraspResnet34':
        shape = train_loader.dataset.dataset[0][0].shape
        best_model = GraspResnet34(shape[0], (shape[1], shape[2]))
    
    best_model.load_state_dict(checkpoint['model_state_dict'])
    best_model = best_model.to(device)
    
    # Evaluate on test set
    test_results = evaluate(best_model, test_loader, "test")
    final_iou = test_results['correct'] / (test_results['correct'] + test_results['failed'])
    
    logger.info(f"\nFinal Test Set IOU: {final_iou:.4f}")
