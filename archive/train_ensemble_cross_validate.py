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
from sklearn.model_selection import KFold

from Datasets.expert_out import ExpertOutDataset
from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.weighted_model import FGWENN
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Resnet34.model import GraspResnet34

from utils.common import post_process_output
from utils.dataset_processing import evaluation

# Setting up logging
log_filename = f"./logs/training_cv_{int(time.time())}.log"
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler(log_filename, mode='w'),
                        logging.StreamHandler(sys.stdout)
                    ])

logger = logging.getLogger(__name__)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def create_model(model_name, input_shape):
    """Create model instance based on model name and input shape."""
    if model_name == 'FGENN':
        return FGENN(input_shape[0])
    elif model_name == 'FGWENN':
        return FGWENN(4, (input_shape[0] - 4) // 3)
    elif model_name == 'UNetENN':
        return UNetENN(input_shape[0])
    elif model_name == 'GraspResnet34':
        return GraspResnet34(input_shape[0], (input_shape[1], input_shape[2]))
    else:
        raise ValueError(f"Unrecognized model {model_name}")

def train_fold(model, train_loader, optimizer, batches_per_epoch, epoch):
    """Training function for a single epoch."""
    results = {'loss': 0, 'losses': {}}
    model.train()
    batch_idx = 0
    
    while batch_idx < batches_per_epoch:
        for x, y, _ in train_loader:
            batch_idx += 1
            if batch_idx >= batches_per_epoch:
                break

            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = model.compute_loss(xc, yc)
            loss = lossd['loss']

            results['loss'] += loss.item()
            for ln, l in lossd['losses'].items():
                if ln not in results['losses']:
                    results['losses'][ln] = 0
                results['losses'][ln] += l.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_idx % 100 == 0:
                logger.info(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {loss.item():.4f}')

    results['loss'] /= batch_idx
    for l in results['losses']:
        results['losses'][l] /= batch_idx

    return results

def evaluate(model, data_loader, split_name="test"):
    """Evaluate the model on the given dataset split."""
    model.eval()
    results = {'correct': 0, 'failed': 0, 'loss': 0, 'losses': {}}
    
    with torch.no_grad():
        for x, y, didx in data_loader:
            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = model.compute_loss(xc, yc)
            
            q_out, ang_out, w_out = post_process_output(
                lossd['pred']['pos'], lossd['pred']['cos'],
                lossd['pred']['sin'], lossd['pred']['width']
            )
            
            s = evaluation.calculate_iou_match(
                q_out, ang_out,
                data_loader.dataset.dataset.get_grasps(didx),
                no_grasps=1,
                grasp_width=w_out
            )
            
            if s:
                results['correct'] += 1
            else:
                results['failed'] += 1

    iou = results['correct'] / (results['correct'] + results['failed'])
    logger.info(f"{split_name} Set - Correct: {results['correct']}, Failed: {results['failed']}, IOU: {iou:.4f}")
    
    return iou

def cross_validate(dataset, args, params):
    """Perform k-fold cross-validation."""
    n_folds = 5
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_results = []
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(range(len(dataset)))):
        logger.info(f"\nStarting Fold {fold + 1}/{n_folds}")
        
        # Create data loaders for this fold
        train_loader = DataLoader(
            Subset(dataset, train_idx),
            batch_size=params['batch_size'],
            shuffle=True
        )
        test_loader = DataLoader(
            Subset(dataset, test_idx),
            batch_size=1,
            shuffle=False
        )
        
        # Initialize model and optimizer
        model = create_model(args.model, dataset[0][0].shape)
        model = model.to(device)
        optimizer = optim.AdamW(model.parameters(), lr=params['learning_rate'])
        
        # Training loop
        best_iou = 0
        best_model_state = None
        
        for epoch in range(args.epochs):
            # Train
            train_results = train_fold(
                model, train_loader, optimizer,
                params['batches_per_epoch'], epoch
            )
            
            # Evaluate
            test_iou = evaluate(model, test_loader, f"Fold {fold + 1} Test")
            
            # Save best model for this fold
            if test_iou > best_iou:
                best_iou = test_iou
                best_model_state = model.state_dict().copy()
                
                # Save model checkpoint
                checkpoint_path = os.path.join(
                    args.out_dir,
                    f'fold_{fold + 1}_epoch_{epoch}_iou_{test_iou:.4f}.pt'
                )
                torch.save({
                    'fold': fold + 1,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'iou': test_iou,
                    'params': params
                }, checkpoint_path)
                torch.save(model, os.path.join(args.out_dir, f'cv_model_fold_{fold + 1}_epoch_{epoch}_iou_{test_iou:.4f}'))
        
        fold_results.append(best_iou)
        logger.info(f"Fold {fold + 1} Best IOU: {best_iou:.4f}")
    
    mean_iou = np.mean(fold_results)
    std_iou = np.std(fold_results)
    logger.info(f"\nCross-validation results:")
    logger.info(f"Mean IOU: {mean_iou:.4f} ± {std_iou:.4f}")
    
    return mean_iou, std_iou

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, required=True, help='Output directory for trained models')
    parser.add_argument('--dataset-path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs for training')
    parser.add_argument('--model', type=str, default='UNetENN', help='Model type: [FGENN, FGWENN, UNetENN, GraspResnet34]')
    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Load dataset
    dataset = ExpertOutDataset(args.dataset_path)
    logger.info(f"Dataset size: {len(dataset)}")
    
    # Use the best hyperparameters from previous tuning
    best_params = {
        'learning_rate': 0.0005464715143918513,
        'batch_size': 32,
        'batches_per_epoch': 1250
    }
    
    # Perform cross-validation
    mean_iou, std_iou = cross_validate(dataset, args, best_params)