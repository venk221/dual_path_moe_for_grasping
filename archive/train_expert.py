import argparse
import os
import sys
import time
from datetime import datetime
import logging
import optuna
from optuna import Trial
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

from Datasets.expert_out_alt_2 import ExpertOutDataset
from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.weighted_model import FGWENN
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Resnet34.model import GraspResnet34
from Ensembles.Unet_pp.Unet_3Plus import UNet_3Plus
from Ensembles.HiFormer.HiFormer import HiFormer
from Experts.Mamba.vmunet import VMUNet
# from Experts.STAMamba.unet.unet_stvit import UNet_STA
from Experts.STAVSSMamba.unet.unet_stvit import UNet_STA_Mamba
from Experts.STA_Unet.unet.unet_stvit import UNet_STA
from Experts.Generative.models.ggcnn import GGCNN
from Experts.Residual.inference.models.grconvnet import GenerativeResnet
from Experts.GPNN.model import GatedPixelCNN

from utils.common import post_process_output, save_loss_and_iou_histogram_plot
from utils.dataset_processing import evaluation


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

def evaluate(net, data_loader, split_name="test", expert_name=None):
    """Evaluate the model on the given dataset split."""
    net.eval()
    results = {'correct': 0, 'failed': 0, 'loss': 0, 'losses': {}}
    total_samples = 0
    
    logger.info(f"Starting evaluation on {split_name} set")
    
    try:
        with torch.no_grad():
            for id, (x, y, didx) in enumerate(data_loader):
                xc = x.to(device)
                if expert_name == "GGCNN":
                    xc = xc[:, :1, :, :]
                yc = [yy.to(device) for yy in y]
                lossd = net.compute_loss(xc, yc)
                loss = lossd['loss']
                results['loss'] += loss.item()
                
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
        results['loss'] /= len(data_loader.dataset)
        logger.info(f"{split_name.capitalize()} Set Results:")
        logger.info(f"Total samples: {total_samples}")
        logger.info(f"Correct predictions: {results['correct']}")
        logger.info(f"Failed predictions: {results['failed']}")
        logger.info(f"IOU: {iou:.4f}")
        
    except Exception as e:
        logger.error(f"Error during {split_name} evaluation: {str(e)}", exc_info=True)
        
    return results

def objective(trial: Trial, train_dataset, val_dataset, args):
    """Optuna objective function for hyperparameter optimization."""
    logger.info("Starting new trial with Optuna")
    try:
        # Suggest hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        # batch_size = trial.suggest_int("batch_size", 8, 32, step=8)
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
        epochs = trial.suggest_int("epochs", 15, 35, step=5)
        hyperparams = {
            "learning_rate" : learning_rate,
            "batch_size" : batch_size,
            "epochs" : epochs
        }
        # learning_rate = 0.0005464715143918513
        # batch_size = 16
        # epochs = 5

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
        
        logger.info(f"Trial parameters: learning_rate={learning_rate}, batch_size={batch_size}, epochs={epochs}")

        # Initialize model
        if args.model == 'FGENN':
            network = FGENN(train_loader.dataset.dataset[0][0].shape[0])
            logger.info(f"Model -  {args.model}")
        elif args.model == 'FGWENN':
            network = FGWENN(4, (train_loader.dataset.dataset[0][0].shape[0] - 4) // 3)
            logger.info(f"Model -  {args.model}")
        elif args.model == 'UNetENN':
            network = UNetENN(train_loader.dataset.dataset[0][0].shape[0])
            logger.info(f"Model -  {args.model}")
        elif args.model == 'GraspResnet34':
            shape = train_loader.dataset.dataset[0][0].shape
            network = GraspResnet34(shape[0], (shape[1], shape[2]))
            logger.info(f"Model -  {args.model}")
        elif args.model == 'GGCNN':
            network = GGCNN(1)
            logger.info(f"Model -  {args.model}")
        elif args.model == 'GRCNN':
            network = GenerativeResnet(input_channels=4)
            logger.info(f"Model -  {args.model}")
        elif args.model == 'GPNN':
            network= GatedPixelCNN(in_channels=4, out_channels=4, n_gated=5, gated_channels=32, head_channels=6)
            logger.info(f"Model -  {args.model}")
        elif args.model == 'UNet_3Plus':
            shape = train_loader.dataset.dataset[0][0].shape
            network = UNet_3Plus(in_channels=shape[0])
        elif args.model == "HiFormer":
            shape = train_loader.dataset.dataset[0][0].shape
            network = HiFormer(in_chans=shape[0]) # dont change the img_size, we account for it in the InConv()
        elif args.model == "Unet_STA_Mamba":
            network = UNet_STA_Mamba(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == "Unet_STA":
            network = UNet_STA(train_loader.dataset.dataset[0][0].shape[0])
        elif args.model == "VMUnet":
            network = VMUNet(input_channels=train_loader.dataset.dataset[0][0].shape[0])
        else:
            raise ValueError(f"Unrecognized model {args.model}")
        print(f"Initialized model: {type(network).__name__}")
        logger.info(f"Initialized model: {type(network).__name__}")

        # network = VMUNet(input_channels=4, dims=[64, 128, 256, 512], dims_decoder=[512, 256, 128, 64], depths=[3, 4, 5, 6], depths_decoder=[6, 5, 4, 3])
        # network = UNet_STA(4)

        network = network.to(device)
        optimizer = optim.AdamW(network.parameters(), lr=learning_rate)
        best_iou = 0.0
        best_model_path = None

        total_loss = []
        p_losses = []
        width_losses = []
        sin_losses = []
        cos_losses = []
        val_ious = []
        val_losses = []

        for epoch in range(epochs):
            # Training
            network.train()
            train_results = train(epoch, network, train_loader, optimizer, expert_name=args.model)

            total_loss.append(train_results['loss'])
            p_losses.append(train_results['losses'].get('p_loss', 0))
            width_losses.append(train_results['losses'].get('width_loss', 0))
            sin_losses.append(train_results['losses'].get('sin_loss', 0))
            cos_losses.append(train_results['losses'].get('cos_loss', 0))
            
            # Validation
            val_results = evaluate(network, val_loader, "validation", expert_name=args.model)
            iou = val_results['correct'] / (val_results['correct'] + val_results['failed'])
            val_ious.append(iou)
            val_losses.append(val_results['loss'])
            
            logger.info(f'Epoch {epoch}: IOU={iou:.4f}')
            
            # Save best model
            if iou > best_iou:
                best_iou = iou
                if not os.path.exists(args.out_dir):
                    os.makedirs(args.out_dir)

                # best_model_path = os.path.join(args.out_dir, f'trial_{trial.number}_epoch_{epoch:02d}_iou_{iou:.2f}')
                best_model_path = os.path.join(args.out_dir, f'trial_{trial.number}_epoch_{epoch:02d}_iou_{iou:.4f}_lr_{learning_rate}_{time.time()}')
                torch.save(network, best_model_path)
            
                logger.info(f"Saved best model with IOU: {iou:.4f}")

            trial.report(iou, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        save_loss_and_iou_histogram_plot(total_loss, p_losses, width_losses, sin_losses, cos_losses, val_ious, val_losses, filename=os.path.join(args.out_dir, f'loss_plot_{epochs}_{batch_size}_{learning_rate}.png'))
        logger.info("saved loss plot")

        return best_iou, best_model_path, hyperparams
    
    except Exception as e:
        logger.error(f"Error during trial execution: {str(e)}", exc_info=True)
        raise

def train(epoch, net, train_data, optimizer, batches_per_epoch=None, expert_name=None):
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
        if expert_name == "GGCNN":
            xc = xc[:, :1, :, :]
        yc = [yy.to(device) for yy in y]
        # print("yc shape", yc[1].shape)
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
            logger.info(f'p_loss: {lossd["losses"]["p_loss"].item()} width_loss: {lossd["losses"]["width_loss"].item()} sin_loss: {lossd["losses"]["sin_loss"].item()} cos_loss: {lossd["losses"]["cos_loss"].item()}')
            # print(f'p_loss: {lossd["losses"]["p_loss"].item()} width_loss: {lossd["losses"]["width_loss"].item()} angle_loss: {lossd["losses"]["angle_loss"]}')

    results['loss'] /= batch_idx
    for l in results['losses']:
        results['losses'][l] /= batch_idx

    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, required=True, help='Output directory of trained models')
    parser.add_argument('--dataset-path', type=str, required=True, help='Path to dataset')
    # parser.add_argument('--batch-size', type=int, default=8, help='Batch size (default; overridden by Optuna)')
    # parser.add_argument('--epochs', type=int, default=20, help='Number of epochs for training')
    parser.add_argument('--model', type=str, default='UNetENN', help='Model to use, one of [FGENN, FGWENN, UNetENN, GraspResnet34]')
    parser.add_argument('--n-trials', type=int, default=20, help='Number of Optuna trials')
    args = parser.parse_args()

    curr_time = (datetime.fromtimestamp(int(time.time()))).strftime("%Y_%m_%d_%H_%M_%S")
    log_filename = f"./logs/training_{args.model}_{curr_time}.log"
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[
                            logging.FileHandler(log_filename, mode='w'),
                            logging.StreamHandler(sys.stdout)
                        ])

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Add handlers if not already attached
    if not logger.hasHandlers():
        logger.addHandler(logging.FileHandler(log_filename, mode='w'))
        logger.addHandler(logging.StreamHandler(sys.stdout))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Running on {device}')


    # Load the full dataset
    full_dataset = ExpertOutDataset(args.dataset_path, experts=[])
    # Create 80-10-10 splits
    train_indices, val_indices, test_indices = create_data_splits(full_dataset, 0.8, 0.1, 0.1)
    
    # Create dataset subsets
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)
    
    # Create and run Optuna study
    study = optuna.create_study(direction="maximize")
    best_iou = 0
    best_model_path = None
    best_hyperparams = None
    for trial_num in range(args.n_trials):
        logger.info(f"Starting trial {trial_num + 1}/{args.n_trials}")
        trial_iou, trial_model_path, trial_hyperparams = objective(study.ask(), train_dataset, val_dataset, args)
        
        if trial_iou > best_iou:
            best_iou = trial_iou
            best_model_path = trial_model_path
            best_hyperparams = trial_hyperparams

    logger.info("Best hyperparams: ")
    logger.info(str(best_hyperparams))
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=best_hyperparams['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    logger.info(f"Test Dataset splits: Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Load best model and evaluate on test set
    logger.info("\nEvaluating best model on test set...")
    best_model = torch.load(best_model_path)
    best_model = best_model.to(device)
    logger.info(best_model_path)    
    
    # # Initialize model with best parameters
    # if args.model == 'FGENN':
    #     best_model = FGENN(train_loader.dataset.dataset[0][0].shape[0])
    # elif args.model == 'FGWENN':
    #     best_model = FGWENN(4, (train_loader.dataset.dataset[0][0].shape[0] - 4) // 3)
    # elif args.model == 'UNetENN':
    #     best_model = UNetENN(train_loader.dataset.dataset[0][0].shape[0])
    # elif args.model == 'GraspResnet34':
    #     shape = train_loader.dataset.dataset[0][0].shape
    #     best_model = GraspResnet34(shape[0], (shape[1], shape[2]))
    
    # best_model.load_state_dict(checkpoint['model_state_dict'])
    
    
    # Evaluate on test set
    test_results = evaluate(best_model, test_loader, "test", expert_name=args.model)
    final_iou = test_results['correct'] / (test_results['correct'] + test_results['failed'])
    
    logger.info(f"\nFinal Test Set IOU: {final_iou:.4f}")







