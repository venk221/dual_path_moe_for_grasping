import argparse
import os
import sys
import time
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim

from Datasets.expert_out import ExpertOutDataset
# from Datasets.graspnet import Dataset as GraspNetDataset

from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.weighted_model import FGWENN
from Ensembles.Unet.model_01 import UNetENN
from Ensembles.Resnet34.model import GraspResnet34

from utils.common import post_process_output
from utils.dataset_processing import evaluation

sys.path.append('/home/vkapoor/ensemble_learning') # added for utils

logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler(f"./logs/training_{time.time()}.log", mode='w')
                        # logging.StreamHandler()
                    ])

# Ensure each log is instantly flushed
for handler in logging.getLogger().handlers:
    handler.flush()

if torch.cuda.is_available():
    device = torch.device('cuda:0')
    print('Running on CUDA')
    logging.info('Running on CUDA')
else:
    device = torch.device('cpu')
    print('Running on CPU')
    logging.info('Running on CPU')


def validate(net, val_data, batches_per_epoch):
    """
    Run validation.
    :param net: Network
    :param val_data: Validation Dataset
    :param batches_per_epoch: Number of batches to run
    :return: Successes, Failures and Losses
    """
    net.eval()

    results = {
        'correct': 0,
        'failed': 0,
        'loss': 0,
        'losses': {

        }
    }

    ld = len(val_data)

    with torch.no_grad():
        batch_idx = 0
        while batch_idx < batches_per_epoch:
            for x, y, didx in val_data:
                batch_idx += 1
                if batches_per_epoch is not None and batch_idx >= batches_per_epoch:
                    break

                xc = x.to(device)
                yc = [yy.to(device) for yy in y]
                lossd = net.compute_loss(xc, yc)

                loss = lossd['loss']

                results['loss'] += loss.item()/ld
                for ln, l in lossd['losses'].items():
                    if ln not in results['losses']:
                        results['losses'][ln] = 0
                    results['losses'][ln] += l.item()/ld

                q_out, ang_out, w_out = post_process_output(lossd['pred']['pos'], lossd['pred']['cos'],
                                                            lossd['pred']['sin'], lossd['pred']['width'])

                s = evaluation.calculate_iou_match(q_out, ang_out,
                                                   val_data.dataset.get_grasps(didx),
                                                   no_grasps=1,
                                                   grasp_width=w_out,
                                                   )

                if s:
                    results['correct'] += 1
                else:
                    results['failed'] += 1

    return results


def train(epoch, net, train_data, optimizer, batches_per_epoch):
    """
    Run one training epoch
    :param epoch: Current epoch
    :param net: Network
    :param train_data: Training Dataset
    :param optimizer: Optimizer
    :param batches_per_epoch:  Data batches to train on
    :return:  Average Losses for Epoch
    """
    results = {
        'loss': 0,
        'losses': {
        }
    }

    net.train()

    batch_idx = 0
    # Use batches per epoch to make training on different sized datasets (cornell/jacquard) more equivalent.
    while batch_idx < batches_per_epoch:
        print(f'{batch_idx} / {batches_per_epoch}')
        logging.info(f'{batch_idx} / {batches_per_epoch}')
        for x, y, _ in train_data:
            batch_idx += 1
            if batch_idx >= batches_per_epoch:
                break

            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)

            loss = lossd['loss']

            if batch_idx % 100 == 0:
                print('Epoch: {}, Batch: {}, Loss: {:0.4f}'.format(epoch, batch_idx, loss.item()))
                logging.info('Epoch: {}, Batch: {}, Loss: {:0.4f}'.format(epoch, batch_idx, loss.item()))

            results['loss'] += loss.item()
            for ln, l in lossd['losses'].items():
                if ln not in results['losses']:
                    results['losses'][ln] = 0
                results['losses'][ln] += l.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    results['loss'] /= batch_idx
    for l in results['losses']:
        results['losses'][l] /= batch_idx

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, required=True, help='Output directory of trained models')
    parser.add_argument('--dataset-path', type=str, help='Path to dataset', required=True)
    parser.add_argument('--split', type=float, default=0.8, help='Split data here for train/test')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--batches-per-epoch', type=int, default=1000, help='Number of batches per epoch to train for')
    parser.add_argument('--val-batches', type=int, default=250, help='Number of batches to be used for validation')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs for training')
    parser.add_argument('--model', type=str, default='UNetENN', help='Model to use, one of [FGENN, FGWENN, EXPFGWENN]')
    args = parser.parse_args()

    # Initialize datasets
    # Load Dataset
    print('Loading {} dataset...'.format(args.dataset_path))
    logging.info('Loading {} dataset...'.format(args.dataset_path))
    train_dataset = ExpertOutDataset(args.dataset_path, start=0.0, end=args.split)
    val_dataset = ExpertOutDataset(args.dataset_path, start=args.split, end=1.0)

    train_data = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )
    val_data = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False
    )

    # Initialize network
    # We can use the network to get the input channels we expect
    if args.model == 'FGENN':
        network = FGENN(train_dataset[0][0].shape[0])
        print("Using network: FGENN")
        logging.info("Using network: FGENN")
    elif args.model == 'FGWENN':
        network = FGWENN(4, (train_dataset[0][0].shape[0] - 4) // 3)
        print("Using network: FGWENN")
        logging.info("Using network: FGWENN")
    elif args.model == 'UNetENN':
        network = UNetENN(train_dataset[0][0].shape[0])
        print("Using network: UNetENN")
        logging.info("Using network: UNetENN")
    elif args.model == 'GraspResnet34':
        network = GraspResnet34(train_dataset[0][0].shape[0], (train_dataset[0][0].shape[1], train_dataset[0][0].shape[2]))
        print("Using network: GraspResnet34")
        logging.info("Using network: GraspResnet34")
    else:
        print(f'Unrecognized model {args.model}')
        return 2

    
    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        # dim = 0 [30, xxx] -> [10, ...], [10, ...], [10, ...] on 3 GPUs
        network = nn.DataParallel(network)
    
    network = network.to(device)
    optimizer = optim.Adam(network.parameters(), lr=1e-4)

    print('Created and setup all datasets, beginning training')
    logging.info('Created and setup all datasets, beginning training')
    best_iou = 0.0

    for handler in logging.getLogger().handlers:
        handler.flush()

    for epoch in range(args.epochs):
        print('Beginning Epoch {:02d}'.format(epoch))
        logging.info('Beginning Epoch {:02d}'.format(epoch))
        train_results = train(epoch, network, train_data, optimizer, args.batches_per_epoch)

        # Run Validation
        print('Validating...')
        logging.info('Validating...')
        test_results = validate(network, val_data, args.val_batches)
        print('%d/%d = %f' % (test_results['correct'], test_results['correct'] + test_results['failed'],
                              test_results['correct']/(test_results['correct']+test_results['failed'])))
        logging.info('%d/%d = %f' % (test_results['correct'], test_results['correct'] + test_results['failed'],
                              test_results['correct']/(test_results['correct']+test_results['failed'])))

        # Save best performing network
        iou = test_results['correct'] / (test_results['correct'] + test_results['failed'])
        if iou > best_iou or epoch == 0 or (epoch % 10) == 0:
            if not os.path.exists(args.out_dir):
                # If the directory doesn't exist, create it
                os.makedirs(args.out_dir)
            torch.save(network, os.path.join(args.out_dir, 'epoch_%02d_iou_%0.2f' % (epoch, iou)))
            torch.save(network.state_dict(), os.path.join(args.out_dir, 'epoch_%02d_iou_%0.2f_statedict.pt' % (epoch, iou)))
            best_iou = iou
        for handler in logging.getLogger().handlers:
            handler.flush()


if __name__ == '__main__':
    main()
