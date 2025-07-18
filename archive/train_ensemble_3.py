'''
using the whole training dataset for hyperparameter tunning and - channle size - dropout - change split to 80/10/10
'''
import argparse
import os
import json
import logging
import sys
import numpy as np
import datetime
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torchsummary import summary
# from sklearn.model_selection import train_test_split
import tensorboardX
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from Datasets.expert_out_alt_2 import ExpertOutDataset
from Ensembles.FullyGenerative.model import FGENN
from Ensembles.FullyGenerative.RG_model import GenerativeResnet
from utils.common import post_process_output
from utils.dataset_processing import evaluation
import matplotlib.pyplot as plt
# add this part for hyperparameter tunning ... 
import ray
from ray import tune, air
from ray.tune.search.optuna import OptunaSearch
from ray.air import Checkpoint, session
from ray.tune.schedulers import ASHAScheduler

# add path for libs
sys.path.append('/home/vinayak/ensemble_learning') # added for utils

# Initialize the logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description='Ensemble network')
    
    # Network
    parser.add_argument('--network', type=str, default='FGENN', 
                        help='Model to use, one of [FGENN, FGWENN, EXPFGWENN]')
    parser.add_argument('--input-size', type=int, default=300,
                        help='Input image size for the network')
    parser.add_argument('--use-dropout', type=int, default=1,
                        help='Use dropout for training (1/0)')
    parser.add_argument('--dropout-prob', type=float, default=0.1,
                        help='Dropout prob for training (0-1)')
    # parser.add_argument('--channel-size', type=int, default=128,
    #                     help='Internal channel size for the network')
    parser.add_argument('--iou-threshold', type=float, default=0.25,
                        help='Threshold for IOU matching')

    # Datasets
    parser.add_argument('--out-dir', type=str, required=True,
                         help='Output directory of trained models')
    parser.add_argument('--dataset-path', type=str, 
                        help='Path to dataset', required=True)
    parser.add_argument('--expert_names', 
                        help='Comma-separated list of expert names to begin the run', type=str)
    parser.add_argument('--split', type=float, default=0.8,
                        help='Fraction of data for training (remainder is validation)')
    parser.add_argument('--ds-shuffle', action='store_true', default=True,
                        help='Shuffle the dataset')
    parser.add_argument('--ds-rotate', type=float, default=0.0,
                        help='Shift the start point of the dataset to use a different test/train split')
    parser.add_argument('--num-workers', type=int, default=6,
                        help='Dataset workers')

    # Training
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Training epochs')
    parser.add_argument('--batches-per-epoch', type=int, default=1000,
                        help='Batches per Epoch')
    parser.add_argument('--optim', type=str, default='adam',
                        help='Optmizer for the training. (adam or SGD)')

    # Validating
    parser.add_argument('--val-batches', type=int, default=250, 
                        help='Number of batches to be used for validation')
    parser.add_argument('--num-grasps', type=int, default=2, 
                        help='Number Grasp to be detected')
    # Hyper tuning
    parser.add_argument('--num-samples', type=int, default=30, 
                        help='Number of hyperparameter combinations to try')
    
    # Logging etc
    parser.add_argument('--description', type=str, default='',
                        help='Training description')
    parser.add_argument('--logdir', type=str, default='logs/',
                        help='Log directory')
    parser.add_argument('--vis', action='store_true',
                        help='Visualise the training process')
    parser.add_argument('--cpu', dest='force_cpu', action='store_true', default=False,
                        help='Force code to run in CPU mode')
    parser.add_argument('--random-seed', type=int, default=123,
                        help='Random seed for numpy')

    args = parser.parse_args()
    return args


def objective(config,data):
    # Define the hyperparameters to be tuned
    learning_rate = config["learning_rate"]
    batch_size = config["batch_size"]
    num_epochs = config["num_epochs"]
    
    dataset_total = data[0]
    hyp_train_indices = data[1]
    hyp_val_indices =data[2]

    val_train_data = DataLoader(
        dataset_total, 
        batch_size=batch_size,
        sampler=hyp_train_indices,
        num_workers=args.num_workers
        )
    
    val_test_data = DataLoader(
        dataset_total, 
        batch_size=1,
        sampler=hyp_val_indices,
        num_workers=args.num_workers
        )

    # Initialize network
    if args.network == 'FGENN':
        network = FGENN(input_channels = input_channels)
    elif args.network == 'GRCNN':
        channel_size = config["channel_size"]
        network = GenerativeResnet(
            input_channels=input_channels,
            dropout=args.use_dropout,
            prob=args.dropout_prob,
            channel_size=channel_size
        )
    else:
        logger.error(f'Unrecognized network {args.network}')
        NotImplementedError()
    
    
    # define the Network
    device_obj = "cpu"
    if torch.cuda.is_available():
        device_obj = "cuda:0"
        if torch.cuda.device_count() > 1:
            network = nn.DataParallel(network)
    network.to(device_obj)

    checkpoint = session.get_checkpoint()
    if checkpoint:
        checkpoint_state = checkpoint.to_dict()
        start_epoch = checkpoint_state["epoch"]
        network.load_state_dict(checkpoint_state["net_state_dict"])
        optimizer.load_state_dict(checkpoint_state["optimizer_state_dict"])
    
    optimizer = optim.Adam(network.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        logger.info(f'Beginning Epoch {epoch + 1}/{num_epochs}')
        train_results = train(epoch, network, device_obj,val_train_data, optimizer, int(len(val_train_data)/batch_size),lim = False)
        logger.info('Train loss = %f' % (train_results['loss']))

        # Run Validation
        test_results = validate(network, device_obj,val_test_data, 1,iou_threshold=args.iou_threshold,lim = False)
        iou = test_results['correct'] / (test_results['correct'] + test_results['failed'])
        logger.info('Val loss = %f' % (train_results['loss']))
        
        checkpoint_data = {
            "epoch": epoch,
            "net_state_dict": network.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            
        }

        checkpoint = Checkpoint.from_dict(checkpoint_data)

        session.report(
            {"loss_val": test_results['loss'],
             "loss_train": train_results['loss'],
             "accuracy": iou},
            checkpoint=checkpoint,
        )
    print("Finished Training")

def validate(net, device, val_data, batches_per_epoch,iou_threshold=0.25,lim=True,parallel=False):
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
                if lim and batch_idx >= batches_per_epoch:
                    break

                xc = x.to(device)
                yc = [yy.to(device) for yy in y]
                if parallel:
                    lossd = net.module.compute_loss(xc, yc)
                else:
                    lossd = net.compute_loss(xc, yc)
                # lossd = net.compute_loss(xc, yc)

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
                                                   no_grasps=args.num_grasps,
                                                   grasp_width=w_out,
                                                   iou=iou_threshold
                                                   )

                if s:
                    results['correct'] += 1
                else:
                    results['failed'] += 1

    return results



def train(epoch, net, device,train_data, optimizer, batches_per_epoch,parallel=False,lim=True):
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
    # Use batches per epoch to make training on different sized datasets (cornell/jacquard) more equivalent.
    batch_idx = 0
    while batch_idx < batches_per_epoch:
        for x, y, didx in train_data:
            batch_idx += 1
            if (batch_idx >= batches_per_epoch) and lim :
                break

            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            if parallel:
                lossd = net.module.compute_loss(xc, yc)
            else:
                lossd = net.compute_loss(xc, yc)

            loss = lossd['loss']

            if batch_idx % 100 == 0:
                print('Epoch: {}, Batch: {}, Loss: {:0.4f}'.format(epoch, batch_idx, loss.item()))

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

def exp_validate(val_data, iou_threshold=0.25):
    """
    Run validation.
    :param net: Network
    :param val_data: Validation Dataset
    :param batches_per_epoch: Number of batches to run
    :return: Successes, Failures and Losses
    """
    n_ex = len(val_data.dataset.get_expert_names())
    
    results = {
        'correct': [0 for i in range(n_ex)],
        'failed': [0 for i in range(n_ex)],
    }

    with torch.no_grad():
        for x, y, idx in val_data:    
            for expert_idx in range(n_ex):
                exp_ar_q = x[0,expert_idx * 3 + 0,:].numpy()
                exp_ar_a = x[0,expert_idx * 3 + 1,:].numpy()
                exp_ar_w = x[0,expert_idx * 3 + 2,:].numpy()
                s = evaluation.calculate_iou_match(exp_ar_q, exp_ar_a,
                                        val_data.dataset.get_grasps(idx),
                                            no_grasps=args.num_grasps,
                                            grasp_width=exp_ar_w,
                                            iou=iou_threshold)
                if s:
                    results['correct'][expert_idx] += 1
                else:
                    results['failed'][expert_idx] += 1
            
    for i in range(n_ex):
        print(f'Expert {i} Results: {results["correct"][i]}/{results["correct"][i] + results["failed"][i]} = {results["correct"][i] / (results["correct"][i] + results["failed"][i])}')
        print('IOU Results: %d/%d = %f' % (results['correct'][i],
                                        results['correct'][i] + results['failed'][i],
                                        results['correct'][i] / (results['correct'][i] + results['failed'][i])))


if __name__ == '__main__':
    args = parse_args()
    # config = yaml.safe_load(open('./enlearning/config_alt.yaml', 'r'))
    # Set-up output directories
    dt = datetime.datetime.now().strftime('%y%m%d_%H%M')
    net_desc = '{}_{}'.format(dt, '_'.join(args.description.split()))

    save_folder = os.path.join(args.logdir, net_desc)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    tb = tensorboardX.SummaryWriter(save_folder)

    # Save commandline args
    if args is not None:
        params_path = os.path.join(save_folder, 'commandline_args.json')
        with open(params_path, 'w') as f:
            json.dump(vars(args), f)

    # Initialize logging
    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        filename="{0}/{1}.log".format(save_folder, 'log'),
        format='[%(asctime)s] {%(pathname)s:%(lineno)d} %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )

    # set up logging to console
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG)
    # set a format which is simpler for console use
    formatter = logging.Formatter('%(name)-12s: %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    # add the handler to the root logger
    logging.getLogger('').addHandler(console)

    if torch.cuda.is_available():
        device_main = torch.device('cuda')
        logging.info('Running on CUDA')
    else:
        device_main = torch.device('cpu')
        logging.info('Running on CPU')

    # Initialize datasets
    logging.info('Loading {} dataset...'.format(args.dataset_path))
    logging.info('Train Set {}% ...'.format(args.split*100))
    logging.info('Test Set {}% ...'.format(round((1 - args.split)/2, 2)*100))
    logging.info('Validation Set {}% ...'.format(round((1 - args.split)/2, 2)*100))
    
    # Split the dataset into train, test, and validation sets
    
    dataset = ExpertOutDataset(args.dataset_path,experts=args.expert_names,start=0.0, end=1)
    input_channels = dataset[0][0].shape[0]

    # Creating data indices for training and validation splits
    indices = list(range(len(dataset)))
    split_0 = int(np.floor(args.split * len(dataset)))
    if args.ds_shuffle:
        np.random.seed(args.random_seed)
        np.random.shuffle(indices)
    train_indices, val_test_indices = indices[:split_0], indices[split_0:]
    split_1 = int(np.floor(len(val_test_indices)/2))
    test_indices , val_indices = val_test_indices[:split_1], val_test_indices[split_1:]

    # Creating data samplers and loaders
    train_sampler = torch.utils.data.sampler.SubsetRandomSampler(train_indices)
    test_sampler = torch.utils.data.sampler.SubsetRandomSampler(test_indices)
    val_sampler = torch.utils.data.sampler.SubsetRandomSampler(val_indices)

    # Optuna hyperparameter tuning using Ray Tune
    ray.init()
    num_cpus = ray.cluster_resources().get("CPU")
    config = {
        "learning_rate": tune.loguniform(1e-5, 1e-3),
        "batch_size": tune.choice([4, 8, 16]), 
        "num_epochs": tune.choice([50, 100])
    }
    if args.network == 'GRCNN':
        config["channel_size"] = tune.choice([32, 64])

    scheduler = ASHAScheduler(
        metric="loss_val",
        mode="min",
        max_t=100,
        grace_period=1,
        reduction_factor=2,
    )
    result = tune.run(
        tune.with_parameters(objective, data=(dataset,train_sampler,val_sampler)),
        resources_per_trial={"cpu": int(num_cpus/2), "gpu": 1},
        config=config,
        log_to_file = True,
        search_alg=OptunaSearch(metric="loss_val", mode="min"),
        storage_path=args.out_dir,
        num_samples=args.num_samples,
        scheduler=scheduler,
    )
    
    best_config = result.get_best_trial(metric="loss_val", mode="min")
    print(f"Best trial config: {best_config.config}")
    print(f"Best trial final validation loss: {best_config.last_result['loss_val']}")
    print(f"Best trial final validation accuracy: {best_config.last_result['accuracy']}")

    # best_config = analysis.get_best_config(metric="mean_ioU", mode="max")
    logger.info(f"Best hyperparameters: {best_config}")

    train_data = DataLoader(
        dataset, 
        batch_size=best_config.config["batch_size"],
        sampler=train_sampler,
        num_workers=args.num_workers)
    
    test_data = DataLoader(
        dataset, 
        batch_size=1,
        sampler=test_sampler,
        num_workers=args.num_workers)
    
    val_data = DataLoader(
        dataset, 
        batch_size=1,
        sampler=val_sampler,
        num_workers=args.num_workers)

    ## ----------- Evaluation of the experts on the test set of training 
    logger.info("Evaluation of the experts on test set ...")
    exp_validate(test_data) # correct the number of experts
    logger.info("Done.")
    ## ----------- 

    # Initialize network
    if args.network == 'FGENN':
        network = FGENN(input_channels = input_channels)
    elif args.network == 'GRCNN':
        network = GenerativeResnet(
            input_channels=input_channels,
            dropout=args.use_dropout,
            prob=args.dropout_prob,
            channel_size=best_config.config["channel_size"]
        )
        # network = GenerativeResnet(input_channels = input_channels)
    else:
        logger.error(f'Unrecognized network {args.network}')
        NotImplementedError()
    

    # define the number of the GPUs
    if torch.cuda.device_count() > 1:
        network = nn.DataParallel(network)
        Parallel = True
    logger.info("Using {} GPUs".format(torch.cuda.device_count()))

    # define the Network
    network = network.to(device_main)
    logging.info('Done')
    optimizer = optim.Adam(network.parameters(), lr=best_config.config["learning_rate"])

    # Print network architecture.
    summary(network, (input_channels, args.input_size, args.input_size), device=device_main.type)
    f = open(os.path.join(save_folder, 'arch.txt'), 'w')
    sys.stdout = f
    summary(network, (input_channels, args.input_size, args.input_size), device=device_main.type)
    sys.stdout = sys.__stdout__
    f.close()

    logger.info('Created and set up all datasets, beginning training')
    best_iou = 0.0
    for epoch in range(best_config.config["num_epochs"]):
        logger.info('Beginning Epoch {:02d}'.format(epoch))

        # run training
        logger.info('Training results ...')
        train_results = train(epoch, network, device_main,train_data, optimizer, args.batches_per_epoch,parallel=Parallel)
        logger.info('loss = %f' % (train_results['loss']))
        # Log training losses to tensorboard
        tb.add_scalar('loss/train_loss', train_results['loss'], epoch)
        for n, l in train_results['losses'].items():
            tb.add_scalar('train_loss/' + n, l, epoch)
        

        # Run Test set evaluation
        logger.info('Test results ...')
        test_results = validate(network, device_main,test_data, args.val_batches ,args.iou_threshold,parallel=Parallel)
        iou_test = test_results['correct'] / (test_results['correct'] + test_results['failed'])
        logger.info('%d/%d = %f' % (test_results['correct'], test_results['correct'] + test_results['failed'], iou_test))
        
        # Log validation results to tensorbaord
        tb.add_scalar('IOU/test_IOU', test_results['correct'] / (test_results['correct'] + test_results['failed']), epoch)
        tb.add_scalar('loss/test_loss', test_results['loss'], epoch)
        for n, l in test_results['losses'].items():
            tb.add_scalar('test_losses/' + n, l, epoch)
        
        # Run Validation set evaluation
        logger.info('Validation results ...')
        val_results = validate(network, device_main,val_data, args.val_batches, args.iou_threshold,parallel=Parallel)
        iou_val = val_results['correct'] / (val_results['correct'] + val_results['failed'])
        logger.info('%d/%d = %f' % (val_results['correct'], val_results['correct'] + val_results['failed'], iou_val))
       
        # Log validation results to tensorbaord
        tb.add_scalar('IOU/val_IOU', val_results['correct'] / (val_results['correct'] + val_results['failed']), epoch)
        tb.add_scalar('loss/val_loss', val_results['loss'], epoch)
        for n, l in val_results['losses'].items():
            tb.add_scalar('val_losses/' + n, l, epoch)

        # Save models
        if iou_test > best_iou or epoch == 0 or (epoch % 10) == 0:
            if not os.path.exists(args.out_dir):
                # If the directory doesn't exist, create it
                os.makedirs(args.out_dir)
            logger.info('Saving epoch_%02d_iou_%0.2f model' % (epoch, iou_test))
            torch.save(network, os.path.join(args.out_dir, 'epoch_%02d_iou_%0.2f' % (epoch, iou_test)))
            if Parallel:
                torch.save(network.module.state_dict(), os.path.join(args.out_dir, 'epoch_%02d_iou_%0.2f_statedict.pt' % (epoch, iou_test)))
            else:
                torch.save(network.state_dict(), os.path.join(args.out_dir, 'epoch_%02d_iou_%0.2f_statedict.pt' % (epoch, iou_test)))
            best_iou = iou_test

    