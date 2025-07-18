import argparse
import yaml
import importlib
import sys
import os
import logging

import torch
from torch.utils.data import DataLoader

import numpy as np

from utils.common import post_process_output
from utils.common import safe_create_dir
from utils.common import dump_dataset_contents
from utils.common import load_dataset_config
from utils.common import load_expert_config

from utils.dataset_processing import evaluation

import time

from multiprocessing import Process
from threading import Thread

logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler(f"./logs/eval_expert_{time.time()}.log", mode='w')
                        # logging.StreamHandler()
                    ])

# Ensure each log is instantly flushed
for handler in logging.getLogger().handlers:
    handler.flush()

# Model paths, needed when loading experts
sys.path.append('Experts/Generative')
sys.path.append('Experts/Residual')

parser = argparse.ArgumentParser(description='Evaluate a single expert again a given dataset')
parser.add_argument('experts',
                    help='The list of comma-separated experts to be evaluated, should be in the config.yaml file')
parser.add_argument('dataset',
                    help='The dataset to evaluate the expert on, should be in the config.yaml file')
parser.add_argument('out_dir',
                    help='Output of evaluated experts and rgb/dep images used')
parser.add_argument('--start',
                    type=float,
                    default=0.0,
                    help='The start of the dataset split')
parser.add_argument('--end',
                    type=float,
                    default=1.0,
                    help='The end of the dataset split')

args = parser.parse_args()

# Location where we store and run the networks
if torch.cuda.is_available():
    print('Running on GPU')
    logging.info('Running on GPU')
    device = torch.device('cuda:0')
else:
    print('Running on CPU')
    logging.info('Running on CPU')
    device = torch.device('cpu')


def eval_expert(expert_net, dataloader, out_dir, prefix, expert_name):
    cur_item = 0
    expert_net.eval()
    correct = 0
    wrong = 0
    with torch.no_grad():
        for batch_idx, (x, y, idx, _, _) in enumerate(dataloader):
            if batch_idx%100 == 0:
                print(f'{expert_name}_Processing batch {batch_idx} / {len(dataloader)}')
                logging.info(f'{expert_name}_Processing batch {batch_idx} / {len(dataloader)}')

            xc = x.to(device)
            yc = [yi.to(device) for yi in y]
            lossd = expert_net.compute_loss(xc, yc)

            q_img, ang_img, width_img = post_process_output(lossd['pred']['pos'], lossd['pred']['cos'],
                                                            lossd['pred']['sin'], lossd['pred']['width'])

            # Store outputs
            for i in range(len(x)):
                # Create the directory
                target_dir = os.path.join(out_dir, str(cur_item))

                # Save all the files
                np.save(os.path.join(target_dir, f'{prefix}q.npy'), q_img)
                np.save(os.path.join(target_dir, f'{prefix}a.npy'), ang_img)
                np.save(os.path.join(target_dir, f'{prefix}w.npy'), width_img)

                s = evaluation.calculate_iou_match(q_img, ang_img, dataloader.dataset.get_grasps(idx),
                                                   no_grasps=2, iou=0.25)

                cur_item += 1

                if s:
                    correct += 1
                else:
                    wrong += 1

    print(expert_name, correct / (correct + wrong))
    logging.info(f'{expert_name} - {correct / (correct + wrong)}')


def main():
    # Load config file
    config = yaml.load(open('config.yaml', 'r'))

    # Setup output directory, deleting existing one if necessary
    safe_create_dir(args.out_dir, True)

    # Load the dataset
    dataset_config = load_dataset_config(args.dataset, config)
    if dataset_config is None:
        raise ValueError(f'Could not find dataset {args.dataset} in config')
    dataset = getattr(importlib.import_module(dataset_config['py']), 'Dataset')

    # Dump dataset contents to disk
    print('Dumping dataset to disk')
    logging.info('Dumping dataset to disk')
    print(dataset_config['dir'])
    d = dataset(dataset_config['dir'], dep=True, rgb=True, start=args.start, end=args.end)
    dump_dataset_contents(d,
                          args.out_dir)

    # Write to the disk the list of experts we ran
    name_file = open(os.path.join(args.out_dir, 'experts.txt'), 'w')

    threads = []
    # Load the experts we want to run
    for expert_idx, expert in enumerate(args.experts.split(',')):
        print(f'Loading expert {expert}')
        logging.info(f'Loading expert {expert}')
        # Load the expert configuration        
        expert_config = load_expert_config(expert, config)
        if expert_config is None:
            raise ValueError(f'Could not find expert {expert} in config')

        # Try to load the network and run inference

        expert_net = torch.load(expert_config['dir'], map_location=device)
        expert_dataset = dataset(dataset_config['dir'],
                                 dep=expert_config['dep'],
                                 rgb=expert_config['rgb'],
                                 start=args.start,
                                 end=args.end)
        expert_dataloader = DataLoader(expert_dataset, 1, shuffle=False, num_workers=1)

        # Start running inference
        # t1 = time.time()
        t = Thread(target=eval_expert, args=(expert_net, expert_dataloader, args.out_dir, str(expert_idx), expert))
        threads.append(t)
        # eval_expert(expert_net, expert_dataloader, args.out_dir, prefix=str(expert_idx))
        # print("Evaluation took: (ms)", (time.time()-t1)*1000)

    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Write expert names to file
    name_file.write(args.experts)


if __name__ == '__main__':
    main()
