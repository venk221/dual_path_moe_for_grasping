import argparse
import logging
import time
import sys
import yaml
import os
import numpy as np
import pickle
from threading import Thread
from multiprocessing import Process, Array

import torch
from torch.utils.data import DataLoader

from Datasets.expert_out import ExpertOutDataset

from utils.dataset_processing import evaluation
from utils.common import post_process_output

log_filename = f"./logs/analysing_{int(time.time())}.log"
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler(log_filename, mode='w'),
                        logging.StreamHandler(sys.stdout)
                    ])

logger = logging.getLogger(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f'Running on {device}')

def eval_expert(out_dir, prefix, iou, result_array, expert_name):
    for i in range(0, len(result_array)):
        target_dir = os.path.join(out_dir, str(i))
        q_img = np.load(os.path.join(target_dir, f'{prefix}q.npy'))
        a_img = np.load(os.path.join(target_dir, f'{prefix}a.npy'))
        with open(os.path.join(target_dir, 'gt_gsp.pickle'), 'rb') as f:
            grasp = pickle.load(f)
        
        result = evaluation.calculate_iou_match(q_img, a_img, grasp, no_grasps=1, iou=iou)
        result_array[i] = 1 if result == True else 0

        if (i+1)%100 == 0:
            logger.info(f"{expert_name}: Processed {i+1} / {len(result_array)}") 

def eval_ensemble(net, dataset_loader, iou, result_array):
    assert(len(dataset_loader.dataset) == len(result_array))
    with torch.no_grad():
        for i, (x, y, didx) in enumerate(dataset_loader):            
            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)
            q_out, ang_out, w_out = post_process_output(lossd['pred']['pos'], lossd['pred']['cos'],
                                                        lossd['pred']['sin'], lossd['pred']['width'])
            
            result = evaluation.calculate_iou_match(q_out, ang_out,
                                               dataset_loader.dataset.get_grasps(didx),
                                               no_grasps=1,
                                               iou=iou)
            result_array[i] = 1 if result == True else 0

            if (i+1)%100 == 0:
                logger.info(f'Processing {didx} / {len(dataset_loader)}')



def main():
    parser = argparse.ArgumentParser(description='Analyse experts and ensembles on a dataset')
    parser.add_argument('dir',
                        help='Output of evaluated experts and rgb/dep images used')
    parser.add_argument('--start',
                        type=float,
                        default=0.0,
                        help='The start of the dataset split')
    parser.add_argument('--end',
                        type=float,
                        default=1.0,
                        help='The end of the dataset split')
    parser.add_argument('--iou', 
                        type=float,
                        default=0.25,
                        help='IOU to be tested on')
    parser.add_argument('net',
                        help='Ensemble network to be analysed')
    args = parser.parse_args()

    dataset = ExpertOutDataset(args.dir, args.start, args.end)
    dataset_loader = DataLoader(dataset, shuffle=False, num_workers=1, batch_size=1)
    
    threads = []
    name_file = open(os.path.join(args.dir, 'experts.txt'), 'r')
    experts = name_file.readline().split(',')
    result_array_all = np.zeros((len(experts)+1, len(dataset)), dtype=int)

    eval_results = {}

    for expert_idx, expert in enumerate(experts):
        eval_expert(args.dir, expert_idx, args.iou, result_array_all[expert_idx], expert)
        eval_results[expert] = result_array_all[expert_idx].tolist()
        # t = Thread(target=analyse_expert, args=(args.dir, expert_idx, args.iou, result_array, expert))
        # threads.append(t)

    # for t in threads:
    #     t.start()
    # for t in threads:
    #     t.join()
    net = torch.load(args.net).to(device)
    eval_ensemble(net, dataset_loader, args.iou, result_array_all[-1])
    eval_results['Ensemble'] = result_array_all[-1].tolist()

    logger.info(eval_results)
    with open(f"data/analyse/analyse_results_{args.iou}_{int(time.time())}.pkl", 'wb') as f:
        pickle.dump(eval_expert, f)


if __name__ == '__main__':
    main()