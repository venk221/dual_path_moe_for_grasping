import argparse
import logging
import time

import torch
from torch.utils.data import DataLoader

# from Datasets.expert_out import ExpertOutDataset
from Datasets.expert_out_alt_2 import ExpertOutDataset

from utils.common import post_process_output
from utils.dataset_processing import evaluation

logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler(f"./logs/test_combined_full_{time.time()}.log", mode='w')
                        # logging.StreamHandler()
                    ],
                    force=True)

# Ensure each log is instantly flushed
for handler in logging.getLogger().handlers:
    handler.flush()

parser = argparse.ArgumentParser(description='Evaluate an expert/ensemble across the entire combined dataset')
parser.add_argument('dir',
                    type=str,
                    help='The location of the dataset for evaluating')
parser.add_argument('net',
                    type=str,
                    help='The location of the network to be evaluated')
parser.add_argument('--start',
                    type=float,
                    default=0.0,
                    help='The start of the dataset when used to evaluate the experts/ensemble')
parser.add_argument('--end',
                    type=float,
                    default=1.0,
                    help='The end of the dataset when used to evaluate the experts/ensemble')
parser.add_argument('--iou',
                    type=float,
                    default=0.25,
                    help='The IoU threshold used to determine a successful grasp')
parser.add_argument('--net-type',
                    type=str,
                    default='ensemble',
                    help='Type of network to be evaluated: ensemble/expert')

args = parser.parse_args()

if torch.cuda.is_available():
    print('Running on GPU')
    logging.info('Running on GPU')
    device = torch.device('cuda:0')
else:
    print('Running on CPU')
    logging.info('Running on CPU')
    device = torch.device('cpu')


def main():
    if args.net_type == 'ensemble':
        dataset = ExpertOutDataset(args.dir)
    elif args.net_type == 'expert':
        dataset = ExpertOutDataset(args.dir, experts=[])
    else:
        print("Invalid network type, assuming ensemble")
        dataset = ExpertOutDataset(args.dir, args.start, args.end)
    dataset_loader = DataLoader(dataset, shuffle=False, num_workers=1, batch_size=1)

    net = torch.load(args.net)

    net.eval()

    results = {
        'correct': 0,
        'failed': 0,
        'loss': 0,
        'losses': {

        }
    }

    ld = len(dataset)

    with torch.no_grad():
        for x, y, didx in dataset_loader:
            print(f'Processing {didx} / {len(dataset)}')
            logging.info(f'Processing {didx} / {len(dataset)}')
            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)

            loss = lossd['loss']

            results['loss'] += loss.item() / ld
            for ln, l in lossd['losses'].items():
                if ln not in results['losses']:
                    results['losses'][ln] = 0
                results['losses'][ln] += l.item() / ld

            q_out, ang_out, w_out = post_process_output(lossd['pred']['pos'], lossd['pred']['cos'],
                                                        lossd['pred']['sin'], lossd['pred']['width'])

            s = evaluation.calculate_iou_match(q_out, ang_out,
                                               dataset_loader.dataset.get_grasps(didx),
                                               no_grasps=3,
                                               iou=args.iou)

            if s:
                results['correct'] += 1
            else:
                results['failed'] += 1

    
    print('IOU Results: %d/%d = %f' % (results['correct'],
                                       results['correct'] + results['failed'],
                                       results['correct'] / (results['correct'] + results['failed'])))
    
    logging.info('IOU Results: %d/%d = %f' % (results['correct'],
                                       results['correct'] + results['failed'],
                                       results['correct'] / (results['correct'] + results['failed'])))
    


if __name__ == '__main__':
    main()
