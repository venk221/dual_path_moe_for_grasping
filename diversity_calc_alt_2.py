import argparse
import os
import time
import logging
import sys

import numpy as np

from Datasets.expert_out_alt_2 import ExpertOutDataset

from utils.dataset_processing import evaluation

log_filename = f"/home/vkapoor/workspace/Ensemble_Learning/logs/diversity_calc_{int(time.time())}.log"
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler(log_filename, mode='w'),
                        logging.StreamHandler(sys.stdout)
                    ])

logger = logging.getLogger(__name__)

def build_div_mat(expert_names, diversities):
    # These are the keys we should have in the diversities dict
    div_keys = ['a', 'b', 'c', 'd', 'Q', 'Corr', 'D', 'DF']
    # The size of the matrix is the number of experts
    mat_width = len(expert_names)
    mat = {}
    for key in div_keys:
        mat[key] = np.zeros((mat_width, mat_width), dtype=float)
        for i in range(mat_width):
            for j in range(mat_width):
                if i != j:
                    mat[key][i, j] = diversities[i, j][key]

    return mat


def print_div_mat(expert_names, div_mat, div_key, open_file):
    open_file.write(f'{div_key},')
    open_file.write(','.join(expert_names))
    open_file.write('\n')

    for i in range(len(div_mat)):
        open_file.write(f'{expert_names[i]},')
        open_file.write(','.join([str(div_val) for div_val in div_mat[i, :]]))
        open_file.write('\n')

        logger.info(f'{expert_names[i]},')
        logger.info(','.join([str(div_val) for div_val in div_mat[i, :]]))
        logger.info('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str, help='Location of expert outputs')
    parser.add_argument('--iou', type=float, default=0.25, help='Minimum IoU to consider a grasp a success')
    parser.add_argument('--expert_names', help='Comma-separated list of expert names to begin the run', type=str)
    parser.add_argument('--output_dir', type=str, default='', help='Output directory to save a csv file with results')
    parser.add_argument('--num-grasps', type=int, default=2, help='Number Grasp to be detected')
    args = parser.parse_args()

    logger.info('Creating dataset')
    output_dataset = ExpertOutDataset(args.out_dir,experts=args.expert_names)
    logger.info('Created')

    # Read the text file that tells us what experts were run to translate from numbers to expert names
    expert_names = args.expert_names.split(',')

    logger.info(f'Evaluating accuracy and diversity of the following experts: {expert_names}')

    # Go through every expert output, and check the accuracy, building a large list of results
    expert_results = np.zeros((len(output_dataset), len(expert_names)), dtype=int)
    for out_idx, (expert_tensor, _, idx) in enumerate(output_dataset):
        logger.info(f'Iteration {out_idx}')
        for expert_idx in range(len(expert_names)):
            q_out = expert_tensor[expert_idx * 3 + 0].cpu().detach().numpy()
            ang_out = expert_tensor[expert_idx * 3 + 1].cpu().detach().numpy()
            w_out = expert_tensor[expert_idx * 3 + 2].cpu().detach().numpy()

            s = evaluation.calculate_iou_match(q_out, ang_out,
                                               output_dataset.get_grasps(idx),
                                               no_grasps=args.num_grasps,
                                               iou=args.iou)
            if s:
                expert_results[out_idx, expert_idx] = 1
            else:
                expert_results[out_idx, expert_idx] = 0

    # Compute accuracy
    for expert_idx, expert_name in enumerate(expert_names):
        logger.info(f'{expert_name} accuracy at {args.iou} IoU: {np.sum(expert_results[:, expert_idx]) / len(output_dataset)}')

    # Compute diversity
    # Now that the results have been collected and verified, we can calculate the diversity metrics
    pairDivMetrics = np.full((len(expert_names), len(expert_names)), {})
    for i in range(len(expert_names)):
        for j in range(i + 1, len(expert_names)):
            logger.info('Calculating pairwise diversity metrics for experts {} and {}'.format(expert_names[i],
                                                                                        expert_names[j]))
            count = len(output_dataset)
            a = sum((expert_results[:, i] > 0.5) & (expert_results[:, j] >= 0.5)) / count
            b = sum((expert_results[:, i] < 0.5) & (expert_results[:, j] >= 0.5)) / count
            c = sum((expert_results[:, i] > 0.5) & (expert_results[:, j] <= 0.5)) / count
            d = sum((expert_results[:, i] < 0.5) & (expert_results[:, j] <= 0.5)) / count
            pairDivMetrics[i, j] = {
                'a': a,
                'b': b,
                'c': c,
                'd': d,
                'Q': (a*d - b*c) / (a*d + b*c),
                'Corr': (a*d - b*c) / (np.sqrt((a+b)*(c+d)*(a+c)*(b+d))),
                'D': b + c,
                'DF': d
            }
            # Make it symmetric
            pairDivMetrics[j, i] = pairDivMetrics[i, j]

            # Print
            logger.info('Diversity among {} and {}:'.format(expert_names[i], expert_names[j]))
            logger.info(pairDivMetrics[i, j])

    # Compute non-pairwise diversity metrics
    entropy = 0.0
    l = len(expert_names)
    for i in range(len(output_dataset)):
        expSum = 0
        for expert_idx in range(len(expert_names)):
            expSum += int(expert_results[i, expert_idx])
        entropy = entropy + (1 / (l + l // 2 - 1)) * np.min((expSum, l - expSum))
    entropy = entropy / len(output_dataset)
    logger.info(f'Entropy: {entropy}')

    # Difficulty
    x = np.zeros((len(expert_names) + 1))
    for i in range(len(output_dataset)):
        correctCnt = 0
        for expert_idx in range(len(expert_names)):
            correctCnt += int(expert_results[i, expert_idx])
        x[correctCnt] += 1
    diff = np.var(x)
    logger.info(f'Classifier proportions: {x}')
    logger.info(f'Difficulty: {diff}')

    if len(args.output_dir) > 0:
        with open(args.output_dir, 'w') as output_file:
            div_mats = build_div_mat(expert_names, pairDivMetrics)
            for key in div_mats.keys():
                print_div_mat(expert_names, div_mats[key], key, output_file)
                output_file.write('\n')


if __name__ == '__main__':
    main()
