import argparse
import glob
import os
import pathlib
import sys
import importlib

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(os.path.join(pathlib.Path().resolve()))
import utils.dataset_processing.evaluation as evaluation
from Datasets.expert_out import ExpertOutDataset

parser = argparse.ArgumentParser()
parser.add_argument('--dataset-path', type=str, help='Path to dataset', required=True)
parser.add_argument('--start', type=float, default=0.0, help='Start of the dataset split')
parser.add_argument('--end', type=float, default=1.0, help='End of the dataset split')

args = parser.parse_args()


def main():
    # Create the dataset
    test_dataset = ExpertOutDataset(args.dataset_path, args.start, args.end)

    results = {
        'correct': 0,
        'failed': 0
    }

    for out_idx, (expert_tensor, _, idx) in enumerate(test_dataset):
        expert_count = int((expert_tensor.shape[0] - 4) // 3)
        quals = np.zeros((expert_count, expert_tensor.shape[1], expert_tensor.shape[2]))
        angs = np.zeros((expert_count, expert_tensor.shape[1], expert_tensor.shape[2]))
        widths = np.zeros((expert_count, expert_tensor.shape[1], expert_tensor.shape[2]))
        for expert_idx in range(expert_count):
            quals[expert_idx] = expert_tensor[expert_idx * 3 + 0].cpu().detach().numpy()
            angs[expert_idx] = expert_tensor[expert_idx * 3 + 1].cpu().detach().numpy()
            widths[expert_idx] = expert_tensor[expert_idx * 3 + 2].cpu().detach().numpy()

        # Average them out
        avg_qual = np.average(quals, axis=0)
        avg_ang = np.average(angs, axis=0)
        avg_width = np.average(widths, axis=0)

        s = evaluation.calculate_iou_match(avg_qual, avg_ang, test_dataset.get_grasps(idx),
                                           no_grasps=1,
                                           grasp_width=avg_width)
        if s:
            results['correct'] += 1
        else:
            results['failed'] += 1

    print('Success: {}/{} -> {}'.format(results['correct'], results['failed'],
                                        results['correct'] / (results['correct'] + results['failed'])))

    data = {'Correct': results['correct'], 'Failed': results['failed']}
    names = list(data.keys())
    values = list(data.values())

    plt.figure(figsize = (10, 5))

    plt.bar(names, values, color='blue', width=0.4)
    plt.xlabel('Results')
    plt.ylabel('Values')
    plt.show()


if __name__ == '__main__':
    main()
