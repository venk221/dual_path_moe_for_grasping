import os
import sys
import argparse

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import numpy as np

from Datasets.expert_out import ExpertOutDataset

from utils.common import post_process_output
from utils.dataset_processing import evaluation

parser = argparse.ArgumentParser(description='Evaluate an ensemble across several experts')
parser.add_argument('dir',
                    type=str,
                    help='The location of the dataset for evaluating')
parser.add_argument('net',
                    type=str,
                    help='The location of the network to be evaluated')
parser.add_argument('index',
                    type=int,
                    help='Which index to visualize')

args = parser.parse_args()

if torch.cuda.is_available():
    device = torch.device('cuda:0')
else:
    device = torch.device('cpu')


def main():
    dataset = ExpertOutDataset(args.dir, 0.0, 1.0)
    dataset_loader = DataLoader(dataset, shuffle=False, num_workers=1, batch_size=1)

    net = torch.load(args.net)

    net.eval()

    with torch.no_grad():
        for x, y, didx in dataset_loader:
            if didx != args.index:
                continue
            xc = x.to(device)
            # xc = torch.from_numpy(np.array([x])).to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)

            q_out, ang_out, w_out = post_process_output(lossd['pred']['pos'], lossd['pred']['cos'],
                                                        lossd['pred']['sin'], lossd['pred']['width'])

            expert_output_images = np.zeros((3, 300, 300))
            expert_output_images[0, :, :] = q_out
            expert_output_images[1, :, :] = ang_out
            expert_output_images[2, :, :] = w_out

            # matplotlib will normalize all the input images, so no need to rescale
            for channel in range(expert_output_images.shape[0]):
                fig, ax = plt.subplots(1, 1)

                normalizer = colors.Normalize()
                # colorizer = colors.Colormap('jet')

                # ax.imshow(expert_output_images[channel, :, :], norm=normalizer, cmap=colorizer)
                ax.imshow(expert_output_images[channel, :, :], norm=normalizer)
                ax.axis('off')
                # fig.colorbar(ax.get_images()[0])

                fig.savefig(f'./tmp/fig_{channel}.png', bbox_inches='tight')
            print('Saved image data')
            return


if __name__ == '__main__':
    main()
