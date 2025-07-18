import argparse
import importlib
import yaml
import sys
import math

import numpy as np
import matplotlib.pyplot as plt
from imageio import imread

parser = argparse.ArgumentParser(description='Visualize grasps from any given dataset')
parser.add_argument('dataset', type=str, help='Which dataset to load objects from')
parser.add_argument('--file', type=str, help='The specific file in the dataset to visualize')
parser.add_argument('--id', type=int, help='The numeric id of the file as loaded by the dataset object')
parser.add_argument('--grasp_types', type=int, default=1,
                    help='The type of grasps to display, 0: negative, 1: positive, -1: both')
parser.add_argument('--image_type', type=str, default='rgb',
                    help='Which image to display in the background, either rgb or depth')
parser.add_argument('--limit_grasps', type=int, help='Number of grasps to display',
                    required=False)


def linepts(center, angle, length):
    delta = (math.cos(angle), math.sin(angle))
    return np.array([(center[0] - int(delta[0] * length / 2), center[1] - int(delta[1] * length / 2)),
                     (center[0] + int(delta[0] * length / 2), center[1] + int(delta[1] * length / 2))])


def main():
    args = parser.parse_args()
    if args.file is not None and args.id is not None:
        parser.error('Please provide either a file or id to visualize, not both')
    elif args.id is None and args.file is None:
        parser.error('Please provide either a file or id to visualize')

    if args.grasp_types not in [-1, 0, 1]:
        parser.error('Invalid grasp_type, please provide either -1, 0, or 1')

    if args.image_type not in ['rgb', 'depth']:
        parser.error('image_type should be either rgb or depth')

    # Try to load the dataset
    config = yaml.load(open('config.yaml'), Loader=yaml.SafeLoader)['datasets']
    dataset = None
    for ds in config:
        if ds['name'] == args.dataset:
            loc = ds['dir']
            print(f'Loading dataset {args.dataset} from {loc}')
            dataset = getattr(importlib.import_module(ds['py']), 'Dataset')(ds['dir'])
    if dataset is None:
        print(f'Failed to find dataset {dataset}')
        sys.exit(1)

    if args.file:
        item = dataset.get_by_filename(args.file)
    else:
        item = dataset.get_by_id(args.id)

    plt.figure()
    if args.image_type == 'rgb':
        plt.imshow(item.rgb_img.transpose((1, 2, 0)) * 255)
    else:
        plt.imshow(item.dep_img)

    to_display = []
    grasp_centers = []
    for grasp in item.grasp_arr:
        if args.grasp_types == -1 or args.grasp_types == grasp.score():
            grasp_centers.append([grasp.center()[0], grasp.center()[1]])
            # Generate line points
            grasp_line_pts = np.zeros((5, 2))
            grasp_line_pts[:2] = linepts(grasp.center(), grasp.angle(), grasp.width())
            grasp_line_pts[2] = grasp.center()
            grasp_line_pts[3:] = linepts(grasp.center(), grasp.angle() + np.pi / 2, grasp.length())
            to_display.append(grasp_line_pts)
    if args.limit_grasps is not None:
        if args.limit_grasps == 0:
            to_display = []
        else:
            to_display = [to_display[idx] for idx in range(len(to_display)) if idx in list(range(0, len(to_display), len(to_display) // args.limit_grasps))]

    for idx in range(len(to_display)):
        plt.scatter(grasp_centers[idx][0], grasp_centers[idx][1])
        if len(to_display) > 0:
            plt.plot(to_display[idx][:, 0], to_display[idx][:, 1])

    plt.show()


if __name__ == '__main__':
    main()
