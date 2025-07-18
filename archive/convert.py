# Converts datasets into a common format

import yaml
import os
import shutil
import sys
import importlib

import numpy as np
from imageio import imwrite


# This is the database name in config.yaml that we want to output
# All other databases will be combined into this
combined_db_name = 'Combined'


def padded_num(num, pad_len):
    ret = str(num)
    if len(ret) < pad_len:
        ret = '0' * (pad_len - len(ret)) + ret
    return ret


def main():
    config = yaml.load(open('config.yaml'), Loader=yaml.SafeLoader)['datasets']

    # Figure out the output directory from the config file
    output_dir = None
    for db in config:
        if db['name'] == combined_db_name:
            output_dir = db['dir']
    if output_dir is None:
        print(f'Failed to find database with name {combined_db_name} in config.yaml')
        sys.exit(1)

    if os.path.exists(output_dir):
        choice = input(f'Output directory {output_dir} exists, delete and re-create? (y/N)')
        if choice == 'y':
            print('Deleting')
            try:
                shutil.rmtree(output_dir)
            except OSError as e:
                print(f'Error deleting {output_dir}, error: {e.strerror}')
        else:
            sys.exit(0)

    os.mkdir(output_dir)
    outer_dir = 0
    inner_dir = 0
    # Create first directory
    write_dir = os.path.join(output_dir, padded_num(outer_dir, 2))
    os.mkdir(write_dir)
    for database in config:
        if database['name'] == combined_db_name:
            continue

        db_name = database['name']
        print(f'Processing {db_name}')

        # Create an instance of the database class
        db_class = getattr(importlib.import_module(database['py']), 'Dataset')(database['dir'])
        for idx in range(len(db_class)):
            item = db_class.get_by_id(idx)
            print(f'Processing {idx + 1} / {len(db_class)}')
            # Output all files to write_dir
            col_img = item.rgb_img
            dep_img = item.dep_img
            grasps = np.zeros((len(item.grasp_arr), 6))
            for grasp_idx, grasp in enumerate(item.grasp_arr):
                grasps[grasp_idx, :2] = grasp.center()
                grasps[grasp_idx, 2] = grasp.angle()
                grasps[grasp_idx, 3] = grasp.length()
                grasps[grasp_idx, 4] = grasp.width()
                grasps[grasp_idx, 5] = grasp.score()

            # Save output
            prefix = padded_num(inner_dir, 3)
            imwrite(os.path.join(write_dir, f'{prefix}rgb.png'), col_img)
            imwrite(os.path.join(write_dir, f'{prefix}d.tiff'), dep_img.astype(np.float32))
            np.save(os.path.join(write_dir, f'{prefix}g.npy'), grasps)

            inner_dir += 1
            if inner_dir >= 1000:
                outer_dir += 1
                inner_dir = 0
                # Create new directory
                write_dir = os.path.join(output_dir, padded_num(outer_dir, 2))
                try:
                    os.mkdir(write_dir)
                except FileExistsError:
                    print('Outer directory already exists')


if __name__ == '__main__':
    main()
