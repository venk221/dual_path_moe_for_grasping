import argparse
import sys
import os
import yaml

import numpy as np

from eval_expert import load_expert_config
from select_to_remove import parse_mats, get_best_to_remove, average_val


def log_and_execute(cmd, log_file):
    log_file.write(f'Executing {cmd}\n')

    status = os.system(cmd)

    log_file.write(f'Command return status {status}\n')
    return status


def run_pipeline(experts, root_dir, log_file):
    expert_names = ' '.join(experts)
    log_file.write(f'Evaluating and trainin ensemble on {expert_names}\n')

    output_dir = os.path.join(root_dir, '__'.join(experts))
    expert_output_dir = os.path.join(output_dir, 'expert_out')
    diversity_output_dir = os.path.join(output_dir, 'diversity.csv')
    ensemble_output_dir = os.path.join(output_dir, 'ensemble')

    if os.path.exists(output_dir):
        log_file.write(f'Already existing output directory {output_dir}, skipping\n')
        return expert_output_dir, diversity_output_dir, ensemble_output_dir
    os.mkdir(output_dir)

    # Evaluate experts
    comma_separated_experts = ','.join(experts)
    # Don't create the directory, this script will make it on its own and will be interactive if it exists
    log_and_execute(f'env/bin/python3 eval_expert_alt.py {comma_separated_experts} Combined {expert_output_dir} --batch_size 1', log_file)

    # Compute diversity criteria
    log_and_execute(f'env/bin/python3 diversity_calc_alt.py {expert_output_dir} --output_dir {diversity_output_dir}', log_file)

    # Train ensemble
    os.mkdir(ensemble_output_dir)
    log_and_execute(f'env/bin/python3 train_ensemble.py --out-dir {ensemble_output_dir} --dataset expert --dataset-path {expert_output_dir} --model FGENN', log_file)

    # All done, return the output directories produced
    return expert_output_dir, diversity_output_dir, ensemble_output_dir


def next_expert_list(diversity_file, opt_dir):
    diversity_data = open(diversity_file, 'r').read()
    expert_names, mats = parse_mats(diversity_data)
    desired_mat = np.array(mats['Q'], dtype=float)

    to_remove, after_score = get_best_to_remove(desired_mat, len(expert_names), opt_dir)
    before_score = average_val(desired_mat)
    return to_remove, before_score, after_score


def main():
    # Start with all experts, run the pipeline to get an ensemble, remove an expert, and run it again
    parser = argparse.ArgumentParser()
    parser.add_argument('expert_names', help='Comma-separated list of expert names to begin the run', type=str)
    parser.add_argument('output_dir', help='Output directory where all data will be created', type=str)
    args = parser.parse_args()
    print(args)
    # First, create the output directory
    print(f'Preparing output directory {args.output_dir}')
    try:
        os.mkdir(args.output_dir)
    except OSError as err:
        if err.strerror != 'File exists':
            print(f'Failed to create output directory: {err.strerror}, aborting')
            raise

    # Check if we have any expert that isn't in the config_alt.yaml file
    print('Checking experts in the config file')
    config_data = yaml.load(open('config_alt.yaml', 'r'), Loader=yaml.BaseLoader)
    print(config_data)
    for expert in args.expert_names.split(','):
        if load_expert_config(expert, config_data) is None:
            print(f'Unrecognized expert {expert}')
            sys.exit(1)

    # Now, start running pipelines until we have two experts left
    # Also, once done, go in the opposite direction
    # Keep a log of everything we're doing for reference
    log_path = os.path.join(args.output_dir, 'log.txt')
    if os.path.exists(log_path):
        print(f'Log file {log_path} already exists, removing')
        os.remove(log_path)
    log_file = open(log_path, 'w')

    print(f'Starting, log file created at {log_path}')
    for opt_dir in ['min', 'max']:
        log_file.write(f'Attempting to {opt_dir} the Q statistic\n')
        expert_pool = args.expert_names.split(',')
        while len(expert_pool) >= 2:
            expert_file, diversity_file, ensemble_file = run_pipeline(expert_pool, args.output_dir, log_file)
            # Determine which expert to remove
            expert_idx, before, after = next_expert_list(diversity_file, opt_dir)
            log_file.write(f'Removing {expert_pool[expert_idx]} changes Q from {before} to {after}\n')
            del expert_pool[expert_idx]

    sys.exit(0)


if __name__ == '__main__':
    main()
