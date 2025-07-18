import argparse
import sys
import os
import yaml
import shutil
import logging
import subprocess
import numpy as np
from utils.common import load_expert_config
from select_to_remove import parse_mats, get_best_to_remove, average_val

# Initialize the logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def log_and_execute(cmd,input=None):
    logging.info(f'Executing {cmd}\n')

    result = subprocess.run(
        cmd,
        input=input,  
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    # Check if the command was successful
    if result.returncode == 0:
        print("Script executed successfully")
        logging.info(f'Command return status {result.stdout}\n')
    else:
        print("Error executing script:")
        logging.info(f'Command return status {result.stderr}\n')

def run_pipeline(experts, root_dir):
    expert_names = ' '.join(experts)
    logging.info(f'Evaluating and trainin ensemble on {expert_names}\n')

    output_dir = os.path.join(root_dir, '__'.join(experts))
    logging.info(f'Path current run: {output_dir}\n')
    expert_output_dir = os.path.join(output_dir, 'expert_out')
    diversity_output_dir = os.path.join(output_dir, 'diversity.csv')
    ensemble_output_dir = os.path.join(output_dir, 'ensemble')

    if os.path.exists(output_dir):
        logging.info(f'Already existing output directory {output_dir}, skipping\n')
        return expert_output_dir, diversity_output_dir, ensemble_output_dir
    os.mkdir(output_dir)

    # Evaluate experts
    comma_separated_experts = ','.join(experts)
    # Don't create the directory, this script will make it on its own and will be interactive if it exists
    # command_eval_exp = [
    #     './Experts/env/bin/python3',
    #     './eval_expert_alt.py',
    #     '--experts', comma_separated_experts,
    #     '--dataset', 'Combined',
    #     '--out_dir', expert_output_dir]
    command_eval_exp = [
        'python3',
        './eval_expert.py',
        '--experts', comma_separated_experts,
        '--dataset', 'Cornell',
        '--out_dir', expert_output_dir]
    log_and_execute(command_eval_exp,input='y\n')

    # Compute diversity criteria
    command_div = [
        './Ensembles/env/bin/python3.9',
        './diversity_calc_alt.py',
        '--out_dir', expert_output_dir,
        '--iou', '0.25',
        '--output_dir', diversity_output_dir]
    log_and_execute(command_div)

    # Train ensemble
    os.mkdir(ensemble_output_dir)
    ens_log_path = os.path.join(ensemble_output_dir, 'log')
    command_ens = [
        './Ensembles/env/bin/python3.9',
        './train_ensemble_alt.py',
        '--out-dir', ensemble_output_dir,
        '--dataset-path', expert_output_dir,
        '--logdir', ens_log_path,
        '--network', 'GRCNN',
        '--split', '0.6']
    log_and_execute(command_ens)

    # All done, return the output directories produced
    return expert_output_dir, diversity_output_dir, ensemble_output_dir


def next_expert_list(diversity_file, opt_dir):
    diversity_data = open(diversity_file, 'r').read()
    expert_names, mats = parse_mats(diversity_data)
    desired_mat = np.array(mats['Q'], dtype=float)

    to_remove, after_score = get_best_to_remove(desired_mat, len(expert_names), opt_dir)
    before_score = average_val(desired_mat)
    return to_remove, before_score, after_score


if __name__ == '__main__':
    # Start with all experts, run the pipeline to get an ensemble, remove an expert, and run it again
    parser = argparse.ArgumentParser()
    parser.add_argument('--expert_names', help='Comma-separated list of expert names to begin the run', type=str)
    parser.add_argument('--output_dir', help='Output directory where all data will be created', type=str)
    args = parser.parse_args()

    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)
        os.mkdir(args.output_dir)
    else:
        os.mkdir(args.output_dir)
    
    # Initialize logging
    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        filename="{0}/{1}.log".format(args.output_dir, 'log'),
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

    logging.info('output directory {}'.format(args.output_dir))
            
    # Check if we have any expert that isn't in the config_alt.yaml file
    # print('Checking experts in the config file')
    logging.info('Checking experts in the config file')
    config_data = yaml.safe_load(open('./config_alt_2.yaml', 'r'))
    for expert in args.expert_names.split(','):
        if load_expert_config(expert, config_data) is None:
            logging.info(f'Unrecognized expert {expert}')
            # print(f'Unrecognized expert {expert}')
            sys.exit(1)

    # Now, start running pipelines until we have two experts left
    # Also, once done, go in the opposite direction
    # Keep a log of everything we're doing for reference
    log_path = os.path.join(args.output_dir, 'full_log.txt')
    if os.path.exists(log_path):
        logging.info(f'Log file {log_path} already exists, removing')
        os.remove(log_path)
    # log_file = open(log_path, 'w')
    print(f'Starting, log file created at {log_path}')

    for opt_dir in ['min', 'max']:
        logging.info(f'Attempting to {opt_dir} the Q statistic\n')
        expert_pool = args.expert_names.split(',')
        while len(expert_pool) >= 1:
            expert_file, diversity_file, ensemble_file = run_pipeline(expert_pool, args.output_dir)
            # Determine which expert to remove
            expert_idx, before, after = next_expert_list(diversity_file, opt_dir)
            logging.info(f'Removing {expert_pool[expert_idx]} changes Q from {before} to {after}\n')
            del expert_pool[expert_idx]

    sys.exit(0)

