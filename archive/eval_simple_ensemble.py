import argparse
import os
import yaml

parser = argparse.ArgumentParser(description='Evaluate an ensemble across several experts')
parser.add_argument('ensemble',
                    help='The ensemble to evaluate, should be in the config.yaml file')
parser.add_argument('dataset',
                    help='The same dataset used to evaluate the experts should be used here')
parser.add_argument('--start',
                    type=float,
                    default=0.0,
                    help='The start of the dataset when used to evaluate the experts')
parser.add_argument('--end',
                    type=float,
                    default=1.0,
                    help='The end of the dataset when used to evaluate the experts')
args = parser.parse_args()


def main():
    config = yaml.load(open('config_alt.yaml', 'r'))

    for ensemble in config['ensembles']:
        if ensemble['name'] == args.ensemble:
            cmd = ensemble['cmd'].format(args.dataset, args.start, args.end)
            os.system(cmd)
            return


if __name__ == '__main__':
    main()
