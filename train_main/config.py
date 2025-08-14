# File: config.py
import argparse
from email import parser

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Grasping Ensembles with Optuna, W&B, and Reproducibility"
    )

    # Paths
    parser.add_argument('--out-dir', type=str, default='./trained_models_optuna')
    parser.add_argument('--log-base-dir', type=str, default='./run_logs')
    parser.add_argument('--dataset-path', type=str, required=True)
    parser.add_argument('--ggcnn-weights', type=str, default=None,
                        help='File or directory; if directory last .pth chosen')
    parser.add_argument('--grcnn-weights', type=str, default=None)
    parser.add_argument('--gpnn-weights', type=str, default=None)

    parser.add_argument('--pretrained-ensemble', type=str, default=None,
                        help='Path to a pretrained ENSEMBLE .pth (state_dict or checkpoint). If set, training is skipped.')
    parser.add_argument('--auto-resume', action='store_true',
                    help='If a latest checkpoint exists for this trial/fold, resume from it.')
    parser.add_argument('--resume-path', type=str, default=None,
                    help='Manually provide a checkpoint .pth to resume from (overrides auto).')
    parser.add_argument('--unified-channels', type=int, default=None,
                    help='Projection/out channels used inside the ensemble (e.g., 48 or 64).')
    parser.add_argument('--router-hidden-dim', type=int, default=None,
                        help='Hidden channels for router blocks (e.g., 96 or 192).')
    
    # Model / run
    parser.add_argument('--model', type=str, default='CBAMEnsemble')
    parser.add_argument('--net-type', type=str, choices=['ensemble','expert'], default='ensemble')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deterministic', action='store_true', help='Force deterministic CuDNN')
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--grad-clip', type=float, default=None, help='Max grad norm; disabled if None')
    parser.add_argument('--sanity-check', type=str, default=None,
                        choices=['garbage_features','zero_features','single_expert_gr','single_expert_gg','single_expert_gp'])

    # W&B
    parser.add_argument('--no-wandb', action='store_true')
    parser.add_argument('--wandb-project', type=str, default='ensemble_learning')
    parser.add_argument('--wandb-entity', type=str, default='venkmullur221')

    # Splits
    parser.add_argument('--images-per-object', type=int, default=5)
    parser.add_argument('--train-split-ratio', type=float, default=0.8)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--num-workers', type=int, default=4)

    # Optuna / search
    parser.add_argument('--n-trials-per-fold', type=int, default=10)
    parser.add_argument('--fixed-lr', type=float, default=None)
    parser.add_argument('--fixed-bs', type=int, default=None)
    parser.add_argument('--fixed-epochs', type=int, default=None)
    parser.add_argument('--min-epochs-trial', type=int, default=30)
    parser.add_argument('--max-epochs-trial', type=int, default=50)
    parser.add_argument('--train-metric-freq', type=int, default=None)

    # Diagnostics / saving
    parser.add_argument('--save-env-freeze', action='store_true', help='Write pip freeze once')
    parser.add_argument('--router-diagnostics', action='store_true')
    parser.add_argument('--inference-dump', action='store_true', help='Dump sample preds each epoch')
    parser.add_argument('--inference-dump-limit', type=int, default=4)

    return parser.parse_args()