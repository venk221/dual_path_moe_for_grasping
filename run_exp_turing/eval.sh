#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J evalUnet_best
#SBATCH --output=/home/vkapoor/logs/evalUnet_best%j.out
#SBATCH --error=/home/vkapoor/logs/evalUnet_best%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100|L40S
#SBATCH -p short
#SBATCH -t 12:00:00

module load cuda
conda activate ensemble_learning
# python3 eval_ensemble.py ./data/Experts/Combined/ ./data/Ensembles/Unet/Combined_tune_1/epoch_05_iou_0.97 --iou 0.50
python3 eval_ensemble.py ./data/Experts/Combined/ ./data/Ensembles/Unet/Combined_tune_2/epoch_06_iou_0.95