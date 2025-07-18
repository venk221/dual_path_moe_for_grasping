#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J analyse_
#SBATCH --output=/home/vkapoor/logs/analyse_%j.out
#SBATCH --error=/home/vkapoor/logs/analyse_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100

#SBATCH -p short
#SBATCH -t 12:00:00

module load cuda
conda activate ensemble_learning
python3 analyse_experts_ensemble.py ./data/Experts/Combined ./data/Ensembles/Unet/Combined_tune_1/epoch_19_iou_0.95 --iou 0.50