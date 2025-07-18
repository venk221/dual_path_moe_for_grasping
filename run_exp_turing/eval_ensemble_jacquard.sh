#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J eval_ensemble_jacquard_J
#SBATCH --output=/home/vkapoor/logs/eval_ensemble_jacquard_J_%j.out
#SBATCH --error=/home/vkapoor/logs/eval_ensemble_jacquard_J_%j.err

#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100

#SBATCH -p short
#SBATCH -t 12:00:00

conda init
conda activate ensemble_learning
module load cuda
python3 eval_ensemble.py ./data/Experts/Jacquard_0.2/ ./data/Ensembles/Resnet34/Jacquard_0.2/epoch_13_iou_0.67
