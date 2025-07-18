#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J eval_ensemble_resnet_cornell_C
#SBATCH --output=/home/vkapoor/logs/eval_ensemble_resnet_cornell_C%j.out
#SBATCH --error=/home/vkapoor/logs/eval_ensemble_resnet_cornell_C%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100

#SBATCH -p short
#SBATCH -t 12:00:00

conda activate ensemble_learning
module load cuda
python3 eval_ensemble.py ./data/Experts/Jacquard_0.2/ ./data/Ensembles/Resnet34/Cornell/epoch_14_iou_0.51
