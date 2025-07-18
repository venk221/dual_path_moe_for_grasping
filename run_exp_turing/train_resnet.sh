#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J train_resnet_combined_tune_
#SBATCH --output=/home/vkapoor/logs/train_resnet_combined_tune_%j.out
#SBATCH --error=/home/vkapoor/logs/train_resnet_combined_tune_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100|L40S|H200

#SBATCH -p short
#SBATCH -t 12:00:00

module load cuda
conda init
conda activate ensemble_learning
python train_resnet_tune.py --out-dir ./data/Ensembles/ResnetCustomTune/Combined_tune/ --dataset-path ./data/Experts/Combined/

