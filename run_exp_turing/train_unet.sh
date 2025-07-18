#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J trainUnetCombined
#SBATCH --output=/home/vkapoor/logs/trainUnetCombined_%j.out
#SBATCH --error=/home/vkapoor/logs/trainUnetCombined_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100

#SBATCH -p long
#SBATCH -t 120:00:00

module load cuda
conda init
conda activate ensemble_learning
python train_ensemble.py --out-dir ./data/Ensembles/Unet/Combined --dataset-path ./data/Experts/Combined/ --batch-size 16

