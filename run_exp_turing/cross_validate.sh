#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J crossvalidate
#SBATCH --output=/home/vkapoor/logs/crossvalidate_%j.out
#SBATCH --error=/home/vkapoor/logs/crossvalidate_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100

#SBATCH -p long
#SBATCH -t 120:00:00

module load cuda
conda activate ensemble_learning
python3 train_ensemble_cross_validate.py --out-dir ./data/Ensembles/Unet/Combined_cv_2/ --dataset-path ./data/Experts/Combined/