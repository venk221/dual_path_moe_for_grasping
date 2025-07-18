#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J train_vmunet_C
#SBATCH --output=/home/vkapoor/logs/train_vmunet_C_%j.out
#SBATCH --error=/home/vkapoor/logs/train_vmunet_C_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100

#SBATCH -p long
#SBATCH -t 24:00:00

module load cuda
conda activate vmunet
python3 train_vmunet.py --out-dir ./data/vmunet/Cornell --dataset-path ./data/Experts/Cornell/
