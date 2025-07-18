#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J trainExpert_HiFormer_
#SBATCH --output=/home/vkapoor/logs/trainExpert_HiFormer_%j.out
#SBATCH --error=/home/vkapoor/logs/trainExpert_HiFormer_%j.err

#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A100|H100

#SBATCH -p short
#SBATCH -t 23:00:00

module load cuda
conda activate grasp_vss_sta
python3 train_expert.py --out-dir ./data/Experts/VMUnet/Combined_tune_1/ --dataset-path ./data/Experts/Combined/ --model VMUnet --n-trials 30
 