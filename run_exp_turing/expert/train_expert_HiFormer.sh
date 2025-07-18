#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J HiFormer_trainExpert
#SBATCH --output=/home/vkapoor/logs/HiFormertrainExpert_%j.out
#SBATCH --error=/home/vkapoor/logs/HiFormer_trainExpert_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100|L40S

#SBATCH -p short
#SBATCH -t 23:00:00

module load cuda
conda activate grasp_vss_sta
python train.py --net-type expert --out-dir ./data2/Experts/HiFormer/Cropping/Combined_tune_1/ --dataset-path ./data/Experts/Combined/ --model HiFormer

