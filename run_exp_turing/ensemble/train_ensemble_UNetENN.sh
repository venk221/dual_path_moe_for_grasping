#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J UNetENN_trainEnsemble
#SBATCH --output=/home/vkapoor/logs/UNetENN_trainEnsemble_%j.out
#SBATCH --error=/home/vkapoor/logs/UNetENN_trainEnsemble_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100|L40S

#SBATCH -p short
#SBATCH -t 23:00:00

module load cuda
conda activate grasp_vss_sta
python train.py --net-type ensemble --out-dir ./data2/Ensembles/Unet/Combined_tune_1/ --dataset-path ./data/Experts/Combined/ --model UNetENN

