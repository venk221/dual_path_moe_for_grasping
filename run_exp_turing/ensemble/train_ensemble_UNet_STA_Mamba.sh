#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J UNet_STA_Mamba_trainEnsemble
#SBATCH --output=/home/vkapoor/logs/UNet_STA_Mamba_trainEnsemble_%j.out
#SBATCH --error=/home/vkapoor/logs/UNet_STA_Mamba_trainEnsemble_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A100|H100

#SBATCH -p long
#SBATCH -t 50:00:00

module load cuda
conda activate grasp_vss_sta
python train.py --net-type ensemble --out-dir ./data2/Ensembles/UNet_STA_Mamba/Cropping/Combined_tune_1/ --dataset-path ./data/Experts/Combined/ --model UNet_STA_Mamba

