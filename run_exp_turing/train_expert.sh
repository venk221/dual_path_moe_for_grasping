#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J train_Expert_
#SBATCH --output=/home/vkapoor/logs/train_Expert_%j.out
#SBATCH --error=/home/vkapoor/logs/train_Expert_%j.err

#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100

#SBATCH -p short
#SBATCH -t 23:00:00

module load cuda
conda activate grasp_vss_sta
python train.py --dataset-path ./data/Experts/Combined/ --net-type expert --out-dir ./data2/Experts/GGCNN/Combined_tune_1  --model GGCNN 
# python train.py --dataset-path ./data/Experts/Combined/ --net-type expert --out-dir ./data2/Experts/GRCNN/Combined_tune_1  --model GRCNN
# python train.py --dataset-path ./data/Experts/Combined/ --net-type expert --out-dir ./data2/Experts/GPNN/Combined_tune_1  --model GPNN 
 