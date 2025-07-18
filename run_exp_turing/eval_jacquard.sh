#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J evalJ
#SBATCH --output=/home/vkapoor/logs/eval_jacquard_20%j.out
#SBATCH --error=/home/vkapoor/logs/eval_jacquardl_20%j.err

#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A100|A30|H100|V100

#SBATCH -p short
#SBATCH -t 12:00:00

module load cuda
conda activate ensemble_learning
python3 eval_expert.py 'GGCNND_Cornell,GGCNND_Jacquard,GGCNNRGB_Cornell,GGCNNRGB_Jacquard,GRCNN_Cornell,GRCNN_Jacquard,GPNN_Cornell,GPNN_Jacquard' Jacquard ./data/Experts/Jacquard_0.2 --end 0.2

