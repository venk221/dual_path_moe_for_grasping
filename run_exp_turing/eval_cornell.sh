#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J evalCombined_50_
#SBATCH --output=/home/vkapoor/logs/evalCombined_50_%j.out
#SBATCH --error=/home/vkapoor/logs/evalCombined_50_%j.err

#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=16G

#SBATCH --gres=gpu:1
#SBATCH -C A30|A100|H100|V100

#SBATCH -p short
#SBATCH -t 12:00:00

module load cuda
conda activate ensemble_learning
python eval_expert.py 'GGCNND_Cornell,GGCNND_Jacquard,GRCNN_Cornell,GRCNN_Jacquard,GPNN_Cornell,GPNN_Jacquard' Combined ./data/Experts/Combined_1

