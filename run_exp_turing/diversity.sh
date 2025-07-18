#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J diversity_
#SBATCH --output=/home/vkapoor/logs/diversity_%j.out
#SBATCH --error=/home/vkapoor/logs/diversity_%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=16G

#SBATCH --gres=gpu:0

#SBATCH -p short
#SBATCH -t 12:00:00

conda activate ensemble_learning
module load cuda
python3 diversity_calc_alt_2.py --out_dir /home/vkapoor/workspace/Ensemble_Learning/data/Experts/Combined/ --output_dir /home/vkapoor/workspace/Ensemble_Learning/data/diversity/diversity_results.csv --expert_names "GGCNND_Cornell,GGCNND_Jacquard,GRCNN_Cornell,GRCNN_Jacquard,GPNN_Cornell,GPNN_Jacquard"