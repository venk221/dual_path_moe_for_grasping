#!/bin/bash

#SBATCH --mail-user=vkapoor@wpi.edu
#SBATCH --mail-type=ALL

#SBATCH -J setup_turing
#SBATCH --output=/home/vkapoor/logs/setup%j.out
#SBATCH --error=/home/vkapoor/logs/setup%j.err

#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=8G
#SBATCH -p short
#SBATCH -t 12:00:00

sh ./setup.sh
