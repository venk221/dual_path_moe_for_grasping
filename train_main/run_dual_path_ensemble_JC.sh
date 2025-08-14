#!/bin/bash
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -t 72:00:00
#SBATCH --mem=40g
#SBATCH -p long
#SBATCH -o logs/dual_path_ensemble_final_v2.out
#SBATCH -e logs/dual_path_ensemble_final_v2.err

echo "--- Starting Job ---"
echo "Job running on: $(hostname)"

source ~/anaconda3/bin/activate ensemble_learning || exit 1

echo "Python path: $(which python)"
echo "Python version: $(python --version)"

# ✅ Change to the project root directory
cd /home/vmullur/en_learning_mer/ensemble_learning || exit 1

# Run training
python3 -m train_main.train \
  --out-dir=/home/vmullur/en_learning_mer/ensemble_learning/out_dirs/dual_path_ensemble_final_v1 \
  --dataset-path=/home/vmullur/ensemble_learning/Ensemble_Learning/dataset_dir \
  --model=ImprovedOptimizedEnsemble \
  --n-folds=5 \
  --n-trials-per-fold=1

# python3 -m torch.distributed.run --nproc_per_node=1 --master_port=12345 train_main/train.py \
#   --out-dir=/home/vmullur/en_learning_mer/ensemble_learning/out_dirs/dual_path_ensemble_final_v1 \
#   --dataset-path=/home/vmullur/ensemble_learning/Ensemble_Learning/dataset_dir \
#   --model=ImprovedOptimizedEnsemble \
#   --n-folds=5 \
#   --n-trials-per-fold=1 \
#   --resume-path=/home/vmullur/en_learning_mer/ensemble_learning/out_dirs/dual_path_ensemble_final_v1/ImprovedOptimizedEnsemble_ensemble_20250729_212752/trial_0_fold_1/checkpoint_latest.pth

echo "--- Job Finished ---"

