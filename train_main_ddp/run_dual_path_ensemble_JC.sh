#!/bin/bash
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --gres=gpu:4
#SBATCH --mem=64g
#SBATCH -t 124:00:00
#SBATCH -p long
#SBATCH -o logs/dual_path_moe_v1_multi_gpu.out
#SBATCH -e logs/dual_path_moe_v1_multi_gpu.err

echo "=== Job started on $(hostname) ==="

source ~/anaconda3/bin/activate ensemble_learning || exit 1

export MASTER_PORT=${MASTER_PORT:=29500}        # unique rendez-vous port
export MASTER_ADDR=$(hostname)

cd /home/vmullur/en_learning_mer/ensemble_learning || exit 1

torchrun --standalone \
         --nproc_per_node=${SLURM_GPUS_ON_NODE:-4} \
         train_main_ddp/train.py \
         --distributed \
         --out-dir=/home/vmullur/en_learning_mer/ensemble_learning/out_dirs/cross_attn_ensemble_v1 \
         --dataset-path=/home/vmullur/ensemble_learning/Ensemble_Learning/dataset_dir \
         --model=ImprovedOptimizedEnsemble \
         --n-folds 5 \
         --n-trials-per-fold 1 \
         --num-workers 8 \
         "$@"

echo "=== Job finished ==="
