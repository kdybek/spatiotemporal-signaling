#!/bin/bash
#SBATCH --job-name=spatiotemporal_signaling_rvm
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1

#SBATCH --time=256:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G

export SCRATCH=~/myscratch
export DATA_DIR=~/myimaging

export XDG_CACHE_HOME=$SCRATCH/.cache
export WANDB_API_KEY=$(cat ~/.wandb_key)

cd ~/spatiotemporal-signaling/src/training/RVM
source .venv/bin/activate

python main.py --dataset_path $SCRATCH/geminin_drugs.zarr \
               --run_group rvm_multi_Ch \
               --save_dir checkpoints/rvm_multi_Ch_exp_norm \
               --channel_names "Ch_H2B Ch_ERK-KTR Ch_AKT-KTR Ch_Geminin" \
               --transforms "arcsinh butterworth experiment_norm" \
               --src_masking_ratio 0.0 \
               --eval_bank eval_bank/bank_v1.csv
