#!/bin/bash
#SBATCH --job-name=spatiotemporal_probing
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1

#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G

# Usage: sbatch scripts/probe.sh <run_name> <checkpoint_step>
#   e.g. sbatch scripts/probe.sh rvm_500K_multi_Ch 500000

export SCRATCH=~/myscratch
export DATA_DIR=~/myimaging

export XDG_CACHE_HOME=$SCRATCH/.cache
export WANDB_API_KEY=$(cat ~/.wandb_key)

RUN=$1
STEP=$2

cd ~/spatiotemporal-signaling/src/training/RVM
source .venv/bin/activate

python -u downstream_eval.py --run_config checkpoints/$RUN/config.json \
                             --checkpoint_path checkpoints/$RUN/checkpoint_$STEP \
                             --dataset_path $SCRATCH/geminin_drugs.zarr \
                             --eval_bank eval_bank/bank_v1.csv \
                             --out_dir eval/$RUN/bank_v1_step_$STEP \
                             --num_threads 12
