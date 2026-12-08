#!/bin/bash
#SBATCH --job-name=spatiotemporal_baseline
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1

#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G

# Evaluates the per-channel mean / std baseline on the evaluation bank, with the channels and
# preprocessing (transforms) of a training run, so it can be compared with that run's model.
#
# Usage: sbatch scripts/baseline.sh <run_name>
#   e.g. sbatch scripts/baseline.sh rvm_multi_Ch_exp_norm
# Results: eval/baseline_<run_name>/bank_v1

export SCRATCH=~/myscratch
export DATA_DIR=~/myimaging

export XDG_CACHE_HOME=$SCRATCH/.cache
export WANDB_API_KEY=$(cat ~/.wandb_key)

RUN=$1

cd ~/spatiotemporal-signaling/src/training/RVM
source .venv/bin/activate

python -u downstream_eval.py --baseline_model \
                             --run_config checkpoints/$RUN/config.json \
                             --dataset_path $SCRATCH/geminin_drugs.zarr \
                             --eval_bank eval_bank/bank_v1.csv \
                             --out_dir eval/baseline_$RUN/bank_v1 \
                             --num_threads 12
