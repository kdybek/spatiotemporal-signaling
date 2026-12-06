#!/bin/bash
#SBATCH --job-name=spatiotemporal_eval_bank
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

#SBATCH --partition=all

#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

export SCRATCH=~/myscratch
export DATA_DIR=$SCRATCH/datasets

cd $SCRATCH/spatiotemporal-signaling/
git restore .
git pull
cd src/training/RVM
source .venv/bin/activate

python -u make_eval_bank.py --dataset_path $DATA_DIR/geminin_drugs_full_vid_3.zarr \
                            --split_config downstream_split.yaml \
                            --output eval_bank/bank_v1.csv \
                            --clips_per_video 200
