#!/bin/bash
#SBATCH --partition=a6000 #[a100, *a6000, p6000, *rtx8000, rtx2080ti, rtx2080ti_sm]
#SBATCH --nodes=1
#SBATCH --nodelist
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --qos=a6000_qos #[a100_qos, *a6000_qos, rtx_qos]
#SBATCH --time=2-00:00:00
#SBATCH --output=/path/%x.%j.out
#SBATCH --error=/path/%x.%j.err
#SBATCH --job-name=run_CLAM_inference

# Source the initialization script
source /path/to/python/environment

DATA_DIR="/path/to/features_uni_v2"
DATA_CSV="/path/to/csv/with/slides_labels.csv"
RESULTS_DIR="/path/to/CLAM/results"

echo ">>>>>> Running CLAM Inference"
python eval.py --data_root_dir "$DATA_DIR" --labels_csv "$DATA_CSV" --results_dir "$RESULTS_DIR" --task task_hrd_prediction --k 5 --split all --embed_dim 1536 --models_exp_code hrd_IKNL_s1 --save_exp_code UoB_inference 

echo ">>>>>> CLAM Inference :: All processes completed!"