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
#SBATCH --job-name=run_CLAM

# Source the initialization script
source /path/to/python/environment

DATA_DIR="/path/to/features_uni_v2"
DATA_CSV="/path/to/csv/with/slides_labels.csv"
OUTPUT_DIR="/path/to/CLAM/outputs"

echo ">>>>>> Running CLAM "
python create_splits_seq.py --task task_hrd_prediction --labels_csv "$DATA_CSV" --label_frac 1 --val_frac 0.1 --test_frac 0.1 --k 5
python main.py --data_root_dir "$DATA_DIR" --results_dir "$OUTPUT_DIR" --labels_csv "$DATA_CSV" --exp_code aaimc_hrd --k 5 --embed_dim 1536 --task task_hrd_prediction --inst_loss svm --early_stopping --weighted_sample --log_data 
echo ">>>>>> CLAM :: All processes completed!"