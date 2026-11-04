#!/bin/bash
#SBATCH --partition=a6000 #[a100, *a6000, p6000, *rtx8000, rtx2080ti, rtx2080ti_sm]
#SBATCH --nodes=1
#SBATCH --nodelist
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --qos=a6000_qos #[a100_qos, *a6000_qos, rtx_qos]
#SBATCH --time=1-00:00:00
#SBATCH --output=/path/%x.%j.out
#SBATCH --error=/path/%x.%j.err
#SBATCH --job-name=run_trident

# Source the initialization script
source /path/to/python/environment

SLIDE_DIR="/path/to/wsis"
OUTPUT_DIR="/path/to/features/and/other/outputs"

echo ">>>>>> Running TRIDENT "

# python run_batch_of_slides.py --task all --wsi_dir "$SLIDE_DIR" --job_dir "$OUTPUT_DIR" --reader_type openslide --mag 20 --patch_size 256 --segmenter grandqc --remove_artifacts --patch_encoder uni_v2 --max_workers 16 --batch_size 256
python run_batch_of_slides.py --task all --wsi_dir "$SLIDE_DIR" --job_dir "$OUTPUT_DIR" --reader_type openslide --mag 5 --patch_size 256 --segmenter hest --remove_penmarks --patch_encoder uni_v2 --max_workers 16 --batch_size 256

#--mag differs for each cohort, depending on the scanner (UoB & UoE - 20; NKI - 10; LUMC - 5) >> using 0.5 mpp
#--segmenter grandqc --remove_artifacts (default); --segmenter hest --remove_penmarks (for .mrxs files)

echo "TRIDENT :: All processes completed!"