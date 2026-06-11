#!/bin/bash

# Define your input and output directories
# Adjust BASE_DIR if "structures" is a specific subfolder, e.g., "/4tb_hdd/SinglePhotonChallenge/structures"
BASE_DIR="/4tb_hdd/SinglePhotonChallenge"
OUT_DIR="/4tb_hdd/SinglePhotonChallenge/bsrd_084000_results"

# Create the output directory if it doesn't exist
mkdir -p "$OUT_DIR"

# Find all .npy files in the base directory and its subdirectories
find "$BASE_DIR" -type f -name "*.npy" | while read -r npy_path; do

  # Extract the parent folder name (e.g., "attic") and the base filename (e.g., "000000")
  parent_dir=$(basename "$(dirname "$npy_path")")
  base_name=$(basename "$npy_path" .npy)
  
  # Create a unique output name to prevent overwriting: e.g., "attic_000000.png"
  unique_out_name="${parent_dir}_${base_name}.png"

  echo "---------------------------------------------------"
  echo "Processing: $npy_path"
  echo "Saving to:  $OUT_DIR/$unique_out_name"
  echo "---------------------------------------------------"

  # Run the Python inference script
  python infer_one_spd.py \
    --model_path "/mnt/data/nidhi/BSRD/logs/bsrd-2026-08-04/bsrd-2026-04-08-18-33-18-882143/ema_0.9999_088000.pt" \
    --npy_path "$npy_path" \
    --image_size 800 \
    --burst_size 8 \
    --frame_group_size 32 \
    --normalize_grouped_frames False \
    --channel_mult 1,1,2,2,4,4 \
    --attention_resolutions 32,16,8 \
    --num_channels 64 \
    --num_head_channels 64 \
    --num_res_blocks 2 \
    --resblock_updown True \
    --use_scale_shift_norm True \
    --num_cond_features 48 \
    --learn_sigma True \
    --noise_schedule sigmoid \
    --use_fp16 True \
    --out_dir "$OUT_DIR" \
    --out_name "$unique_out_name" \
    --gpu_id 1

done

echo "All inferences completed successfully!"