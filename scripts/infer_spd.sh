python infer_one_spd.py \
  --model_path "/mnt/data/nidhi/BSRD/logs/bsrd-2026-11-04-normalised-rgb-by255/bsrd-2026-04-11-22-53-40-049686/ema_0.9999_098000.pt" \
  --npy_path "/4tb_hdd/SinglePhotonChallenge/train_0/train/attic/000000.npy" \
  --image_size 800 \
  --burst_size 8 \
  --frame_group_size 64 \
  --normalize_grouped_frames True \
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
  --out_dir "./results/log_normalised_by_255/ema_0.9999_098000" \
  --out_name "pred.png" \
  --gpu_id 1 \


# MODEL_PATH="/mnt/data/nidhi/BSRD/logs/bsrd-2026-08-04/bsrd-2026-04-08-18-33-18-882143/ema_0.9999_095000.pt"
# NPY_PATH="/4tb_hdd/SinglePhotonChallenge/train_0/train/attic/000000.npy"
# OUT_DIR="./results/log_w_prepred/ema_0.9999_095000"

# mkdir -p $OUT_DIR

# for STEP in {50..100..10}
# do
#     echo "Running for start_step=$STEP"

#     python infer_one_spd.py \
#       --model_path "$MODEL_PATH" \
#       --npy_path "$NPY_PATH" \
#       --image_size 800 \
#       --burst_size 8 \
#       --frame_group_size 32 \
#       --normalize_grouped_frames True \
#       --channel_mult 1,1,2,2,4,4 \
#       --attention_resolutions 32,16,8 \
#       --num_channels 64 \
#       --num_head_channels 64 \
#       --num_res_blocks 2 \
#       --resblock_updown True \
#       --use_scale_shift_norm True \
#       --num_cond_features 48 \
#       --learn_sigma True \
#       --noise_schedule sigmoid \
#       --use_fp16 True \
#       --out_dir "$OUT_DIR" \
#       --out_name "pred_${STEP}.png" \
#       --gpu_id 1 \
#       --start_step $STEP

# done