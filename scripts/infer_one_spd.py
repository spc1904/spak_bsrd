import argparse
import os
import sys

import cv2
import numpy as np
import torch as th

from guided_diffusion import dist_util, logger
from guided_diffusion.script_util import (
    model_and_diffusion_defaults_bsr,
    create_model_and_diffusion_bsr,
    add_dict_to_argparser,
    args_to_dict,
)
from datasets.single_photon_dataset import aggregate_photon_frames

# run:
# python infer_one_spd.py \
#   --model_path "./logs/bsrd-2026-03-31-XX-XX-XX-XXXXXX/model000200.pt" \
#   --npy_path "/path/to/your/sample.npy" \
#   --image_size 800 \
#   --burst_size 8 \
#   --channel_mult 1,1,2,2,4,4 \
#   --attention_resolutions 100,50,25 \
#   --num_channels 64 \
#   --num_head_channels 64 \
#   --num_res_blocks 2 \
#   --learn_sigma True \
#   --noise_schedule sigmoid \
#   --use_fp16 True \
#   --out_dir "./inference_out" \
#   --out_name "pred.png" \
#   --gpu_id 0

def rgb_to_bayer(burst_rgb_tchw: th.Tensor) -> th.Tensor:
    """
    Convert [T, 3, H, W] RGB to [T, 4, H/2, W/2] Bayer (RGGB-style indexing used in dataset).
    """
    r = burst_rgb_tchw[:, 0, 0::2, 0::2]
    g1 = burst_rgb_tchw[:, 1, 0::2, 1::2]
    g2 = burst_rgb_tchw[:, 1, 1::2, 0::2]
    b = burst_rgb_tchw[:, 2, 1::2, 1::2]
    return th.stack((r, g1, g2, b), dim=1)


def load_raw_burst_from_npy(
    npy_path: str,
    burst_size: int,
    center_crop: int,
    frame_group_size: int = 1,
    normalize_grouped_frames: bool = True,
    temporal_center: bool = True,
) -> th.Tensor:
    """
    Loads Single-Photon .npy (packed), unpacks, optionally sums every
    `frame_group_size` frames (e.g. 16 -> 64 frames), center-crops RGB,
    takes `burst_size` consecutive frames (centered in time if temporal_center),
    then RAW Bayer [T, 4, H/2, W/2].
    """
    arr = np.load(npy_path, mmap_mode="r")
    # Match datasets/single_photon_dataset.py behavior.
    # Some files may already be unpacked; handle both cases.
    if arr.ndim != 4:
        raise ValueError(f"expected 4D npy, got shape={arr.shape}")
    if arr.shape[2] == 100:
        arr = np.unpackbits(arr[:], axis=2)  # -> [1024, 800, 800, 3]
    elif arr.shape[2] == 800:
        arr = arr[:]  # already unpacked
    else:
        raise ValueError(f"unexpected packed width: arr.shape[2]={arr.shape[2]} (expected 100 or 800)")
    arr = aggregate_photon_frames(arr, frame_group_size, normalize=normalize_grouped_frames)
    t, h, w, c = arr.shape
    assert c == 3, f"expected 3 channels after unpackbits, got {c}"
    if center_crop > h or center_crop > w:
        raise ValueError(f"center_crop={center_crop} exceeds array size {(h, w)}")
    if center_crop % 2 != 0:
        raise ValueError(f"center_crop must be even, got {center_crop}")

    if burst_size > t:
        raise ValueError(f"burst_size={burst_size} > aggregated frames={t}")
    if temporal_center:
        t0 = (t - burst_size) // 2
    else:
        t0 = 0
    frames = arr[t0 : t0 + burst_size]

    r1 = (h - center_crop) // 2
    c1 = (w - center_crop) // 2
    frames = frames[:, r1 : r1 + center_crop, c1 : c1 + center_crop, :]  # [T, crop, crop, 3]

    burst_tchw = th.from_numpy(frames.astype(np.float32)).permute(0, 3, 1, 2)  # [T,3,H,W]
    raw = rgb_to_bayer(burst_tchw)  # [T,4,H/2,W/2]
    return raw


def configure_inference_logger():
    # Keep inference logs on stdout only so running inference does not create
    # timestamped log directories or progress files.
    logger.Logger.CURRENT = logger.Logger(
        dir=None,
        output_formats=[logger.HumanOutputFormat(sys.stdout)],
    )


def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist(args.gpu_id)
    os.makedirs(args.out_dir, exist_ok=True)
    configure_inference_logger()

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion_bsr(
        **args_to_dict(args, model_and_diffusion_defaults_bsr().keys())
    )
    logger.log(f"loading checkpoint: {args.model_path}")
    model.load_state_dict(dist_util.load_state_dict(args.model_path, map_location="cpu"))
    model.to(dist_util.dev())
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    logger.log("loading npy burst...")
    raw = load_raw_burst_from_npy(
        args.npy_path,
        args.burst_size,
        args.image_size,
        frame_group_size=args.frame_group_size,
        normalize_grouped_frames=args.normalize_grouped_frames,
        temporal_center=True,
    )
    raw = raw.unsqueeze(0).to(dist_util.dev())  # [1,T,4,Hraw,Wraw]
    #------------------------------
    # from burstormer.Network import burstormer
    # pre_model = burstormer.load_from_checkpoint(args.burstormer_weight)
    # pre_model.cuda().eval()
    # with th.no_grad():
    #     pre_pred = pre_model(raw)           # [1, 3, H, W], range [0,1]
    #     pre_pred = pre_pred * 2 - 1        # rescale to [-1, 1] for diffusion
    #     # channel swap BGR->RGB if needed (same as sample_synth.py)
    #     pre_pred_rgb = pre_pred.clone()
    #     pre_pred_rgb[:,0,...], pre_pred_rgb[:,2,...] = pre_pred[:,2,...], pre_pred[:,0,...]
    # # ----------------------
    
    # raw shape: [1, T, 4, H/2, W/2]  (Bayer RAW)
    # Reconstruct a simple RGB image from the reference Bayer frame
    # by averaging the two G channels and simple demosaicking

    # ref_bayer = raw[0, -1]  # [4, Hraw, Wraw] — last frame (anchored to GT in your dataset)
    # R  = ref_bayer[0]       # [Hraw, Wraw]
    # G1 = ref_bayer[1]
    # G2 = ref_bayer[2]
    # B  = ref_bayer[3]
    # G  = (G1 + G2) / 2.0

    # # Stack to RGB at half-res, then upsample to full image_size
    # ref_rgb = th.stack([R, G, B], dim=0).unsqueeze(0)  # [1, 3, Hraw, Wraw]
    # pre_pred = th.nn.functional.interpolate(
    #     ref_rgb, size=(args.image_size, args.image_size), mode='bicubic', align_corners=False
    # )  # [1, 3, H, W]

    # # Normalize to [-1, 1] (assuming frame values are already in ~[0,1] after aggregation)
    # pre_pred = (pre_pred.clamp(0.0, 1.0) * 2 - 1).to(dist_util.dev())
    # --------------------------------------------
    logger.log("sampling...")
    # with th.no_grad():
    #     sample = diffusion.p_sample_loop(
    #         model,
    #         (1, 3, args.image_size, args.image_size),
    #         pre_pred,        # ← x'_0 passed as first positional arg
    #         args.start_step,     # ← τ (e.g., 30-100 for sigmoid scheduler)
    #         clip_denoised=True,
    #         model_kwargs=raw,
    #         progress=True,
    #     )
    with th.no_grad():
        sample = diffusion.p_sample_loop(
            model,
            (1, 3, args.image_size, args.image_size),
            clip_denoised=True,
            model_kwargs=raw,
            progress=True,
        )

    sample = ((sample + 1) / 2).clamp(0.0, 1.0)[0]  # [3,H,W]
    img = (sample.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)  # RGB
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    out_path = os.path.join(args.out_dir, args.out_name)
    cv2.imwrite(out_path, img_bgr)
    logger.log(f"wrote {out_path}")


def create_argparser():
    defaults = dict(
        model_path="",
        npy_path="",
        out_dir="./inference_out",
        out_name="pred.png",
        gpu_id=0,
        frame_group_size=1,
        normalize_grouped_frames=True,   
    )
    defaults.update(model_and_diffusion_defaults_bsr())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
