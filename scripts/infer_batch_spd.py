import argparse
import os
import glob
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
    temporal_center: bool = False, # Defaulted to False based on your moving camera setup
) -> th.Tensor:
    arr = np.load(npy_path, mmap_mode="r")
    
    if arr.ndim != 4:
        raise ValueError(f"expected 4D npy, got shape={arr.shape}")
    if arr.shape[2] == 100:
        arr = np.unpackbits(arr[:], axis=2)
    elif arr.shape[2] == 800:
        arr = arr[:]
    else:
        raise ValueError(f"unexpected packed width: arr.shape[2]={arr.shape[2]}")
        
    arr = aggregate_photon_frames(arr, frame_group_size, normalize=normalize_grouped_frames)
    t, h, w, c = arr.shape
    assert c == 3, f"expected 3 channels after unpackbits, got {c}"
    
    if center_crop > h or center_crop > w:
        raise ValueError(f"center_crop={center_crop} exceeds array size {(h, w)}")
    if center_crop % 2 != 0:
        raise ValueError(f"center_crop must be even, got {center_crop}")
    if burst_size > t:
        raise ValueError(f"burst_size={burst_size} > aggregated frames={t}")
        
    # --- FIXED TEMPORAL LOGIC ---
    if temporal_center:
        t0 = (t - burst_size) // 2
    else:
        t0 = t - burst_size # Anchors to the end of the sequence
        
    frames = arr[t0 : t0 + burst_size]

    r1 = (h - center_crop) // 2
    c1 = (w - center_crop) // 2
    frames = frames[:, r1 : r1 + center_crop, c1 : c1 + center_crop, :] 

    burst_tchw = th.from_numpy(frames.astype(np.float32)).permute(0, 3, 1, 2)
    raw = rgb_to_bayer(burst_tchw)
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

    # 1. LOAD MODEL ONCE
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

    # 2. FIND ALL NPY FILES
    logger.log(f"Searching for .npy files in {args.input_dir}...")
    npy_files = sorted(glob.glob(os.path.join(args.input_dir, "**", "*.npy"), recursive=True))
    logger.log(f"Found {len(npy_files)} files.")

    # 3. LOOP THROUGH FILES
    for npy_path in npy_files:
        try:
            logger.log(f"Processing: {npy_path}")
            
            raw = load_raw_burst_from_npy(
                npy_path,
                args.burst_size,
                args.image_size,
                frame_group_size=args.frame_group_size,
                normalize_grouped_frames=args.normalize_grouped_frames,
                temporal_center=args.temporal_center,
            )
            raw = raw.unsqueeze(0).to(dist_util.dev()) 

            # Turn off progress=True to avoid console spam for thousands of files
            with th.no_grad():
                sample = diffusion.p_sample_loop(
                    model,
                    (1, 3, args.image_size, args.image_size),
                    clip_denoised=True,
                    model_kwargs=raw,
                    progress=False, 
                )

            sample = ((sample + 1) / 2).clamp(0.0, 1.0)[0] 
            img = (sample.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8) 
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            # Generate dynamic output name: parentfolder_filename.png
            parent_dir = os.path.basename(os.path.dirname(npy_path))
            base_name = os.path.splitext(os.path.basename(npy_path))[0]
            out_name = f"{parent_dir}_{base_name}.png"
            
            out_path = os.path.join(args.out_dir, out_name)
            cv2.imwrite(out_path, img_bgr)
            logger.log(f"Wrote {out_path}")
            
        except Exception as e:
            logger.log(f"Failed on {npy_path}: {e}")

def create_argparser():
    defaults = dict(
        model_path="",
        input_dir="", # <-- Changed from npy_path
        out_dir="./inference_out",
        gpu_id=0,
        frame_group_size=1,
        normalize_grouped_frames=True,
        temporal_center=False, # Added parameter
    )
    defaults.update(model_and_diffusion_defaults_bsr())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    
    # We need to explicitly handle booleans in argparse nicely if passed from terminal
    parser.add_argument('--temporal_center_flag', type=bool, default=False)
    
    return parser

if __name__ == "__main__":
    main()
