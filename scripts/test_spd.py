import argparse
import os
import numpy as np
import torch as th
import torch.distributed as dist
import cv2
import csv

from guided_diffusion import dist_util, logger
from guided_diffusion.script_util import (
    model_and_diffusion_defaults_bsr,
    create_model_and_diffusion_bsr_prepred,
    add_dict_to_argparser,
    args_to_dict,
)

from pytorch_lightning import seed_everything
seed_everything(13)

from bip.Network import BIPNet
from burstormer.Network import burstormer
from datasets.single_photon_dataset import SinglePhotonDataset
from torch.utils.data.dataloader import DataLoader

from utils.metrics import PSNR, SSIM, LPIPS

def save_npz(all_images, name, pre_model):
    arr = np.array(all_images)
    if dist.get_rank() == 0:
        shape_str = "x".join([str(x) for x in arr.shape])
        out_path = os.path.join(logger.get_dir(), f"samples_{shape_str}_{name}_{pre_model}.npz")
        logger.log(f"saving to {out_path}")
        np.savez(out_path, arr)


def write_scores_to_csv(out_path, start_step, pre_model, scores):
    header = ['pre-model', 'start step'] + list(scores.keys())
    mode = 'w' if not os.path.isfile(out_path) else 'a'
    with open(out_path, mode, newline='') as f:
        writer = csv.writer(f)
        if mode == 'w':
            writer.writerow(header)
        writer.writerow([pre_model] + [start_step] + [i[0] for i in scores.values()])


def compute_score(all_images_gt_raw, all_images_pred_raw, start_step, pre_model):
    metrics = ('psnr', 'ssim', 'lpips')
    device = 'cpu'
    boundary_ignore = 40
    metrics_all = {}
    scores = {}
    for m in metrics:
        if m == 'psnr':
            loss_fn = PSNR(boundary_ignore=boundary_ignore)
        elif m == 'ssim':
            loss_fn = SSIM(boundary_ignore=boundary_ignore, use_for_loss=False)
        elif m == 'lpips':
            loss_fn = LPIPS(boundary_ignore=boundary_ignore)
            loss_fn.to(device)
        else:
            raise ValueError(f"Unknown metric: {m}")
        metrics_all[m] = loss_fn
        scores[m] = []

    scores = {k: [] for k, v in scores.items()}
    all_images_gt_raw = th.cat(all_images_gt_raw)
    all_images_pred_raw = th.cat(all_images_pred_raw)

    for m, m_fn in metrics_all.items():
        metric_value = m_fn(all_images_pred_raw, all_images_gt_raw).cpu().item()
        scores[m].append(metric_value)
        logger.log(f"{m} is {metric_value}")

    out_path = os.path.join(logger.get_dir(), f"score.csv")
    write_scores_to_csv(out_path, start_step, pre_model, scores)


def main():
    args = create_argparser().parse_args()
    pre_model_list = [i for i in args.pre_model_list.split(",")]
    start_step_list = [int(i) for i in args.start_step_list.split(",")]
    dist_util.setup_dist(int(args.gpu_id))
    logger.configure(args.output_path)

    seed = 42
    th.manual_seed(seed)
    th.cuda.manual_seed(seed)
    th.backends.cudnn.deterministic = True
    th.use_deterministic_algorithms = True

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion_bsr_prepred(
        **args_to_dict(args, model_and_diffusion_defaults_bsr().keys())
    )
    logger.log("load model:"+args.model_path)
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )
    model.to(dist_util.dev())
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    dataset = SinglePhotonDataset(args.input_path, burst_size=args.burst_size, crop_sz=args.image_size, split=args.dataset)
    data_loader = DataLoader(dataset, batch_size=args.batch_size)

    for pre_model_name in pre_model_list:

        logger.log("creating",pre_model_name)
        
        if pre_model_name == "BIPNet":
            pre_model = BIPNet()
            checkpoint = th.load(args.bip_weight, map_location='cpu')
        elif pre_model_name == "Burstormer":
            pre_model = burstormer()
            checkpoint = th.load(args.burstormer_weight, map_location='cpu')

        if "model_state_dict" in checkpoint:
            pre_model.load_state_dict(checkpoint["model_state_dict"])
        elif "state_dict" in checkpoint:
            pre_model.load_state_dict(checkpoint["state_dict"])
        elif "params" in checkpoint:
            pre_model.load_state_dict(checkpoint["params"])
        else:
            pre_model.load_state_dict(checkpoint)
            
        pre_model.cuda()

        logger.log("sampling...")
        for start_step in start_step_list:
            logger.log("#"*10,"start_step=",start_step,"#"*10)
            all_images_gt = []
            all_images_pred = []
            all_images_gt_raw = []
            all_images_pred_raw = []
            
            for d in data_loader:
                burst, gt, file_name = d
                burst_name = file_name[0]

                print("Processing Burst:::: ", burst_name)

                burst = burst.to("cuda")

                if len(burst.shape) == 5 and burst.shape[2] == 3:
                    r = burst[:, :, 0:1, :, :]
                    g = burst[:, :, 1:2, :, :]
                    b = burst[:, :, 2:3, :, :]
                    burst = th.cat([r, g, g, b], dim=2)
                elif len(burst.shape) == 4 and burst.shape[1] == 3:
                    r = burst[:, 0:1, :, :]
                    g = burst[:, 1:2, :, :]
                    b = burst[:, 2:3, :, :]
                    burst = th.cat([r, g, g, b], dim=1)

                with th.no_grad():
                    pre_pred_ = pre_model(burst)

                gt = gt.clamp(0.0, 1.0)
                pre_pred_ = pre_pred_.clamp(0.0, 1.0)
                pre_pred_ = pre_pred_ * 2 - 1
                pre_pred = pre_pred_.clone().detach()
                pre_pred[:,0,...], pre_pred[:,2,...] = pre_pred_[:,2,...], pre_pred_[:,0,...]

                sample_fn = (
                    diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
                )
                sample = sample_fn(
                    model,
                    (args.batch_size, 3, args.image_size, args.image_size),
                    pre_pred,
                    start_step,
                    clip_denoised=args.clip_denoised,
                    model_kwargs=burst[:, 0:args.burst_size, ...],
                )

                sample = ((sample + 1) / 2).clamp(0.0, 1.0)
                sample_bgr = sample.clone().detach()
                gt_bgr = gt.clone().detach()

                # rgb -> bgr
                sample_bgr[:,0,...], sample_bgr[:,2,...] = sample[:,2,...], sample[:,0,...]

                all_images_gt_raw.append(gt_bgr.to("cpu"))
                all_images_pred_raw.append(sample_bgr.to("cpu"))

                # Save predictions as png
                for b in range(args.batch_size):
                    # Direct tensor-to-image conversion for SPD
                    pred_out = (sample_bgr[b].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                    all_images_pred.append(pred_out)

                    if args.save_png:
                        cv2.imwrite('{}/{}_pred_{}_diffusion_{}.png'.format(logger.get_dir(), burst_name, pre_model_name, start_step), pred_out)
                        
            compute_score(all_images_gt_raw, all_images_pred_raw, start_step, pre_model_name)
            save_npz(all_images_pred, start_step, pre_model_name)

            dist.barrier()


def create_argparser():
    defaults = dict(
        clip_denoised=True,
        batch_size=1,
        use_ddim=False,
        model_path="",
        input_path="",
        output_path="",
        gpu_id=0,
        crop_size=256,
        burst_size=8, 
        dataset="val",
        save_png=True,
        bip_weight='./Trained_models/synth/BIPNet.ckpt',
        burstormer_weight="./Trained_models/synth/Burstormer.ckpt",
        start_step_list="60",
        pre_model_list = "Burstormer" 
    )
    defaults.update(model_and_diffusion_defaults_bsr())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser

if __name__ == "__main__":
    main()