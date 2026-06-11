# import os
# import torch
# import numpy as np
# import cv2
# import random
# import glob

# class SinglePhotonDataset(torch.utils.data.Dataset):
#     def __init__(self, root_dir, burst_size=16, crop_sz=80, split='train'):
#         super().__init__()
#         self.root = root_dir
#         self.burst_size = burst_size
#         self.crop_sz = crop_sz
#         self.split = split
        
#         if self.split == 'train':
#             search_pattern = os.path.join(self.root, 'train_*', 'train', '*', '*.npy')
#         elif self.split == 'val' or self.split == 'test':
#             search_pattern = os.path.join(self.root, 'test_*', 'test', '*', '*.npy')
#         else:
#             search_pattern = os.path.join(self.root, '**', '*.npy')
            
#         self.npy_files = sorted(glob.glob(search_pattern))
        
#         if len(self.npy_files) == 0:
#             print(f"Warning: No .npy files found matching the pattern: {search_pattern}")
#         else:
#             print(f"Found {len(self.npy_files)} single-photon samples for {split} split.")

#     def __len__(self):
#         return len(self.npy_files)

#     def _sample_frame_indices(self, total_frames=1024):
#         if self.split == 'train':
#             start_idx = random.randint(0, max(0, total_frames - self.burst_size))
#         else:
#             start_idx = (total_frames - self.burst_size) // 2
#         return range(start_idx, start_idx + self.burst_size)

#     def __getitem__(self, index):
#         npy_path = self.npy_files[index]
        
#         png_path = os.path.splitext(npy_path)[0] + '.png'

#         burst_data_full = np.load(npy_path, mmap_mode='r') 
#         burst_data_full = np.unpackbits(burst_data_full[:], axis=2)

#         max_h, max_w = burst_data_full.shape[1], burst_data_full.shape[2]
#         if self.split == 'train':
#             r1 = random.randint(0, max(0, max_h - self.crop_sz))
#             c1 = random.randint(0, max(0, max_w - self.crop_sz))
#         else:
#             r1 = (max_h - self.crop_sz) // 2
#             c1 = (max_w - self.crop_sz) // 2
            
#         r2, c2 = r1 + self.crop_sz, c1 + self.crop_sz

#         frame_indices = self._sample_frame_indices(burst_data_full.shape[0])
#         burst_crop = burst_data_full[frame_indices, r1:r2, c1:c2, :] 

#         gt_img = cv2.imread(png_path, cv2.IMREAD_COLOR)
#         gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
#         gt_crop = gt_img[r1:r2, c1:c2, :]

#         burst_tensor = torch.from_numpy(burst_crop.astype(np.float32)).permute(0, 3, 1, 2)
#         gt_tensor = torch.from_numpy(gt_crop.astype(np.float32)).permute(2, 0, 1)

#         gt_tensor = gt_tensor / 255.0

#         path_parts = npy_path.split(os.sep)
#         unique_base_name = f"{path_parts[-4]}_{path_parts[-2]}_{os.path.splitext(path_parts[-1])[0]}"

#         return burst_tensor, gt_tensor, unique_base_name

import os
import torch
import numpy as np
import cv2
import random
import glob
import warnings


def aggregate_photon_frames(burst_hwc, frame_group_size, normalize=True):
    """
    burst_hwc: [T, H, W, C] uint8 (e.g. 0/1 after unpackbits).
    Sums each consecutive group of `frame_group_size` frames -> [T', H, W, C] float32.
    If normalize, divides by frame_group_size so values stay in ~[0, 1].
    """
    t, h, w, c = burst_hwc.shape
    g = int(frame_group_size)
    if g < 1:
        raise ValueError("frame_group_size must be >= 1")
    if t % g != 0:
        raise ValueError(f"frame count {t} is not divisible by frame_group_size={g}")
    out = burst_hwc.reshape(t // g, g, h, w, c).sum(axis=1).astype(np.float32)
    if normalize:
        out = (out / float(g)) * 2 - 1
    return out


class SinglePhotonDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root_dir,
        burst_size=8,
        crop_sz=80,
        split="train",
        frame_group_size=1,
        normalize_grouped_frames=True,
    ):
        super().__init__()
        self.root = root_dir
        
        # Ensure burst_size matches the pre-trained model
        self.burst_size = burst_size

        # Sum this many consecutive unpacked frames into one (e.g. 16 -> 1024/16 = 64 frames).
        self.frame_group_size = int(frame_group_size)
        if self.frame_group_size < 1:
            raise ValueError("frame_group_size must be >= 1")
        self.normalize_grouped_frames = bool(normalize_grouped_frames)
        
        # Mosaicking cuts resolution in half. To output crop_sz (e.g., 80x80), 
        # we must extract a crop twice that size (160x160) from the array.
        self.target_crop_sz = crop_sz
        self.rgb_crop_sz = crop_sz * 2 
        
        self.split = split
        
        if self.split == 'train':
            search_pattern = os.path.join(self.root, 'train_*', 'train', '*', '*.npy')
        elif self.split == 'val' or self.split == 'test':
            search_pattern = os.path.join(self.root, 'test_*', 'test', '*', '*.npy')
        else:
            search_pattern = os.path.join(self.root, '**', '*.npy')
            
        self.npy_files = sorted(glob.glob(search_pattern))
        
        if len(self.npy_files) == 0:
            print(f"Warning: No .npy files found matching the pattern: {search_pattern}")
        else:
            print(f"Found {len(self.npy_files)} single-photon samples for {split} split.")
        if self.frame_group_size > 1:
            print(
                f"Temporal pooling: summing {self.frame_group_size} raw frames per input frame "
                f"(normalize={self.normalize_grouped_frames})."
            )
        self._max_retries = 10

    def __len__(self):
        return len(self.npy_files)

    def _aggregate_frames(self, burst_hwc):
        return aggregate_photon_frames(
            burst_hwc,
            self.frame_group_size,
            normalize=self.normalize_grouped_frames,
        )

    # def _sample_frame_indices(self, total_frames):
    #     if self.split == 'train':
    #         start_idx = random.randint(0, max(0, total_frames - self.burst_size))
    #     else:
    #         start_idx = (total_frames - self.burst_size) // 2
    #     return range(start_idx, start_idx + self.burst_size)

    def _sample_frame_indices(self, total_frames):
        # Since the GT corresponds strictly to the final frame of the sequence,
        # we MUST anchor our burst to the end of the video.
        # Random temporal sampling will misalign the burst's viewpoint from the GT.
        
        start_idx = total_frames - self.burst_size
        
        if start_idx < 0:
            raise ValueError(f"total_frames ({total_frames}) is less than burst_size ({self.burst_size})")
            
        return range(start_idx, total_frames)

    def rgb_to_bayer(self, rgb):
        """ Converts [T, 3, H, W] RGB tensor to [T, 4, H/2, W/2] RAW Bayer tensor """
        R  = rgb[:, 0, 0::2, 0::2]
        G1 = rgb[:, 1, 0::2, 1::2]
        G2 = rgb[:, 1, 1::2, 0::2]
        B  = rgb[:, 2, 1::2, 1::2]
        return torch.stack((R, G1, G2, B), dim=1)

    def __getitem__(self, index):
        # Some datasets can contain partially written/truncated npy files.
        # When that happens, numpy memmap raises: "mmap length is greater than file size".
        # For training, we skip such samples and retry another index to avoid crashing.
        last_err = None
        for _ in range(self._max_retries):
            npy_path = self.npy_files[index]
            png_path = os.path.splitext(npy_path)[0] + '.png'
            try:
                burst_data_full = np.load(npy_path, mmap_mode='r')
                burst_data_full = np.unpackbits(burst_data_full[:], axis=2)
                last_err = None
                break
            except (ValueError, OSError) as e:
                last_err = e
                if self.split == "train" and len(self.npy_files) > 1:
                    warnings.warn(f"Skipping unreadable npy: {npy_path} ({e})")
                    index = random.randint(0, len(self.npy_files) - 1)
                    continue
                raise
        if last_err is not None:
            raise last_err

        burst_data_full = self._aggregate_frames(burst_data_full)
        total_frames = burst_data_full.shape[0]

        max_h, max_w = burst_data_full.shape[1], burst_data_full.shape[2]
        
        # Use the larger rgb_crop_sz for bounding boxes
        if self.split == 'train':
            r1 = random.randint(0, max(0, max_h - self.rgb_crop_sz))
            c1 = random.randint(0, max(0, max_w - self.rgb_crop_sz))
        else:
            r1 = (max_h - self.rgb_crop_sz) // 2
            c1 = (max_w - self.rgb_crop_sz) // 2
            
        r2, c2 = r1 + self.rgb_crop_sz, c1 + self.rgb_crop_sz

        frame_indices = self._sample_frame_indices(total_frames)
        burst_crop = burst_data_full[frame_indices, r1:r2, c1:c2, :] 

        gt_img = cv2.imread(png_path, cv2.IMREAD_COLOR)
        gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
        gt_crop = gt_img[r1:r2, c1:c2, :]

        # Input: (T, H, W, C) -> (T, C, H, W)
        burst_tensor = torch.from_numpy(burst_crop.astype(np.float32)).permute(0, 3, 1, 2)
        
        # Convert 3-channel RGB to 4-channel RAW Bayer
        # Shape goes from [Burst, 3, 160, 160] -> [Burst, 4, 80, 80]
        raw_burst = self.rgb_to_bayer(burst_tensor)

        # GT: (H, W, C) -> (C, H, W)
        gt_tensor = torch.from_numpy(gt_crop.astype(np.float32)).permute(2, 0, 1)

        # Scale GT to [-1, 1] for diffusion math
        gt_tensor = (gt_tensor / 255) * 2 - 1

        path_parts = npy_path.split(os.sep)
        unique_base_name = f"{path_parts[-4]}_{path_parts[-2]}_{os.path.splitext(path_parts[-1])[0]}"

        # Create the metadata dictionaries the training loop expects
        meta_info_burst = {'burst_name': unique_base_name}
        meta_info_gt = {'burst_name': unique_base_name}

        # Return exactly 4 items, using the 4-channel raw_burst
        return raw_burst, gt_tensor, meta_info_burst, meta_info_gt