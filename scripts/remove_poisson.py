import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from pathlib import Path

def anscombe_denoise(avg_frame):
    photon_estimate = avg_frame * 10.0
    stabilized = 2.0 * np.sqrt(photon_estimate + 3.0 / 8.0)
    denoised_stabilized = gaussian_filter(stabilized, sigma=1.0)
    denoised = (denoised_stabilized / 2.0) ** 2 - 3.0 / 8.0
    denoised = np.clip(denoised / 10.0, 0, 1)
    return denoised

def process_directory(input_dir, output_dir):
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    image_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
    image_files = [
        f for f in input_path.rglob("*")
        if f.suffix.lower() in image_extensions
    ]

    print(f"Found {len(image_files)} images in {input_dir}")

    for img_file in image_files:
        relative_path = img_file.relative_to(input_path)
        out_file = output_path / relative_path
        out_file.parent.mkdir(parents=True, exist_ok=True)

        # Load as RGB, process each channel independently
        img = np.array(Image.open(img_file).convert("RGB"), dtype=np.float32) / 255.0

        denoised_channels = []
        for c in range(3):
            denoised_channels.append(anscombe_denoise(img[:, :, c]))
        denoised = np.stack(denoised_channels, axis=-1)

        out_img = Image.fromarray((denoised * 255).astype(np.uint8))
        out_img.save(out_file)
        print(f"Processed: {relative_path}")

    print(f"\nDone. Outputs saved to: {output_dir}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python solution.py <input_dir> <output_dir>")
        sys.exit(1)

    process_directory(sys.argv[1], sys.argv[2])