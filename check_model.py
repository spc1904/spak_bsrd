import torch

data = torch.load("Trained_models/synth/BSRD_synth.pt", map_location="cpu")
for name, param in data.items():
    print(name, param.shape)


total_params = sum(p.numel() for p in data.values())

# assume float32
size_bytes = total_params * 4
size_mb = size_bytes / (1024**2)

print("Total params:", total_params)
print("Approx size (MB):", size_mb)