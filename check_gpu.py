import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    memory = torch.cuda.get_device_properties(0).total_memory

    print("VRAM:", round(memory / 1024**3, 2), "GB")