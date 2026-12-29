import sys
import torch

if not torch.cuda.is_available():
    print("STOP: torch.cuda.is_available() is False; is the LAPQC71 driver loaded?")
    sys.exit(1)

# Hard indicator 1: renderer CB0 generic address window (sm_75).
# If the window is not filled this launch hangs, quarantines the context,
# and every later call returns CUDA_ERROR_UNKNOWN (999).
x = torch.zeros(1, dtype=torch.int32, device="cuda")
if x.any().item() is not False:
    print("STOP: zeros(1,int32).any() is not False; renderer/window mismatch")
    sys.exit(1)

# Hard indicator 2: NVRTC jiterator path (runtime compile on sm_75).
# Exercises libnvrtc_nvk + nvrtc_compile worker + official vendor cache.
p = torch.arange(1, 5, device="cuda", dtype=torch.float32).prod().item()
if abs(p - 24.0) > 1e-5:
    print(f"STOP: prod() = {p}, expected 24.0; NVRTC chain broken")
    sys.exit(1)

print("smoke OK: CUDA launches + NVRTC jiterator both live on sm_75")
