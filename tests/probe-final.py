#!/usr/bin/env python3
"""PyTorch-on-NVK 收尾全量回归（2026-12-13）"""

import sys, time
import torch

ok = True

def check(name, cond, extra=""):
    global ok
    status = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"[{status}] {name} {extra}")

print("torch", torch.__version__)
print("cuda avail", torch.cuda.is_available())
d = torch.device("cuda")
print("dev", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0),
      "%.2f GB" % (torch.cuda.get_device_properties(0).total_memory / 2**30))

# 1. elementwise
a = torch.randn(4096, 4096, device=d)
b = torch.randn(4096, 4096, device=d)
r = (a + b) * 0.5 - a.relu()
ref = ((a.cpu() + b.cpu()) * 0.5 - a.cpu().relu())
check("elementwise", torch.allclose(r.cpu(), ref, atol=1e-5),
      "maxdiff=%.3e" % (r.cpu() - ref).abs().max())

# 2. cuBLAS fp32 gemm
A = torch.randn(1024, 1024, device=d)
B = torch.randn(1024, 1024, device=d)
C = A @ B
refC = A.cpu() @ B.cpu()
rel = ((C.cpu() - refC).norm() / refC.norm()).item()
check("cublas fp32 gemm", rel < 1e-4, "rel=%.3e" % rel)

# 3. fp16 gemm (allow tf32/accum)
Ah = (torch.randn(1024, 1024, device=d) * 0.1).half()
Bh = (torch.randn(1024, 1024, device=d) * 0.1).half()
Ch = Ah @ Bh
refH = (Ah.cpu().float() @ Bh.cpu().float())
relH = ((Ch.cpu().float() - refH).norm() / refH.norm()).item()
check("cublas fp16 gemm", relH < 1e-2, "rel=%.3e" % relH)

# 4. cuDNN conv2d
x = torch.randn(2, 3, 64, 64, device=d)
w = torch.randn(16, 3, 3, 3, device=d)
conv = torch.nn.Conv2d(3, 16, 3, padding=1).to(d)
with torch.no_grad():
    conv.weight.copy_(w)
    conv.bias.zero_()
    y = conv(x)
    yref = torch.nn.functional.conv2d(x.cpu(), w.cpu(), padding=1)
relv = ((y.cpu() - yref).norm() / yref.norm()).item()
check("cudnn conv2d", relv < 1e-4, "rel=%.3e" % relv)

# 5. autograd vs CPU 逐位同值
torch.manual_seed(0)
lin = torch.nn.Linear(64, 32)
lin_cpu = torch.nn.Linear(64, 32)
lin_cpu.load_state_dict(lin.state_dict())
lin_c = lin.cuda()
inp = torch.randn(8, 64)
inp_c = inp.cuda()
o = lin_c(inp_c).sum()
o.backward()
oc = lin_cpu(inp).sum()
oc.backward()
gd = (lin_c.weight.grad.cpu() - lin_cpu.weight.grad).abs().max().item()
check("autograd grad vs cpu", gd < 1e-6, "maxdiff=%.3e" % gd)

# 6. 训练 10 步 loss 下降
net = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(),
                          torch.nn.Linear(128, 1)).cuda()
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
xs = torch.randn(256, 32, device=d)
ys = (xs.sum(1, keepdim=True) * 0.5 + 0.1)
losses = []
t0 = time.time()
for _ in range(10):
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(net(xs), ys)
    loss.backward()
    opt.step()
    losses.append(loss.item())
dt = time.time() - t0
check("train 10 steps", losses[-1] < losses[0] * 0.9,
      "%.3f -> %.3f (%.2fs)" % (losses[0], losses[-1], dt))

# 7. 显存回收
torch.cuda.empty_cache()
used = torch.cuda.memory_allocated() / 2**20
check("mem released", used < 100, "allocated=%.1f MB" % used)

print("\n结果:", "全部通过" if ok else "有失败项")
sys.exit(0 if ok else 1)
