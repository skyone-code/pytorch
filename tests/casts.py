import torch
fails = []
def check(name, got, want):
    good = got == want
    print(f"{name}: {got} expect {want}", "PASS" if good else "FAIL")
    if not good: fails.append(name)
i32 = torch.arange(0, 64, dtype=torch.int32, device="cuda")
check("i32->i64 sum", int(i32.to(torch.int64).sum().item()), int(i32.sum().item()))
check("i32->f32 sum", float(i32.to(torch.float32).sum().item()), float(i32.sum().item()))
check("i32->f64 sum", float(i32.to(torch.float64).sum().item()), float(i32.sum().item()))
check("cumsum i32", int(i32.cumsum(0)[-1].item()), int(i32.sum().item()))
f32 = torch.arange(0, 64, dtype=torch.float32, device="cuda") * 1.5
check("f32->i64 sum", int(f32.to(torch.int64).sum().item()), 3008)
check("f32->i32 sum", int(f32.to(torch.int32).sum().item()), 3008)
w64 = i32.to(torch.int64)
check("i32+i64 bcast", int((i32 + w64).sum().item()), int((i32 * 2).sum().item()))
bb = torch.tensor([True, False, True, True] * 16, device="cuda")
check("bool any", bool(bb.any().item()), True)
check("bool cast sum", int(bb.to(torch.int32).sum().item()), 48)
nz = torch.zeros(64, dtype=torch.int32, device="cuda"); nz[10] = 5
check("any nonzero", bool(nz.any().item()), True)
check("i32->bool sum", int(nz.to(torch.bool).to(torch.int32).sum().item()), 1)
print("RESULT", f"{11 - len(fails)}/11 PASS" if not fails else "FAIL")
