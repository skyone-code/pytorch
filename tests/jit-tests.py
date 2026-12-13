import torch
fails = []
def t(name, fn, want):
    try:
        got = fn()
        ok = torch.allclose(torch.as_tensor(got).cpu(), torch.as_tensor(want).cpu(), atol=1e-5) if torch.is_tensor(want) or not torch.is_tensor(got) else False
        if not ok and torch.is_tensor(got):
            ok = torch.allclose(got.cpu().float(), torch.as_tensor(want).float(), atol=1e-4)
        print(f"{name}: {'PASS' if ok else 'FAIL'} got={got if not torch.is_tensor(got) else got.cpu().tolist()[:4]}")
        if not ok: fails.append(name)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__}: {str(e)[:120]}")
        fails.append(name)

a = torch.arange(1.0, 5.0, device="cuda")
t("prod", lambda: a.prod().item(), 24.0)
b = torch.arange(1.0, 9.0, device="cuda")
t("prod f64", lambda: b.double().prod().item(), 40320.0)
m = torch.tensor([[2.0, 1.0], [1.0, 3.0]], device="cuda")
t("slogdet", lambda: torch.linalg.slogdet(m)[0].item(), torch.log(torch.det(torch.tensor([[2.0,1.0],[1.0,3.0]]))).item())
t("det", lambda: torch.det(m).item(), 5.0)
x = torch.randn(64, device="cuda")
t("neg", lambda: (-x).sum().item(), (-x.cpu()).sum().item())
t("exp via jit", lambda: x.exp().sum().item(), x.cpu().exp().sum().item())
print("RESULT", f"{6-len(fails)}/6 PASS" if not fails else "FAIL")
