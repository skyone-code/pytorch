"""单个 linalg 用例（独立进程运行，避免一次失败污染后续）。"""
import sys
import torch

case = sys.argv[1]
d = torch.device("cuda")
torch.manual_seed(7)
ok = True
notes = []

def done():
    print(("PASS " if ok else "FAIL ") + case + ("  " + "; ".join(notes) if notes else ""), flush=True)
    sys.exit(0 if ok else 1)

def fail(msg):
    global ok
    ok = False
    notes.append(msg)

# ---------------- SVD ----------------
if case.startswith("svd_gesv"):
    parts = case.split("_")           # svd_gesvd_8x8_S
    drv = parts[1]
    m, n = (int(v) for v in parts[2].split("x"))
    job = parts[3]
    A = torch.randn(m, n, device=d)
    Acpu = A.cpu().clone()
    torch.cuda.synchronize()
    U, S, Vh = torch.linalg.svd(A, full_matrices=(job == "A"), driver=drv)
    torch.cuda.synchronize()
    s_ref = torch.linalg.svdvals(Acpu)[: S.numel()]
    s_err = (S.cpu() - s_ref).abs().max().item()
    k = S.numel()
    rec = (U[:, :k] * S.unsqueeze(-2)) @ Vh[:k, :]
    r_err = (rec.cpu() - Acpu).abs().max().item()
    notes.append(f"|ds|={s_err:.2e} |dA|={r_err:.2e}")
    if not (s_err < 1e-4 and r_err < 1e-4):
        fail("数值偏差超限")
    done()

elif case == "svd_batched":
    B = torch.randn(4, 9, 9, device=d)
    Bcpu = B.cpu().clone()
    torch.cuda.synchronize()
    U, S, Vh = torch.linalg.svd(B)
    torch.cuda.synchronize()
    rec = (U * S.unsqueeze(-2)) @ Vh
    err = (rec.cpu() - Bcpu).abs().max().item()
    notes.append(f"|dA|={err:.2e}")
    if err >= 1e-4:
        fail("批量重构偏差")
    done()

elif case == "svd_autograd":
    # SVD 反向（= gesvdj 的梯度路径，多个 reduce）
    A = torch.randn(10, 10, device=d, requires_grad=True)
    torch.cuda.synchronize()
    U, S, Vh = torch.linalg.svd(A)
    loss = (S ** 2).sum()
    loss.backward()
    torch.cuda.synchronize()
    g = A.grad
    notes.append(f"grad_norm={g.norm().item():.4f} finite={bool(torch.isfinite(g).all())}")
    if not torch.isfinite(g).all() or g.norm().item() == 0:
        fail("梯度异常")
    done()

# ---------------- 其他 linalg ----------------
else:
    A = torch.randn(12, 12, device=d)
    spd = (A @ A.t() + 12 * torch.eye(12, device=d)).contiguous()
    Acpu, spdcpu = A.cpu(), spd.cpu()
    torch.cuda.synchronize()

    if case == "cholesky":
        L = torch.linalg.cholesky(spd); torch.cuda.synchronize()
        err = (spd.cpu() - L.cpu() @ L.cpu().t()).abs().max().item()
        notes.append(f"|dP|={err:.2e}")
        if err >= 1e-4: fail("重构偏差")
    elif case == "cholesky_singular":
        bad = torch.zeros(4, 4, device=d)
        try:
            torch.linalg.cholesky(bad); torch.cuda.synchronize()
            fail("奇异矩阵未报错")
        except RuntimeError as e:
            msg = str(e)
            if "positive-definite" not in msg:
                fail("报错文案异常: " + msg.splitlines()[0][:60])
            else:
                notes.append("正确报出非正定")
    elif case == "qr":
        Q, R = torch.linalg.qr(A); torch.cuda.synchronize()
        r_err = (Q.cpu() @ R.cpu() - Acpu).abs().max().item()
        o_err = (Q.cpu().t() @ Q.cpu() - torch.eye(12)).abs().max().item()
        notes.append(f"|dA|={r_err:.2e} |QtQ-I|={o_err:.2e}")
        if r_err >= 1e-4 or o_err >= 1e-4: fail("QR 重构/正交性偏差")
    elif case == "lu":
        LU, piv = torch.linalg.lu_factor(A); torch.cuda.synchronize()
        P, L, U_ = torch.linalg.lu(A.cpu())
        err = (P @ L @ U_ - Acpu).abs().max().item()
        notes.append(f"|dA|={err:.2e}")
        if err >= 1e-4: fail("LU 重构偏差")
    elif case == "inv":
        I = torch.linalg.inv(spd); torch.cuda.synchronize()
        err = (spd.cpu() @ I.cpu() - torch.eye(12)).abs().max().item()
        notes.append(f"|P*P^-1-I|={err:.2e}")
        if err >= 1e-4: fail("逆矩阵偏差")
    elif case == "solve":
        b = torch.randn(12, 3, device=d)
        x = torch.linalg.solve(spd, b); torch.cuda.synchronize()
        err = (spd.cpu() @ x.cpu() - b.cpu()).abs().max().item()
        notes.append(f"|Px-b|={err:.2e}")
        if err >= 1e-4: fail("解偏差")
    elif case == "eigh":
        w, Q = torch.linalg.eigh(spd); torch.cuda.synchronize()
        w_ref = torch.linalg.eigvalsh(spdcpu)
        w_err = (w.cpu() - w_ref).abs().max().item()
        rec = Q.cpu() @ torch.diag(w.cpu()) @ Q.cpu().t()
        r_err = (rec - spdcpu).abs().max().item()
        o_err = (Q.cpu().t() @ Q.cpu() - torch.eye(12)).abs().max().item()
        notes.append(f"|dw|={w_err:.2e} |dA|={r_err:.2e} |QtQ-I|={o_err:.2e}")
        if max(w_err, r_err, o_err) >= 1e-4: fail("eigh 偏差")
    elif case == "eigvalsh":
        w = torch.linalg.eigvalsh(spd); torch.cuda.synchronize()
        err = (w.cpu() - torch.linalg.eigvalsh(spdcpu)).abs().max().item()
        notes.append(f"|dw|={err:.2e}")
        if err >= 1e-4: fail("特征值偏差")
    elif case == "slogdet":
        sign, logabs = torch.linalg.slogdet(spd); torch.cuda.synchronize()
        s_ref, l_ref = torch.linalg.slogdet(spdcpu)
        notes.append(f"sign={sign.item():.1f} dlog={abs(logabs.item()-l_ref.item()):.2e}")
        if abs(sign.item() - s_ref.item()) > 1e-5 or abs(logabs.item() - l_ref.item()) > 1e-4:
            fail("slogdet 偏差")
    elif case == "pinv":
        P = torch.linalg.pinv(A); torch.cuda.synchronize()
        err = (P.cpu() - torch.linalg.pinv(Acpu)).abs().max().item()
        notes.append(f"|d|={err:.2e}")
        if err >= 1e-3: fail("pinv 偏差")
    elif case == "svdvals":
        s = torch.linalg.svdvals(A); torch.cuda.synchronize()
        err = (s.cpu() - torch.linalg.svdvals(Acpu)).abs().max().item()
        notes.append(f"|ds|={err:.2e}")
        if err >= 1e-4: fail("svdvals 偏差")
    else:
        fail("未知用例")
    done()
