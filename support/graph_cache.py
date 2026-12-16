"""CUDA Graph 合包提交缓存（NVK sm75 栈通用封装）。

动机：逐算子提交的 CPU 开销远大于 kernel 执行时间。对"同一形状被反复调用"的
确定性纯 GPU 子网络（例如扩散模型每步的 WaveNet denoise_fn、MSST 固定窗口
chunk 的模型前向），把一次调用 capture 成 CUDA Graph，之后每次把输入拷进静态
缓冲、一次 graph.replay()。

用法::
    from torch.cuda.graph_cache import CudaGraphWrapper
    model = CudaGraphWrapper(model, name='denoise_fn')
    y = model(x, t, cond=cond)

正确性约束：
- 只把纯确定性、无随机数、无 CPU 同步的子网络放进图里；
- 首次遇到形状先正常跑一遍做预热（cuFFT/cuBLAS 等 workspace/plan 不能在捕获
  中首次创建），第二次调用才手动 capture（跳过 torch.cuda.graph 每次的
  gc.collect()+empty_cache()+全设备同步）；流捕获只记录不执行，capture_end 后
  必须 replay 一次输出才有真实结果；
- 命中缓存时拷输入 → replay → 返回输出 clone（防调用方持有被下次 replay 覆盖
  的缓冲）；
- 任何异常都退回原调用，不影响结果；
- NVK_CUDAGRAPH=0 关闭，NVK_CUDAGRAPH_GCTX=0 回退到 torch.cuda.graph。
"""
import os
import time

import torch

_ENABLED = os.environ.get("NVK_CUDAGRAPH", "1") != "0"
_FAST_CAPTURE = os.environ.get("NVK_CUDAGRAPH_GCTX", "1") != "0"
_capture_stream = None


class CudaGraphWrapper(torch.nn.Module):
    def __init__(self, fn, name="cg"):
        super().__init__()
        self._fn = fn
        self.name = name
        self.cache = {}
        self.failed = set()
        self._warmed = set()
        self.hits = 0
        self.misses = 0
        self.captures = 0
        self.failures = 0
        self.capture_s = 0.0
        self.hit_s = 0.0

    def __call__(self, *args, **kwargs):
        global _capture_stream
        if not _ENABLED or not torch.cuda.is_available():
            return self._fn(*args, **kwargs)
        kw_keys = sorted(kwargs)
        tensors = list(args) + [kwargs[k] for k in kw_keys]
        if not tensors or not all(isinstance(a, torch.Tensor) and a.is_cuda for a in tensors):
            return self._fn(*args, **kwargs)
        key = (len(args), tuple(kw_keys),
               tuple((tuple(a.shape), a.dtype) for a in tensors))
        if key in self.failed:
            return self._fn(*args, **kwargs)
        ent = self.cache.get(key)
        if ent is not None:
            g, static_ins, static_kw, outs, is_seq = ent
            _t0 = time.perf_counter()
            for buf, a in zip(static_ins, args):
                buf.copy_(a)
            for k, buf in zip(kw_keys, static_kw):
                buf.copy_(kwargs[k])
            g.replay()
            res = tuple(o.clone() for o in outs) if is_seq else outs[0].clone()
            self.hit_s += time.perf_counter() - _t0
            self.hits += 1
            return res
        self.misses += 1
        # 首次遇到形状：先正常跑一遍预热（cuFFT plan / cuBLAS workspace 等不能在捕获里首次创建）
        if key not in self._warmed:
            out = self._fn(*args, **kwargs)
            self._warmed.add(key)
            return out
        try:
            if torch.cuda.is_current_stream_capturing():
                return self._fn(*args, **kwargs)
            static_ins = [a.clone() for a in args]
            static_kw = [kwargs[k].clone() for k in kw_keys]
            _tc = time.perf_counter()
            g = torch.cuda.CUDAGraph()
            if _FAST_CAPTURE:
                _s = _capture_stream
                if _s is None:
                    _s = _capture_stream = torch.cuda.Stream()
                _cur = torch.cuda.current_stream()
                _s.wait_stream(_cur)
                with torch.cuda.stream(_s):
                    g.capture_begin()
                    try:
                        cap_out = self._fn(*static_ins, **dict(zip(kw_keys, static_kw)))
                    except BaseException:
                        try:
                            g.capture_end()
                        except Exception:
                            pass
                        raise
                    g.capture_end()
                _cur.wait_stream(_s)
            else:
                with torch.cuda.graph(g):
                    cap_out = self._fn(*static_ins, **dict(zip(kw_keys, static_kw)))
            outs = cap_out if isinstance(cap_out, (tuple, list)) else (cap_out,)
            is_seq = isinstance(cap_out, (tuple, list))
            self.cache[key] = (g, static_ins, static_kw, tuple(outs), is_seq)
            self.capture_s += time.perf_counter() - _tc
            self.captures += 1
            # 流捕获只记录不执行：捕获完重放一次，输出缓冲才有真实结果
            g.replay()
            res = tuple(o.clone() for o in outs) if is_seq else outs[0].clone()
            return res
        except Exception as ex:  # pragma: no cover
            self.failed.add(key)
            self.failures += 1
            if self.failures <= 3:
                print(f"[cg:{self.name}] capture failed, fall back: {type(ex).__name__}: {ex}")
            return self._fn(*args, **kwargs)

    def stats(self):
        return dict(name=self.name, hits=self.hits, misses=self.misses,
                    captures=self.captures, failures=self.failures,
                    cap_s=round(self.capture_s, 3), hit_s=round(self.hit_s, 3))

# ---------------------------------------------------------------------------
# 捕获期无同步 istft
# PyTorch 原生 torch.istft 在 ATen SpectralOps.cpp 里会做
#   at::is_scalar_tensor_true(window_envelop.abs().min().lt(1e-11))
# 这是设备→主机同步读标量，流捕获期间 CUDA 驱动返回
# CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED（MSST MelBandRoformer forward 里
# istft 捕获失败就是它）。捕获期间把 torch.istft 切到逐算子等价但跳过该
# 自检（仅为窗口包络合法性诊断，无任何数值作用）的实现；非捕获期仍走原生。
# 与原生逐位一致（同 _fft_c2r/乘法/unfold_backward/除法内核序列）。
# ---------------------------------------------------------------------------
_torch_istft_orig = torch.istft


def _istft_capture_safe(spec, n_fft, hop_length=None, win_length=None, window=None,
                        center=True, normalized=False, onesided=None, length=None,
                        return_complex=False):
    if return_complex or spec.dim() not in (2, 3):
        return _torch_istft_orig(spec, n_fft, hop_length, win_length, window, center,
                                 normalized, onesided, length, return_complex)
    import torch as _t
    hop_length = n_fft >> 2 if hop_length is None else hop_length
    win_length = n_fft if win_length is None else win_length
    input_dim = spec.dim() + 1  # 原生在 view_as_real 之后数维度
    n_frames = spec.size(-2)
    fft_size = spec.size(-3)
    expected = n_fft + hop_length * (n_frames - 1)
    if onesided is None:
        onesided = fft_size != n_fft
    input = _t.view_as_real(spec.resolve_conj())
    if input_dim == 3:
        input = input.unsqueeze(0)
    input = _t.view_as_complex(input.transpose(1, 2))
    if window is None:
        window = _t.ones(win_length, device=spec.device, dtype=spec.real.dtype)
    elif win_length != n_fft:
        left = (n_fft - win_length) // 2
        window = _t.nn.functional.pad(window, (left, n_fft - win_length - left))
    if not onesided:
        input = input[..., : n_fft // 2 + 1]
    norm = 'ortho' if normalized else 'backward'
    input = _t.fft.irfft(input, n=n_fft, dim=-1, norm=norm)
    y_tmp = input * window.view(1, 1, n_fft)
    y = _t.ops.aten.unfold_backward(y_tmp, [y_tmp.size(0), expected], 1, n_fft, hop_length)
    wentmp = window.pow(2).expand(1, y_tmp.size(1), n_fft)
    wen = _t.ops.aten.unfold_backward(wentmp, [1, expected], 1, n_fft, hop_length)
    start = n_fft // 2 if center else 0
    if length is not None:
        end = start + length
    elif center:
        end = -(n_fft // 2)
    else:
        end = expected
    y = y[:, start:end] / wen[:, start:end]
    if input_dim == 3:
        y = y.squeeze(0)
    if end > expected:
        y = _t.nn.functional.pad(y, (0, end - expected), mode='constant', value=0)
    return y


def _istft_dispatch(*args, **kwargs):
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return _istft_capture_safe(*args, **kwargs)
    except Exception:
        pass
    return _torch_istft_orig(*args, **kwargs)


if getattr(torch.istft, '__name__', '') != '_istft_dispatch':
    torch.istft = _istft_dispatch
