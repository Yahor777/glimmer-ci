# Experiment 4 (VQ+GPTQ). Base: vector quantization vs ternary at the same bit budget, Muse Glimmer 1.5 layer-24 FFN.
# Ternary g256: log2(3)->packed 1.625 (5 trits/byte) + 16/256 scale = 1.6875 bpw.
# VQ: 8-dim vectors, codebook K=8192 (13 bits / 8 weights = 1.625) + 16/256 group scale = 1.6875 bpw.
# Both in the blockwise Hadamard (128) basis. Codebook fit by k-means on group-normalized weight vectors,
# one codebook per matrix (8192*8 fp16 = 128 KiB, negligible). Metric: held-out relative FFN output error.
import sys, math, json, time, numpy as np, torch
sys.path.insert(0, '/home/user/glimmer/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
torch.set_num_threads(4); torch.manual_seed(0)
L, E, F, G, D = 24, 6656, 19968, 256, 8
K = 0
import os
RAW = os.environ.get('RAW_DIR')   # GitHub Actions: tensors fetched by tools/gha/fetch_tensors.py
if not RAW:
    r = GGUFReader('/home/user/glimmer/models/glimmer-q8_0.gguf'); T = {t.name: t for t in r.tensors}
def W(n, s):
    if RAW:
        from gguf import GGMLQuantizationType
        a = np.fromfile(f'{RAW}/blk.{L}.{n}.weight.raw', np.uint8).reshape(s[0], -1)
        return torch.from_numpy(np.ascontiguousarray(dequantize(a, GGMLQuantizationType.Q8_0).reshape(s).astype(np.float32)))
    t = T[f'blk.{L}.{n}.weight']
    return torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type).reshape(s).astype(np.float32)))
Wg, Wu, Wd = W('ffn_gate', (F, E)), W('ffn_up', (F, E)), W('ffn_down', (E, F))
Xt = torch.from_numpy(np.fromfile(os.environ.get('XTEST', '/home/user/glimmer/pilot/test/x_24.f16'), np.float16).astype(np.float32).reshape(-1, E))[:1024]
def hmat(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)
HB = hmat(128)
def rot(w): o, i = w.shape; return (w.reshape(o, i // 128, 128) @ HB).reshape(o, i)
def ffn(wg, wu, wd, X): g = X @ wg.T; return (torch.nn.functional.silu(g) * (X @ wu.T)) @ wd.T
Yt = ffn(Wg, Wu, Wd, Xt)
def err(q): P = ffn(*q, Xt); return float(((P - Yt).norm(dim=1) / Yt.norm(dim=1)).mean())

Xc = torch.from_numpy(np.fromfile(os.environ.get('XTRAIN', '/home/user/glimmer/pilot/train/x_24.f16'), np.float16).astype(np.float32).reshape(-1, E))

# Experiment 9: trellis (QTIP-style bitshift, codebook-free) + block-LDLQ (GPTQ) + Hadamard, layer-24 FFN output error.
# 3 bits per 2 weights = 1.5 bpw, + 16-bit scale per 256 group = 1.5625 bpw (same as VQ K=4096: 44.2%).
# Viterbi over each 256-group of a row jointly; error feedback between 256-column blocks (QTIP style).
import os
LT = int(sys.argv[1]) if len(sys.argv) > 1 else 12
TWO = int(os.environ.get('TWO', '0'))      # 1: also rotate the output dim (two-sided incoherence, QuIP#-style)
LLOYD = int(os.environ.get('LLOYD', '0'))  # n: refine the trellis codebook per matrix with n Lloyd steps
OLS = int(os.environ.get('OLS', '0'))      # 1: per-output-row least-squares scale on calibration activations
BITS, VD = 3, 2
CODES = torch.randn(1 << LT, VD, generator=torch.Generator().manual_seed(LT))  # stand-in for QTIP's hashed Gaussian code
def viterbi(X):
    B, T = X.shape[0], X.shape[1] // VD; S = 1 << LT; P = S >> BITS; C = CODES
    Xv = X.reshape(B, T, VD); back = torch.empty(T, B, P, dtype=torch.uint8); c2 = (C * C).sum(1)
    cost = None
    for k in range(T):
        d = c2[None] - 2 * Xv[:, k] @ C.T
        if k == 0: cost = d; continue
        m, arg = cost.view(B, 1 << BITS, P).min(1); back[k] = arg.to(torch.uint8)
        cost = m.repeat_interleave(1 << BITS, 1) + d
    s = cost.argmin(1); idx = torch.empty(B, T, dtype=torch.long)
    for k in range(T - 1, -1, -1):
        idx[:, k] = s
        if k: p = s >> BITS; s = p + back[k].gather(1, p[:, None])[:, 0].long() * P
    return C[idx].reshape(B, -1)
def quant_block(Wb):
    sc = Wb.pow(2).mean(1, keepdim=True).sqrt() + 1e-12
    Q = torch.cat([viterbi(Wb[i:i+2048] / sc[i:i+2048]) for i in range(0, len(Wb), 2048)])
    s = (Q * Wb).sum(1, keepdim=True) / ((Q * Q).sum(1, keepdim=True) + 1e-12)   # least-squares 16-bit scale
    return Q * s
def tr_gptq(w, X, damp=0.01):
    w = w.clone(); o, i = w.shape
    H = X.T @ X / len(X); H += damp * torch.diag(H).mean() * torch.eye(i)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(w)
    for c1 in range(0, i, G):
        c2_ = c1 + G; Qb = quant_block(w[:, c1:c2_]); Q[:, c1:c2_] = Qb
        E = (w[:, c1:c2_] - Qb) @ torch.linalg.inv(U[c1:c2_, c1:c2_])
        w[:, c2_:] -= E @ U[c1:c2_, c2_:]
        if c1 % (G * 8) == 0: print('  col', c1, f'{time.time()-t0:.0f}s', flush=True)
    return Q
def hidden(wg, wu, X): g = X @ wg.T; return torch.nn.functional.silu(g) * (X @ wu.T)


def rotO(w):  # blockwise Hadamard on the output dim (symmetric, self-inverse)
    o, i = w.shape; return (HB @ w.reshape(o // 128, 128, i)).reshape(o, i)
def fit_codebook(wr, n):
    global CODES
    base = CODES.clone()
    sub = wr[torch.randperm(wr.shape[0], generator=torch.Generator().manual_seed(1))[:1024]]
    sub = sub.reshape(-1, G); sub = sub / (sub.pow(2).mean(1, keepdim=True).sqrt() + 1e-12)
    for it in range(n):
        B, T = sub.shape[0], G // VD; S = 1 << LT; P = S >> BITS; C = CODES
        Xv = sub.reshape(B, T, VD); back = torch.empty(T, B, P, dtype=torch.uint8); c2 = (C * C).sum(1); cost = None
        for k in range(T):
            d = c2[None] - 2 * Xv[:, k] @ C.T
            if k == 0: cost = d; continue
            m, arg = cost.view(B, 1 << BITS, P).min(1); back[k] = arg.to(torch.uint8); cost = m.repeat_interleave(1 << BITS, 1) + d
        st = cost.argmin(1); idx = torch.empty(B, T, dtype=torch.long)
        for k in range(T - 1, -1, -1):
            idx[:, k] = st
            if k: p = st >> BITS; st = p + back[k].gather(1, p[:, None])[:, 0].long() * P
        tgt = Xv.reshape(-1, VD); a = idx.reshape(-1)
        sm = torch.zeros(S, VD).index_add_(0, a, tgt); cnt = torch.bincount(a, minlength=S).float()[:, None]
        CODES = torch.where(cnt > 0, sm / cnt.clamp(min=1), C)
        print(f'  lloyd {it} nmse {float(((CODES[idx].reshape(B,-1)-sub)**2).mean()):.4f}', flush=True)
    return base
def quant(w, X):
    wr = rot(w); wr = rotO(wr) if TWO else wr
    base = fit_codebook(wr, LLOYD) if LLOYD else None
    Q = tr_gptq(wr, X)
    if base is not None:
        global CODES; CODES = base
    Q = rotO(Q) if TWO else Q
    Q = rot(Q)
    if OLS:
        Xs = rot(X)  # X passed is rotated; undo to original basis
        Y, Yq = Xs @ w.T, Xs @ Q.T
        r = (Y * Yq).sum(0) / ((Yq * Yq).sum(0) + 1e-12); Q = Q * r[:, None]
    return Q

t0 = time.time()
Xr = rot(Xc)
qg = quant(Wg, Xr); print('gate done', f'{time.time()-t0:.0f}s', flush=True)
qu = quant(Wu, Xr); print('up done', f'{time.time()-t0:.0f}s', flush=True)
qd = quant(Wd, rot(hidden(qg, qu, Xc)))
tag = f'T{LT}_two{TWO}_lloyd{LLOYD}_ols{OLS}'
res = {'cfg': tag, 'err': err([qg, qu, qd]), 'ref_L12_plain': 0.4141}
print('RESULT', res, f'{time.time()-t0:.0f}s', flush=True)
json.dump(res, open(os.environ.get('OUT_JSON', f'/home/user/glimmer-sparsity-research/experiments/tricks_L24_{tag}.json'), 'w'), indent=1)
