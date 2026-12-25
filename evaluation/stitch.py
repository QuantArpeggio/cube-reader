"""Join the followed steps into one surface, sample a layer stack on it, and read it with full-size tiles."""
import sys, numpy as np, torch
from pathlib import Path
from scipy.ndimage import map_coordinates
import follow as f, cube_ink as ci
def surface(T, rows, cols):
    S, N = f.STEP, 2*f.H; h, w = 2*rows*S+N, 2*cols*S+N
    A = np.zeros((h, w, 3)); K = A.copy(); Q = np.zeros((h, w)); W = np.zeros((h, w)); g = np.hanning(N+2)[1:-1]; g = g[:, None]*g+1e-6
    for (r, c), t in T.items():
        s = np.s_[(r+rows)*S:(r+rows)*S+N, (c+cols)*S:(c+cols)*S+N]; A[s] += t["p"]*g[..., None]; K[s] += t["k"]*g[..., None]; W[s] += g
    P = A/np.maximum(W, 1e-9)[..., None]; K /= np.linalg.norm(K, axis=-1, keepdims=True)+1e-9
    for (r, c), t in T.items():
        s = np.s_[(r+rows)*S:(r+rows)*S+N, (c+cols)*S:(c+cols)*S+N]; Q[s] += g*(((t["p"]-P[s])*K[s]).sum(-1))**2
    return P, K, W > 1e-3, np.sqrt(Q/np.maximum(W, 1e-9))      # last: how far the overlapping steps disagree, in voxels
def stack(V, P, K, ok, half=12):
    d = np.arange(-half, half+1); out = np.zeros((len(d),)+P.shape[:2], np.float32); B = 64
    for y in range(0, P.shape[0], B):
        for x in range(0, P.shape[1], B):
            s = np.s_[y:y+B, x:x+B]
            if not ok[s].any(): continue
            q = P[s][None]+d[:, None, None, None]*K[s][None]; m = q[:, ok[s]]; lo = np.floor(m.min((0, 1))).astype(int)-1; n = int(np.ceil(m.max((0, 1))-lo).max())+2
            if n > 420: continue
            v = V.read(lo, n); out[(slice(None),)+s] = map_coordinates(v.astype(np.float32), np.moveaxis(q-lo, -1, 0), order=1)*ok[s]
    return out
@torch.inference_mode()
def read_old(models, st, dev, tile=384, stride=192):
    """Reader V3 / V4: 17 layers. Returns one map per model."""
    c = st.shape[0]//2; s = st[c-8:c+9]; h, w = s.shape[1:]; ph, pw = max(0, tile-h), max(0, tile-w); s = np.pad(s, ((0, 0), (0, ph), (0, pw)), mode="reflect")
    H, W = s.shape[1:]; at = lambda n: sorted(set(list(range(0, n-tile+1, stride))+[n-tile])); g = np.hanning(tile+2)[1:-1]; g = (g[:, None]*g).astype(np.float32)+1e-4
    O = np.zeros((len(models), H, W), np.float32); Z = np.zeros((H, W), np.float32)
    for y in at(H):
        for x in at(W):
            t = s[:, y:y+tile, x:x+tile]
            if (t > 0).mean() < .05: continue
            i = ci.norm_batch(torch.from_numpy(t[None]).to(dev))[:, None]
            for j, m in enumerate(models):
                with torch.autocast(dev, torch.float16, enabled=dev != "cpu"): r = m(i)
                r = r["ink"] if isinstance(r, dict) else r; r = r[0] if isinstance(r, (list, tuple)) else r; O[j, y:y+tile, x:x+tile] += r.float().sigmoid()[0, 0].cpu().numpy()*g
            Z[y:y+tile, x:x+tile] += g
    return (O/np.maximum(Z, 1e-6))[:, :h, :w]
