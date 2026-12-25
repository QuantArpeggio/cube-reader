"""Pick a point in a scroll scan. Get the ink around it laid out flat, and the papyrus surface as a mesh.

  python peek.py --volume <level-0 zarr, URL or folder> --centre centre.npy --at Z Y X --out ink.png [--mesh out.tifxyz]

No mesh is needed to start. The tool follows one papyrus layer in steps of 96 voxels, joins the steps into one smooth surface,
and reads that surface with Reader V5 (default) or with Reader V3 + V4. A density profile through the layer keeps the walk from
slipping onto a neighbouring layer, but it can still slip where layers are crushed together: areas where neighbouring steps
disagree by more than 4 voxels are reported. This is a viewing tool; scan.py does not use it."""
import argparse, json, os, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import map_coordinates
import cube_ink as ci
STEP, H = 96, 112
HERE = Path(__file__).resolve().parent

def tile(V, pos, ref, dev, off=0.):
    c = np.round(pos).astype(int); u = torch.from_numpy(V.read(c-128).astype(np.float32)).to(dev)
    r = torch.tensor(np.asarray(ref), dtype=torch.float32, device=dev); d0 = float(np.dot(pos-c, ref/np.linalg.norm(ref)))+off
    p, k = ci.patches(u, torch.tensor([d0], dtype=torch.float32, device=dev), r)
    return c, u, p, k

def profile(u, p, k, m=14):
    d = torch.arange(-m, m+1, device=u.device).float(); s = slice(H-48, H+48, 4)
    return ci.sample(u[None], p[0, s, s][None]+d[:, None, None, None]*k[0, s, s][None])[0].mean((1, 2)).cpu().numpy()

def shift(tpl, x, m=14, w=9, mx=3):
    """How far (in voxels) to move so this step's density profile best matches the running one."""
    def corr(a, b): a = a-a.mean(); b = b-b.mean(); return float((a*b).sum()/(np.sqrt((a*a).sum()*(b*b).sum())+1e-6))
    return int(np.argmax([corr(tpl[m-w:m+w+1], x[m-w+s:m+w+1+s]) for s in range(-mx, mx+1)]))-mx

def follow(V, start, inward, rows, cols, dev):
    """Walk along the layer: first left and right along the middle row, then up and down. -> {(row, col): step}"""
    T = {}; order = [(0, 0, None)]+[(0, s*c, (0, s*(c-1))) for s in (1, -1) for c in range(1, cols+1)]
    order += [(s*r, c, (s*(r-1), c)) for r in range(1, rows+1) for s in (1, -1) for c in range(-cols, cols+1)]
    for r, c, par in order:
        if par is None: pos = np.asarray(start, float); ref, tpl = inward(pos), None
        else:
            if par not in T: continue
            a = T[par]; i, j = H+STEP*(r-par[0]), H+STEP*(c-par[1]); pos, ref, tpl = a["p"][i, j].astype(float), a["k"][i, j].astype(float), a["tpl"]
        if (pos < 130).any() or (pos > np.array(V.shape)-130).any(): continue
        cc, u, p, k = tile(V, pos, ref, dev)
        if float((u > 0).float().mean()) < .7: continue
        x = profile(u, p, k)
        if tpl is None: tpl = x
        else:
            s = shift(tpl, x)
            if s: cc, u, p, k = tile(V, pos, ref, dev, float(s)); x = profile(u, p, k)
            tpl = .85*tpl+.15*x
        T[r, c] = dict(p=p[0].cpu().numpy()+cc-128, k=k[0].cpu().numpy(), tpl=tpl)
    return T

def surface(T, rows, cols):
    """Blend the steps -> positions (z, y, x), inward normals, valid mask, disagreement between steps in voxels."""
    N = 2*H; h, w = 2*rows*STEP+N, 2*cols*STEP+N; at = lambda r, c: np.s_[(r+rows)*STEP:(r+rows)*STEP+N, (c+cols)*STEP:(c+cols)*STEP+N]
    P = np.zeros((h, w, 3)); K = P.copy(); Q = np.zeros((h, w)); W = Q.copy(); g = np.hanning(N+2)[1:-1]; g = g[:, None]*g+1e-6
    for k, t in T.items(): P[at(*k)] += t["p"]*g[..., None]; K[at(*k)] += t["k"]*g[..., None]; W[at(*k)] += g
    P /= np.maximum(W, 1e-9)[..., None]; K /= np.linalg.norm(K, axis=-1, keepdims=True)+1e-9
    for k, t in T.items(): Q[at(*k)] += g*((t["p"]-P[at(*k)])*K[at(*k)]).sum(-1)**2
    return P, K, W > 1e-3, np.sqrt(Q/np.maximum(W, 1e-9))

def layers(V, P, K, ok, half=12):
    """Sample the scan on 2*half+1 layers through the surface, inward side last."""
    d = np.arange(-half, half+1); out = np.zeros((len(d),)+P.shape[:2], np.float32); B = 64
    for y in range(0, P.shape[0], B):
        for x in range(0, P.shape[1], B):
            s = np.s_[y:y+B, x:x+B]
            if not ok[s].any(): continue
            q = P[s][None]+d[:, None, None, None]*K[s][None]; m = q[:, ok[s]]; lo = np.floor(m.min((0, 1))).astype(int)-1; n = int(np.ceil(m.max((0, 1))-lo).max())+2
            if n > 420: continue
            out[(slice(None),)+s] = map_coordinates(V.read(lo, n).astype(np.float32), np.moveaxis(q-lo, -1, 0), order=1)*ok[s]
    return out

@torch.inference_mode()
def read_v3v4(models, st, dev, size=384, stride=192):
    c = st.shape[0]//2; s = st[c-8:c+9]; h, w = s.shape[1:]; s = np.pad(s, ((0, 0), (0, max(0, size-h)), (0, max(0, size-w))), mode="reflect")
    at = lambda n: sorted(set(list(range(0, n-size+1, stride))+[n-size])); g = np.hanning(size+2)[1:-1]; g = (g[:, None]*g).astype(np.float32)+1e-4
    O = np.zeros(s.shape[1:], np.float32); Z = O.copy()
    for y in at(s.shape[1]):
        for x in at(s.shape[2]):
            t = s[:, y:y+size, x:x+size]
            if (t > 0).mean() < .05: continue
            i = ci.norm_batch(torch.from_numpy(t[None]).to(dev))[:, None]
            for m in models:
                with torch.autocast(dev, torch.float16, enabled=dev != "cpu"): r = m(i)
                r = r["ink"] if isinstance(r, dict) else r; r = r[0] if isinstance(r, (list, tuple)) else r
                O[y:y+size, x:x+size] += r.float().sigmoid()[0, 0].cpu().numpy()*g/len(models)
            Z[y:y+size, x:x+size] += g
    return (O/np.maximum(Z, 1e-6))[:h, :w]

def load_v5(dev):
    src = Path(os.environ.get("READER_V5", HERE/"reader-v5"))/"src"; w = Path(os.environ.get("WEIGHTS", HERE/"weights"))/"reader-v5.pt"
    if not src.exists(): raise SystemExit(f"Reader V5's code was not found at {src.parent}. Clone it there or set READER_V5 (see README), or use --reader v3v4.")
    if not w.exists(): raise SystemExit(f"missing {w}. Run: sh get_weights.sh, or set WEIGHTS (see README).")
    sys.path.insert(0, str(src)); from reader_v5 import load_reader, read_slab
    m = load_reader(w, dev); return lambda st: read_slab(m, st, device=dev, batch_size=1 if dev != "cuda" else 6)[0]

def save_mesh(P, ok, out, step=20):
    """Write a tifxyz mesh (x, y, z grids, one point every `step` voxels; -1 = no surface)."""
    from PIL import Image
    out = Path(out); out.mkdir(parents=True, exist_ok=True); p = np.where(ok[..., None], P, -1.)[::step, ::step].astype(np.float32)
    for n, i in (("z", 0), ("y", 1), ("x", 2)): Image.fromarray(p[..., i]).save(out/f"{n}.tif")
    v = p[p[..., 0] > 0][:, ::-1]
    (out/"meta.json").write_text(json.dumps(dict(type="seg", uuid=out.stem, format="tifxyz", scale=[1/step, 1/step], bbox=[v.min(0).tolist(), v.max(0).tolist()], source="cube-reader peek", date=datetime.now().strftime("%Y%m%d%H%M%S")), indent=1))

def picture(a, ok):
    lo, hi = np.percentile(a[ok], (60, 99.5)); hi = max(hi, lo+.25)      # the floor on the range keeps blank papyrus dark
    return (np.clip((a-lo)/(hi-lo), 0, 1)*ok*255).astype(np.uint8)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volume", required=True); p.add_argument("--centre", required=True); p.add_argument("--at", type=float, nargs=3, required=True, metavar=("Z", "Y", "X")); p.add_argument("--out", required=True)
    p.add_argument("--mesh", help="also save the surface here as tifxyz"); p.add_argument("--reader", choices=("v5", "v3v4"), default="v5")
    p.add_argument("--rows", type=int, default=2, help="steps up and down"); p.add_argument("--cols", type=int, default=7, help="steps left and right"); p.add_argument("--cache", help="folder to keep downloaded scan chunks in")
    a = p.parse_args(); from PIL import Image; from scan import Volume
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; ce = np.load(a.centre); t = time.time()
    if not ce[:, 0].min()-300 <= a.at[0] <= ce[:, 0].max()+300: raise SystemExit("the centre file does not cover this z; rerun centre_line.py for it")
    if a.reader == "v5": read = load_v5(dev)
    else: from readers import load_models; ms = load_models(dev); read = lambda st: read_v3v4(ms, st, dev)
    V = Volume(a.volume, a.cache, keep=300); inw = lambda c: np.array([0, np.interp(c[0], ce[:, 0], ce[:, 1])-c[1], np.interp(c[0], ce[:, 0], ce[:, 2])-c[2]])
    T = follow(V, a.at, inw, a.rows, a.cols, dev)
    if not T: raise SystemExit("could not start here: the point is outside the papyrus or too close to the edge of the scan")
    P, K, ok, dis = surface(T, a.rows, a.cols); ink = read(layers(V, P, K, ok)); Image.fromarray(picture(ink, ok)).save(a.out)
    if a.mesh: save_mesh(P, ok, a.mesh)
    print(f"{len(T)} of {(2*a.rows+1)*(2*a.cols+1)} steps followed in {time.time()-t:.0f}s, saved {a.out}"+(f" and {a.mesh}" if a.mesh else ""))
    print(f"steps disagree by more than 4 voxels on {(dis[ok] > 4).mean():.0%} of the area"+(" (the walk may have slipped layers)" if (dis[ok] > 4).mean() > .15 else ""))
if __name__ == "__main__": main()
