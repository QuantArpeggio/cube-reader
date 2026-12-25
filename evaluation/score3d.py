"""Score the cube-only ink finder. The team's mesh picks which cubes to test and where to read the
result; it is never given to the finder. usage: score3d.py ROW COL SIZE [sign]"""
import sys, time, json
import numpy as np, torch
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.spatial import cKDTree
from baseline import D, KEY, MODEL, load_map, load_model, predict, auc
import cube_ink as ci
r0, c0, N = map(int, sys.argv[1:4]); sg = float(sys.argv[4]) if len(sys.argv) > 4 else 1.
STEP, LAT, SLAB = 3, 48, 8
q = np.load(D/"geom.npz"); C = int(q["C"]); sl = np.s_[:, r0:r0+N, c0:c0+N]; P, n = q["P"][sl], q["n"][sl]
a = np.load(D/"area.npz"); Y, X = int(a["Y"]), int(a["X"]); sv = a["vol"][sl]
K = load_map(KEY, D/"key.tif")[Y+r0:Y+r0+N, X+c0:X+c0+N]; truth = K > 127
lo = (P.min((1, 2))//C*C-2*C).astype(int); hi = (P.max((1, 2))//C*C+3*C).astype(int)
vol = np.zeros(hi-lo, np.uint8); have = np.zeros((hi-lo)//C, bool)
for i, j, k in np.ndindex(*have.shape):
    f = D/"raw"/"_".join(str(int(l//C+t)) for l, t in zip(lo, (i, j, k)))
    f = f.with_name(f.name+".raw")
    if f.exists():
        have[i, j, k] = True; b = f.read_bytes()
        if b: vol[i*C:i*C+C, j*C:j*C+C, k*C:k*C+C] = np.frombuffer(b, np.uint8).reshape(C, C, C)
L = P-lo[:, None, None]
def along(v, d, order=1): return map_coordinates(v, L+d*n, order=order)
mid = [np.corrcoef(along(vol, d*s).astype(float)[::3, ::3].ravel(), sv[sv.shape[0]//2+d][::3, ::3].astype(float).ravel())[0, 1] for s in (1, -1) for d in (-5, 5)]
flip = 1 if sum(mid[:2]) > sum(mid[2:]) else -1; n = n*flip
print("alignment with team's sheet (+/-):", np.round(mid, 3), "-> flip", flip)
ce = np.load(D/"centre.npy")
def inward(s):
    z = s[0]+lo[0]; return np.array([0, np.interp(z, ce[:, 0], ce[:, 1])-s[1]-lo[1], np.interp(z, ce[:, 0], ce[:, 2])-s[2]-lo[2]])
dev = "mps"; m = load_model(dev); bf = D/f"pred_{MODEL}.npy"
if not bf.exists(): np.save(bf, predict(m, a["vol"], dev, 128 if MODEL == "ink9" else 384))
base = np.load(bf)[sl[1:]]; TAG = f"{MODEL}_w{2*ci.HALF}"
ok = (sv > 0).any(0)
rep = lambda name, p: print(f"{name:34s} AUC {auc(p[ok], truth[ok]):.3f}  corr {np.corrcoef(p[ok], K[ok])[0,1]:.3f}")
g = L[:, ::4, ::4].reshape(3, -1).T; gn = n[:, ::4, ::4].reshape(3, -1).T; tree = cKDTree(g)
ax = [np.arange((lo[i]+hi[i]-lo[i])*0+(-lo[i]) % LAT, hi[i]-lo[i], LAT) for i in range(3)]
S = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3).astype(float)
if ci.FAST: S = S[np.round((S-[t[0] for t in ax])/LAT).sum(1) % 2 == 0]   # every other cube
dist, ix = tree.query(S); h = ((g[ix]-S)*gn[ix]).sum(1); lat = np.sqrt(np.maximum(dist**2-h**2, 0))
grid = np.arange(-24, 25, STEP); jobs = [(s, grid[np.abs(grid-t) <= SLAB+STEP], gn[i]) for s, t, l, i in zip(S, h, lat, ix) if l < (60 if ci.FAST else 30) and abs(t) < 24+SLAB]
jobs = [(s, o, k) for s, o, k in jobs if len(o)]; print("cubes", len(jobs), "patches", sum(len(o) for _, o, _ in jobs))
sh = np.array(vol.shape)//2; num = torch.zeros(int(sh.prod())); den = num.clone(); skipped = 0; ang = []; t0 = time.time()
w1 = torch.hann_window(2*ci.HALF+2, periodic=False)[1:-1]; W = (w1[:, None]*w1[None])[None]
for s, o, k in jobs:
    s = np.round(s).astype(int); b = s-128
    if (b < 0).any() or (b+256 > vol.shape).any(): skipped += 1; continue
    if not have[tuple(slice(x//C, (x+255)//C+1) for x in b)].all(): skipped += 1; continue
    cube = torch.from_numpy(vol[tuple(slice(x, x+256) for x in b)].astype(np.float32)).to(dev)
    p, kk, r = ci.read_cube(m, cube, torch.tensor(o, dtype=torch.float32, device=dev), torch.tensor(inward(s)*sg, dtype=torch.float32, device=dev))
    ang.append(abs(float(kk[0, ci.HALF, ci.HALF].cpu()@torch.tensor(k, dtype=torch.float32))))
    v = torch.floor((p.cpu()+torch.tensor(b)+.5)/2).long(); good = ((v >= 0) & (v < torch.tensor(sh))).all(-1)
    ii = (v[..., 0]*sh[1]+v[..., 1])*sh[2]+v[..., 2]; ww = W.expand_as(r.cpu())[good]
    num.index_add_(0, ii[good], (r.cpu()[good]*ww)); den.index_add_(0, ii[good], ww)
print(f"finder {time.time()-t0:.0f}s, skipped {skipped}, layer direction error median {np.degrees(np.arccos(np.clip(np.median(ang),0,1))):.1f} deg, 90th pct {np.degrees(np.arccos(np.clip(np.percentile(ang,10),0,1))):.1f}")
num, den = (gaussian_filter(t.reshape(*sh).numpy(), .8) for t in (num, den))
def read(d):
    co = (L+d*n+.5)/2-.5; a, b = map_coordinates(num, co, order=1), map_coordinates(den, co, order=1); return a, b
rs = {d: read(d) for d in range(-SLAB, SLAB+1, 2)}
cov = rs[0][1] > 1e-3; print("covered", cov.mean().round(3))
rep("team's sheet + same model", base)
for d, (a_, b_) in rs.items(): rep(f"3D cubes, read at depth {d:+d}", np.where(b_ > 1e-3, a_/np.maximum(b_, 1e-3), .25))
A = sum(a for a, _ in rs.values()); Bb = sum(b for _, b in rs.values()); avg = np.where(Bb > 1e-3, A/np.maximum(Bb, 1e-3), .25); rep("3D cubes, average of thin slab", avg)
u = lambda a: (np.clip((a-np.percentile(a, 40))/(np.percentile(a, 99.5)-np.percentile(a, 40)+1e-6), 0, 1)*255).astype(np.uint8)
z = rs[0][0]/np.maximum(rs[0][1], 1e-3); Image.fromarray(np.hstack([u(base), u(z), u(avg), K.astype(np.uint8)])).save(D/f"cubes_{r0}_{c0}_{TAG}{'_rev' if sg<0 else ''}.png")
np.savez_compressed(D/f"cubes_{r0}_{c0}_{int(sg)}_{TAG}.npz", **{f"d{d}": np.where(b > 1e-3, a/np.maximum(b, 1e-3), np.nan) for d, (a, b) in rs.items()})
