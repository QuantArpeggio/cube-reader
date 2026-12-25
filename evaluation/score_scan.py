"""Score a finished scan by reading it along the team's sheet (used here only, after the scan). args: scan.zarr ROW COL SIZE"""
import sys, json, numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from baseline import D, KEY, MODEL, load_map, auc
from scan import OB
z = sys.argv[1]; r, c, N = map(int, sys.argv[2:5]); q = np.load(D/"geom.npz"); sl = np.s_[:, r:r+N, c:c+N]; P, n = q["P"][sl], q["n"][sl]
a = np.load(D/"area.npz"); Y, X = int(a["Y"]), int(a["X"]); K = load_map(KEY, D/"key.tif")[Y+r:Y+r+N, X+c:X+c+N]; t = K > 127
lo = (P.min((1, 2))/2-20).astype(int)//OB; hi = (P.max((1, 2))/2+20).astype(int)//OB+1; v = np.zeros((hi-lo)*OB, np.float32)
for k in np.ndindex(*(hi-lo)):
    f = f"{z}/0/"+"/".join(str(int(x)) for x in np.array(k)+lo)
    try: v[tuple(slice(i*OB, i*OB+OB) for i in k)] = np.frombuffer(open(f, "rb").read(), np.uint8).reshape(OB, OB, OB)
    except FileNotFoundError: pass
rd = lambda d: map_coordinates(v, (P+d*n-.5)/2-lo[:, None, None]*OB, order=1)
z0 = rd(0); ok = z0 > 0; print(f"read {ok.mean():.1%} of the patch"); base = np.load(D/f"pred_{MODEL}.npy")[r:r+N, c:c+N]
f = lambda nme, p: print(f"{nme:12s} AUC {auc(p[ok], t[ok]):.3f} corr {np.corrcoef(p[ok], K[ok])[0,1]:.3f}")
f("team sheet", base); f("blind scan", z0)
ink = ok & (z0 > np.percentile(z0[ok], 90)); print("strength of strong ink by depth:", {d: round(float(np.median(rd(d)[ink])/255), 2) for d in (-24, -16, -12, -8, -4, 0, 4, 8, 12, 16, 24)})
u = lambda a: (np.clip((a-np.percentile(a, 60))/(np.percentile(a, 99.5)-np.percentile(a, 60)+1e-6), 0, 1)*255).astype(np.uint8)
Image.fromarray(np.hstack([u(base), u(z0), K.astype(np.uint8)])).save(sys.argv[5] if len(sys.argv) > 5 else D/"blind.png")
