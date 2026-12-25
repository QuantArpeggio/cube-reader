"""Download the raw 3D scan around the test patch and check the scoring mesh lines up with it."""
import json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from baseline import B, D, get, S, CFG, MESH, BUCKET
M = MESH+"/"; SC = CFG["scroll"]
R = f"{BUCKET}{SC}/volumes/"
x = urllib.request.urlopen(f"{BUCKET}?list-type=2&delimiter=/&prefix={SC}/volumes/", timeout=20).read().decode()
import re
names = [n for n in re.findall(rf"<Prefix>{SC}/volumes/([^<]+)/</Prefix>", x) if n.startswith(CFG["volume"]) and "vcd3d" not in n]
print(names); V = R+names[0]+"/0"
meta = json.loads(urllib.request.urlopen(V+"/.zarray", timeout=20).read()); print({k: meta[k] for k in ("shape", "chunks", "compressor", "dtype")})
mj = json.loads(urllib.request.urlopen(B+M+"meta.json", timeout=20).read()); print({k: mj.get(k) for k in ("scale", "bbox", "format", "area_cm2")})
g = np.stack([np.asarray(Image.open(get(B+M+f"{c}.tif", D/f"mesh_{c}.tif")), np.float32) for c in "zyx"]); print("mesh grid", g.shape)
a = np.load(D/"area.npz"); Y, X, sv = int(a["Y"]), int(a["X"]), a["vol"]
sc = mj["scale"]; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
co = [(yy+Y)*sc[1], (xx+X)*sc[0]]
bad = map_coordinates((g[2] <= 0).astype(np.float32), co, order=1) > 0
P = np.stack([map_coordinates(c, co, order=1) for c in g]); print("invalid", bad.mean())
lo = P[:, ~bad].min(1); hi = P[:, ~bad].max(1); print("z y x range", lo, hi)
du, dv = np.gradient(P, axis=2), np.gradient(P, axis=1)
n = np.cross(du, dv, axis=0); n /= np.linalg.norm(n, axis=0)+1e-9
print("pixel step", np.median(np.linalg.norm(du, axis=0)[~bad]), np.median(np.linalg.norm(dv, axis=0)[~bad]))
C = meta["chunks"][0]; PAD = 40
need = np.unique(np.concatenate([((P+o)[:, ~bad][:, ::97]//C).astype(int).T for o in np.array(np.meshgrid(*[(-150, 0, 150)]*3)).reshape(3, -1).T[:, :, None, None]]), axis=0)
need = need[((need >= 0) & (need*C < meta["shape"])).all(1)]
print("chunks", len(need), "MB if raw", len(need)*C**3/1e6)
np.savez(D/"geom.npz", P=P, n=n, bad=bad, need=need, C=C, shape=meta["shape"]); (D/"vol_url.txt").write_text(V)
