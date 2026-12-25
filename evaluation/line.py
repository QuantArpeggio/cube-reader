"""Read one line of text with the cube finder and compare it with Reader V3 run on the team's sheet.
The sheet only chooses which cubes to run and where to look afterwards. env TEST picks the scroll."""
import json, re, sys, time, urllib.request, numpy as np, torch, subprocess
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from baseline import B, D, BUCKET, CFG, MESH, KEY, get, load_models, auc
import cube_ink as ci, scan
Image.MAX_IMAGE_PIXELS = None
Y, X, H, W = CFG["rect"]; SC = CFG["scroll"]
t = urllib.request.urlopen(f"{BUCKET}?list-type=2&delimiter=/&prefix={SC}/volumes/", timeout=20).read().decode()
nm = [n for n in re.findall(rf"<Prefix>{SC}/volumes/([^<]+)/</Prefix>", t) if n.startswith(CFG["volume"]) and "vcd3d" not in n][0]
url = f"{BUCKET}{SC}/volumes/{nm}/0"; (D/"vol_url.txt").write_text(url)
sc = json.loads(urllib.request.urlopen(B+MESH+"/meta.json", timeout=20).read())["scale"]
g = np.stack([np.asarray(Image.open(get(f"{B}{MESH}/{c}.tif", D/f"mesh_{c}.tif")), np.float32) for c in "zyx"])
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); co = [(yy+Y)*sc[1], (xx+X)*sc[0]]
bad = map_coordinates((g[2] <= 0).astype(np.float32), co, order=1) > 0
P = np.stack([map_coordinates(c, co, order=1) for c in g]); n = np.cross(np.gradient(P, axis=2), np.gradient(P, axis=1), axis=0); n /= np.linalg.norm(n, axis=0)+1e-9
np.savez(D/"geom.npz", P=P, n=n, bad=bad); print(nm, "mesh", g.shape, "invalid", bad.mean().round(3), flush=True)
if not (D/"centre.npy").exists():
    import centre_line; centre_line.main(url[:-2], int(P[0].min()), int(P[0].max()), D/"centre.npy")
ce0 = np.load(D/"centre.npy"); cy, cx = (np.interp(P[0], ce0[:, 0], ce0[:, i]) for i in (1, 2)); print("sheet front faces centre:", (((P[1]-cy)*n[1]+(P[2]-cx)*n[2]) < 0).mean().round(3), flush=True)
ce = np.load(D/"centre.npy"); V = scan.Volume(url, D/"raw", keep=500)
ok = ~bad[::4, ::4].ravel(); G = P[:, ::4, ::4].reshape(3, -1).T[ok]; N = n[:, ::4, ::4].reshape(3, -1).T[ok]; tr = cKDTree(G)
S = scan.seeds(G.min(0).astype(int), G.max(0).astype(int), 48); d, ix = tr.query(S); h = ((G[ix]-S)*N[ix]).sum(1); lat = np.sqrt(np.maximum(d**2-h**2, 0))
to_c = lambda c: np.array([0, np.interp(c[0], ce[:, 0], ce[:, 1])-c[1], np.interp(c[0], ce[:, 0], ce[:, 2])-c[2]])
jobs = []
for s, hh, l, i in zip(S, h, lat, ix):
    if l >= 60 or abs(hh) >= 32: continue
    off = scan.OFFS[np.abs(scan.OFFS-hh) <= 7]
    if len(off): jobs.append((s, off))
jobs.sort(key=lambda j: tuple(j[0]//128)); print("cubes", len(jobs), flush=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"; m = load_models(dev); out = scan.Out(D/"line.zarr", V.shape, [0]*3, V.shape); t0 = last = time.time(); all_off = scan.OFFS
ex = ThreadPoolExecutor(1); nxt = ex.submit(V.read, jobs[0][0]-128)
for k, (s, off) in enumerate(jobs):
    cube = nxt.result(); nxt = ex.submit(V.read, jobs[k+1][0]-128) if k+1 < len(jobs) else None
    scan.OFFS = off; out.add(s-128, scan.cube_map(m, torch.from_numpy(cube.astype(np.float32)).to(dev), torch.tensor(to_c(s), dtype=torch.float32, device=dev)))
    if time.time()-last > 30: last = time.time(); print(f"{k+1}/{len(jobs)} {(k+1)/(last-t0):.2f}/s", flush=True)
res = np.zeros((H, W), np.float32); wt = res.copy(); q = (P-.5)/2; OB = scan.OB; bk = np.floor(q/OB).astype(int)
for b in np.unique(bk.reshape(3, -1).T, axis=0):
    sel = (bk == b[:, None, None]).all(0); lo = b*OB-1; v = np.zeros((2,)+(OB+2,)*3, np.float32)
    for e in np.ndindex(3, 3, 3):
        kk = tuple(int(x) for x in b+np.array(e)-1)
        if kk not in out.blk: continue
        o = np.array(kk)*OB-lo; dd = tuple(slice(max(x, 0), min(x+OB, OB+2)) for x in o); ss = tuple(slice(max(-x, 0), min(OB+2-x, OB)) for x in o)
        v[(slice(None),)+dd] = out.blk[kk][(slice(None),)+ss]
    c = q[:, sel]-lo[:, None]; res[sel] = map_coordinates(v[0], c, order=1); wt[sel] = map_coordinates(v[1], c, order=1)
p = np.where(wt > 1e-2, res/np.maximum(wt, 1e-2), .25); im = Image.open(get(B+KEY, D/"key.tif")).convert("L"); im = im.resize(CFG["ref_size"], Image.BOX) if "ref_size" in CFG else im; ref = np.asarray(im, np.float32)[Y:Y+H, X:X+W]
good = (wt > 1e-2) & ~bad; print(f"done {time.time()-t0:.0f}s covered {good.mean():.3f}  match with reference: corr {np.corrcoef(p[good], ref[good])[0,1]:.3f}"+(f"  AUC {auc(p[good], ref[good] > 127):.3f} (ink {(ref[good] > 127).mean():.0%})" if "ref_size" in CFG else ""), flush=True)
np.save(D/"line.npy", p); u = lambda a: (np.clip((a-np.percentile(a, 65))/(np.percentile(a, 99.5)-np.percentile(a, 65)+1e-6), 0, 1)*255).astype(np.uint8)
Image.fromarray(np.vstack([u(ref), np.full((12, W), 128, np.uint8), u(p)])).save(f"line_{D.name[5:]}.png")
