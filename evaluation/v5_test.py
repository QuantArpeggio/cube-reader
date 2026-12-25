"""Score readers on peek's own surface against the 2.4 um ink map, same pixels for all. env TEST; args: row col pairs"""
import sys, time, numpy as np, torch, scan, follow as f, stitch as S
from scipy.spatial import cKDTree
from baseline import D, KEY, load_map, load_model, auc
from reader_v5 import load_reader, read_slab, find_direction
q = np.load(D/"geom.npz"); P0, n0 = q["P"], q["n"]; a = np.load(D/"area.npz"); Y, X = int(a["Y"]), int(a["X"]); Km = load_map(KEY, D/"key.tif")[Y:Y+P0.shape[1], X:X+P0.shape[2]]
G = P0[:, ::2, ::2].reshape(3, -1).T; N = n0[:, ::2, ::2].reshape(3, -1).T; kv = Km[::2, ::2].ravel(); tr = cKDTree(G); ce = np.load(D/"centre.npy")
V = scan.Volume((D/"vol_url.txt").read_text(), D/"raw", keep=400); dev = "mps"; m3, m4 = load_model(dev, "v3"), load_model(dev, "v4"); m5 = load_reader("../models/reader-v5.pt", dev)
inw = lambda c: np.array([0, np.interp(c[0], ce[:, 0], ce[:, 1])-c[1], np.interp(c[0], ce[:, 0], ce[:, 2])-c[2]])
for arg in sys.argv[1:]:
    r, c = map(int, arg.split(",")); t = time.time(); T = f.follow(V, P0[:, r, c], inw, 2, 2); P, K, ok, dis = S.surface(T, 2, 2); st = S.stack(V, P, K, ok); t1 = time.time()-t
    o3, o4 = S.read_old([m3, m4], st, dev); t = time.time(); f5, _ = read_slab(m5, st, device=dev, batch_size=1); t5 = time.time()-t; r5, _ = read_slab(m5, st, reverse=True, device=dev, batch_size=1)
    d, i = tr.query(P.reshape(-1, 3)); h = ((P.reshape(-1, 3)-G[i])*N[i]).sum(1); good = (ok.ravel() & (np.abs(h) < 6) & (np.sqrt(np.maximum(d*d-h*h, 0)) < 3)); y = kv[i][good]
    print(f"{D.name} {arg} on-sheet {good.mean():.0%} ink {(y>127).mean():.0%} geom {t1:.0f}s v5 {t5:.0f}s direction {find_direction(m5, st, device=dev)[0]}", end="")
    for nm, o in (("v3", o3), ("v4", o4), ("v3+v4", (o3+o4)/2), ("v5", f5), ("v5rev", r5), ("v5+v3+v4", (2*f5+o3+o4)/4)): v = o.ravel()[good]; print(f" | {nm} {auc(v, y>127):.3f}/{np.corrcoef(v, y)[0,1]:.3f}", end="")
    print(flush=True); np.savez_compressed(f"survey/v5_{D.name}_{r}_{c}.npz", v34=(o3+o4)/2, v5=f5)
