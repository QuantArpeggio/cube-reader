"""Compare ways to place each step, against published sheets. env TEST"""
import sys, time, numpy as np
sys.path.insert(0, "../cube-reader"); import peek, scan
from baseline import D
from scipy.spatial import cKDTree
S, H = peek.STEP, peek.H
def walk(V, start, inward, rows, cols, dev, ring=False, avg=False, mx=3):
    T = {}; cells = [(r, c) for r in range(-rows, rows+1) for c in range(-cols, cols+1)]
    if ring: cells.sort(key=lambda a: (max(abs(a[0]), abs(a[1])), abs(a[0])+abs(a[1])))
    else: cells.sort(key=lambda a: (abs(a[0]), abs(a[1])))
    for r, c in cells:
        if (r, c) == (0, 0): pos = np.asarray(start, float); ref, tpl = inward(pos), None
        else:
            nb = [(r+a, c+b) for a, b in ((0, -1), (0, 1), (-1, 0), (1, 0)) if (r+a, c+b) in T]
            if not nb: continue
            if not avg: nb = [n for n in nb if n[0] != r][:1] or nb[:1]
            ps = np.array([T[n]["p"][H+S*(r-n[0]), H+S*(c-n[1])] for n in nb], float); ks = np.array([T[n]["k"][H+S*(r-n[0]), H+S*(c-n[1])] for n in nb], float)
            ref = ks.mean(0); ref /= np.linalg.norm(ref); h = (ps-ps[0])@ref; j = int(np.argsort(h)[len(h)//2])
            pos = ps.mean(0) if np.ptp(h) < 6 else ps[j]; tpl = np.mean([T[n]["tpl"] for n in nb], 0)
        if (pos < 130).any() or (pos > np.array(V.shape)-130).any(): continue
        cc, u, p, k = peek.tile(V, pos, ref, dev)
        if float((u > 0).float().mean()) < .7: continue
        x = peek.profile(u, p, k)
        if tpl is None: tpl = x
        else:
            s = peek.shift(tpl, x, mx=mx)
            if s: cc, u, p, k = peek.tile(V, pos, ref, dev, float(s)); x = peek.profile(u, p, k)
            tpl = .85*tpl+.15*x
        T[r, c] = dict(p=p[0].cpu().numpy()+cc-128, k=k[0].cpu().numpy(), tpl=tpl)
    return T
q = np.load(D/"geom.npz"); P, n = q["P"], q["n"]; ce = np.load(D/"centre.npy"); V = scan.Volume((D/"vol_url.txt").read_text(), D/"raw", keep=400)
G = P[:, ::3, ::3].reshape(3, -1).T; N = n[:, ::3, ::3].reshape(3, -1).T; tr = cKDTree(G); inw = lambda c: np.array([0, np.interp(c[0], ce[:, 0], ce[:, 1])-c[1], np.interp(c[0], ce[:, 0], ce[:, 2])-c[2]])
for nm, kw in dict(now=dict(), neighbours=dict(avg=True), rings=dict(ring=True, avg=True), rings_tight=dict(ring=True, avg=True, mx=2)).items():
    out = []
    for x0 in np.linspace(700, P.shape[2]-700, 4).astype(int):
        T = walk(V, P[:, P.shape[1]//2, x0], inw, 2, 6, "mps", **kw); e = []
        for t in T.values():
            d, i = tr.query(t["p"][112, 112]); h = ((t["p"][112, 112]-G[i])*N[i]).sum()
            if np.sqrt(max(d*d-h*h, 0)) < 8: e.append(abs(h))
        Q = peek.surface(T, 2, 6); out.append((np.mean(np.array(e) < 6), (Q[3][Q[2]] > 4).mean()))
    print(D.name, f"{nm:12s} on sheet", " ".join(f"{a:.0%}" for a, _ in out), f"mean {np.mean([a for a, _ in out]):.0%} | disagree {np.mean([b for _, b in out]):.0%}", flush=True)
