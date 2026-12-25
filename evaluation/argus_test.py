"""Compare fixes in one pass over the same cubes. env TEST; args ROW COL SIZE"""
import sys, time, numpy as np, torch
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import baseline as bl, cube_ink as ci, scan
from baseline import D, KEY, load_map, auc
r, c, N = map(int, sys.argv[1:4]); q = np.load(D/"geom.npz"); sl = np.s_[:, r:r+N, c:c+N]; P, n = q["P"][sl], q["n"][sl]
a = np.load(D/"area.npz"); Y, X = int(a["Y"]), int(a["X"]); K = load_map(KEY, D/"key.tif")[Y+r:Y+r+N, X+c:X+c+N]; t = K > 127
V = scan.Volume((D/"vol_url.txt").read_text(), D/"raw", keep=400); ce = np.load(D/"centre.npy"); dev = "mps"
bl.MODEL = "v3"; m3 = bl.load_model(dev); bl.MODEL = "v4"; m4 = bl.load_model(dev); mg = bl.load_model(dev, "argus")
G = P[:, ::4, ::4].reshape(3, -1).T; NN = n[:, ::4, ::4].reshape(3, -1).T; tr = cKDTree(G)
S = scan.seeds(G.min(0).astype(int), G.max(0).astype(int), 48); d, ix = tr.query(S); h = ((G[ix]-S)*NN[ix]).sum(1); lat = np.sqrt(np.maximum(d**2-h**2, 0))
jobs = [(s, scan.OFFS[np.abs(scan.OFFS-hh) <= 7]) for s, hh, l in zip(S, h, lat) if l < 60 and abs(hh) < 31]; jobs = [j for j in jobs if len(j[1])]
def run(m, x):
    out = []
    for b in x[:, None].split(2):
        with torch.autocast(dev, torch.float16): y = m(b)
        y = y["ink"] if isinstance(y, dict) else y; out.append((y[0] if isinstance(y, (list, tuple)) else y).float().sigmoid()[:, 0])
    return torch.cat(out)
names = ["v3", "argus", "v3+v4", "argus+v4", "all three"]; lo = (P.min((1, 2))//2-140).astype(int); sh = (P.max((1, 2))//2+140).astype(int)-lo
acc = np.zeros((len(names), 2, *sh), np.float32); ang = []; t0 = time.time()
w = torch.hann_window(2*ci.HALF+2, periodic=False)[1:-1].to(dev); W = (w[:, None]*w[None])[None]; dd = torch.arange(17, device=dev).float()-8
with torch.inference_mode():
    for s, off in jobs:
        cube = torch.from_numpy(V.read(s-128).astype(np.float32)).to(dev)
        inw = torch.tensor([0, np.interp(s[0], ce[:, 0], ce[:, 1])-s[1], np.interp(s[0], ce[:, 0], ce[:, 2])-s[2]], dtype=torch.float32, device=dev)
        p, k = ci.patches(cube, torch.tensor(off, dtype=torch.float32, device=dev), inw)
        gn = torch.linalg.cross(torch.gradient(p, dim=2)[0], torch.gradient(p, dim=1)[0], dim=-1); gn = gn/(gn.norm(dim=-1, keepdim=True)+1e-9)
        cs = (gn*k).sum(-1).abs().clamp(max=1); th = torch.rad2deg(torch.arccos(cs)); ang.append(th.median().item())
        x = ci.norm_batch(ci.sample(cube[None], p[:, None]+dd[None, :, None, None, None]*k[:, None])[0])
        a3 = run(m3, x); a4 = run(m4, x); ag = run(mg, x)
        w1, w2 = torch.exp(-(th/20)**2)+1e-3, torch.exp(-(th/10)**2)+1e-3
        z = lambda v: (v-.25)/.5
        cand = [(a3, 1), (ag, 1), ((a3+a4)/2, 1), ((ag+a4)/2, 1), ((a3+a4+ag)/3, 1)]
        v = torch.floor((p+.5)/2).long(); ok = ((v >= 0) & (v < 128)).all(-1); i = ((v[..., 0]*128+v[..., 1])*128+v[..., 2])[ok]
        L = torch.zeros(2*len(cand), 128**3, device=dev)
        for j, (rr, ww) in enumerate(cand):
            g = (W*ww).expand_as(rr); L[2*j].index_add_(0, i, (rr*g)[ok]); L[2*j+1].index_add_(0, i, g[ok].contiguous())
        L = ci._conv(L.view(-1, 1, 128, 128, 128), [ci._g(.8)]*3).view(len(cand), 2, 128, 128, 128).cpu().numpy()
        o = (s-128)//2-lo; aa, bb = np.maximum(o, 0), np.minimum(o+128, sh)
        if (aa < bb).all(): acc[(slice(None),)*2+tuple(slice(*u) for u in zip(aa, bb))] += L[(slice(None),)*2+tuple(slice(*u) for u in zip(aa-o, bb-o))]
print(f"{len(jobs)} cubes {time.time()-t0:.0f}s, patch misfit median {np.median(ang):.1f} deg"); co = (P-.5)/2-lo[:, None, None]
for nm, (u, v) in zip(names, acc):
    u, v = map_coordinates(u, co, order=1), map_coordinates(v, co, order=1); p = np.where(v > 1e-4, u/np.maximum(v, 1e-4), .25)
    print(f"{nm:12s} AUC {auc(p, t):.4f} corr {np.corrcoef(p.ravel(), K.ravel())[0,1]:.4f}", flush=True)
