"""Estimate a scroll's centre line from the scan alone (no mesh): the point its wound layers wrap around.

  python centre_line.py --volume <zarr root, URL or folder> --z 13000 13256 --out centre.npy

--z is in full-resolution slices. Reads the 16x smaller level 4. Output rows: z, y, x at full resolution."""
import argparse, numpy as np
from scipy.ndimage import gaussian_filter as G, median_filter
F = 16
def centre(s):
    s = s.astype(float); m = s > 0
    if m.mean() < .01: return None
    yy, xx = np.mgrid[0:s.shape[0], 0:s.shape[1]]; gy, gx = np.gradient(G(s, 1)); Jyy, Jxx, Jxy = G(gy*gy, 3), G(gx*gx, 3), G(gx*gy, 3)
    th = .5*np.arctan2(2*Jxy, Jxx-Jyy); nx, ny = np.cos(th), np.sin(th); w = np.hypot(Jxx-Jyy, 2*Jxy)*m; c = np.array([yy[m].mean(), xx[m].mean()])
    for _ in range(60):
        r = (yy-c[0])*nx-(xx-c[1])*ny; W = w/(np.abs(r)+3)/(np.hypot(yy-c[0], xx-c[1])+15); q = yy*nx-xx*ny
        A = np.array([[(W*nx*nx).sum(), -(W*nx*ny).sum()], [-(W*nx*ny).sum(), (W*ny*ny).sum()]])
        if not np.isfinite(A).all() or np.linalg.cond(A) > 1e6: return None
        c = np.linalg.solve(A, [(W*nx*q).sum(), -(W*ny*q).sum()])
    return c if (c >= 0).all() and (c < s.shape).all() else None
def main(volume, z0, z1, out):
    from scan import Volume
    V = Volume(f"{str(volume).rstrip('/')}/4"); C = V.C; rows = []; a, b = max(z0//F-24, 0), min(z1//F+24, V.shape[0]-1)
    for cz in range(a//C, b//C+1):
        ny, nx = -(-V.shape[1]//C), -(-V.shape[2]//C); v = np.zeros((C, ny*C, nx*C), np.uint8)
        for (_, y, x), d in V.pool.map(V._chunk, [(cz, y, x) for y in range(ny) for x in range(nx)]):
            if d is not None: v[:, y*C:y*C+C, x*C:x*C+C] = d
        for z in range(max(a, cz*C), min(b+1, cz*C+C)):
            if z % 8 == 0:
                c = centre(v[z-cz*C, :V.shape[1], :V.shape[2]])
                if c is not None: rows.append([z*F, *(c*F)])
    if not rows: raise SystemExit("no usable slices in this range")
    r = np.array(rows); r[:, 1:] = median_filter(r[:, 1:], size=(5, 1), mode="nearest"); np.save(out, r); print(r.round().astype(int)); return r
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--volume", required=True); p.add_argument("--z", type=int, nargs=2, required=True); p.add_argument("--out", required=True)
    a = p.parse_args(); main(a.volume, *a.z, a.out)
