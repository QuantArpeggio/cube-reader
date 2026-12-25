"""Find ink in a block of a scroll scan. No mesh or segmentation is used.

  python scan.py --volume URL_OR_PATH --out ink.zarr --z 13000 13256 [--y A B --x A B] [--centre centre.npy]

Every prediction comes from one 256^3 cube (at most 2.4 mm at 9.37 um) and uses only voxels in that cube, plus
the scroll's centre line to know which side of the papyrus faces inward. Overlapping cubes are blended by
weighted averaging. Output: uint8 zarr (v2) at half resolution, 0 = nothing read, else 1 + 254 * probability."""
import argparse, json, os, time, urllib.request, urllib.error
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
import cube_ink as ci
from readers import load_models
LAT, STEP, OB = 48, 3, 64          # cube spacing, depth step, output block (all fixed for every scroll)
OFFS = np.arange(-24, 25, STEP)

class Volume:
    """Lazy reader for a zarr v2 uint8 level, local or http, with an optional disk cache."""
    def __init__(s, src, cache=None, keep=700):
        s.src, s.cache, s.keep, s.mem, s.pool = str(src).rstrip("/"), cache and Path(cache), keep, OrderedDict(), ThreadPoolExecutor(12)
        m = json.loads(s._raw(".zarray")); s.shape, s.C = tuple(m["shape"]), m["chunks"][0]
        assert m["dtype"] in ("|u1", "u1") and len(set(m["chunks"])) == 1 and not m.get("filters"), "expects uint8, cubic chunks"
        s.sep = m.get("dimension_separator", "."); s.codec = None
        if m["compressor"]:
            import numcodecs; s.codec = numcodecs.get_codec(m["compressor"])
        if s.cache: s.cache.mkdir(parents=True, exist_ok=True)
    def _raw(s, key):
        if not s.src.startswith("http"):
            p = Path(s.src)/key; return p.read_bytes() if p.exists() else b""
        for t in range(5):
            try: return urllib.request.urlopen(f"{s.src}/{key}", timeout=60).read()
            except urllib.error.HTTPError as e:
                if e.code == 404: return b""
                err = e
            except Exception as e: err = e
            time.sleep(1+t)
        raise RuntimeError(f"could not read {key}: {err}")
    def _chunk(s, k):
        f = s.cache/("_".join(map(str, k))+".raw") if s.cache else None
        if f is not None and f.exists(): b = f.read_bytes()
        else:
            b = s._raw(s.sep.join(map(str, k)))
            if f is not None: t = f.with_suffix(".part"); t.write_bytes(b); t.rename(f)
        if not b: return k, None
        return k, np.frombuffer(s.codec.decode(b) if s.codec else b, np.uint8).reshape(s.C, s.C, s.C)
    def read(s, lo, n=256):
        lo = np.asarray(lo); C = s.C; out = np.zeros((n,)*3, np.uint8)
        ks = [k for k in np.ndindex(*((lo+n-1)//C-lo//C+1)) ]; ks = [tuple(int(v) for v in np.array(k)+lo//C) for k in ks]
        ks = [k for k in ks if all(0 <= a*C < b for a, b in zip(k, s.shape))]
        for k, a in s.pool.map(s._chunk, [k for k in ks if k not in s.mem]): s.mem[k] = a
        for k in ks:
            s.mem.move_to_end(k); a = s.mem[k]
            if a is None: continue
            o = np.array(k)*C-lo; d = tuple(slice(max(v, 0), min(v+C, n)) for v in o); q = tuple(slice(max(-v, 0), min(n-v, C)) for v in o); out[d] = a[q]
        while len(s.mem) > s.keep: s.mem.popitem(last=False)
        return out

def cube_map(model, cube, inward):
    """One cube in, (weighted ink, weight) out, both [128]^3 at half resolution."""
    dev = cube.device; p, _, r = ci.read_cube(model, cube, torch.tensor(OFFS, dtype=torch.float32, device=dev), inward)
    w = torch.hann_window(2*ci.HALF+2, periodic=False)[1:-1].to(dev); W = (w[:, None]*w[None]).expand_as(r)
    v = torch.floor((p+.5)/2).long(); ok = ((v >= 0) & (v < 128)).all(-1); i = ((v[..., 0]*128+v[..., 1])*128+v[..., 2])[ok]
    acc = torch.zeros(2, 128**3, device=dev); acc[0].index_add_(0, i, (r*W)[ok]); acc[1].index_add_(0, i, W[ok].contiguous())
    k = [ci._g(.8)]*3; return ci._conv(acc.view(2, 1, 128, 128, 128), k)[:, 0].cpu().numpy()

def seeds(lo, hi, pad):
    ax = [np.arange(-(-(a-pad)//LAT), (b+pad)//LAT+1) for a, b in zip(lo, hi)]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); return g[g.sum(1) % 2 == 0]*LAT

class Out:
    def __init__(s, path, shape, lo, hi):
        s.p = Path(path); (s.p/"0").mkdir(parents=True, exist_ok=True); s.lo, s.hi, s.blk = np.asarray(lo)//2, -(-np.asarray(hi)//2), {}
        (s.p/".zgroup").write_text('{"zarr_format": 2}')
        (s.p/"0/.zarray").write_text(json.dumps(dict(zarr_format=2, shape=[-(-int(n)//2) for n in shape], chunks=[OB]*3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None, dimension_separator="/")))
        (s.p/".zattrs").write_text(json.dumps({"multiscales": [{"version": "0.4", "axes": [{"name": a, "type": "space"} for a in "zyx"], "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2., 2., 2.]}, {"type": "translation", "translation": [.5, .5, .5]}]}]}]}))
    def add(s, o, m):
        o = np.asarray(o)//2; a, b = np.maximum(o, s.lo), np.minimum(o+128, s.hi)
        if (a >= b).any(): return
        for k in np.ndindex(*((b-1)//OB-a//OB+1)):
            k = np.array(k)+a//OB; u, v = np.maximum(a, k*OB), np.minimum(b, k*OB+OB); key = tuple(int(t) for t in k)
            if key not in s.blk: s.blk[key] = np.zeros((2, OB, OB, OB), np.float32)
            s.blk[key][(slice(None),)+tuple(slice(x, y) for x, y in zip(u-k*OB, v-k*OB))] += m[(slice(None),)+tuple(slice(x, y) for x, y in zip(u-o, v-o))]
    def flush(s, below=None):
        for k in [k for k in s.blk if below is None or (k[0]+1)*OB <= below//2]:
            n, d = s.blk.pop(k); q = np.where(d > 1e-2, 1+np.clip(n/np.maximum(d, 1e-2), 0, 1)*254, 0).round().astype(np.uint8)
            f = s.p/"0"/str(k[0])/str(k[1])/str(k[2]); f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(q.tobytes())

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--volume", required=True); a.add_argument("--out", required=True); a.add_argument("--centre", required=True); a.add_argument("--cache")
    for x in "zyx": a.add_argument(f"--{x}", type=int, nargs=2)
    a = a.parse_args(); V = Volume(a.volume, a.cache); dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    lo, hi = np.array([(getattr(a, x) or (0, n)) for x, n in zip("zyx", V.shape)]).T; lo, hi = np.maximum(lo, 0), np.minimum(hi, V.shape)
    model = load_models(dev); ce = np.load(a.centre); S = seeds(lo, hi, 48); S = S[((S >= 0) & (S < V.shape)).all(1)]; out = Out(a.out, V.shape, lo, hi)
    print(f"block {lo}..{hi}, {len(S)} cube positions, {dev}", flush=True); t0 = last = time.time(); used = 0
    ex = ThreadPoolExecutor(1); nxt = None
    for i, c in enumerate(S):
        cube = nxt.result() if nxt else V.read(c-128); nxt = ex.submit(V.read, S[i+1]-128) if i+1 < len(S) else None
        if (cube[80:176, 80:176, 80:176] > 0).mean() >= .05:
            d = [0, np.interp(c[0], ce[:, 0], ce[:, 1])-c[1], np.interp(c[0], ce[:, 0], ce[:, 2])-c[2]]
            out.add(c-128, cube_map(model, torch.from_numpy(cube.astype(np.float32)).to(dev), torch.tensor(d, dtype=torch.float32, device=dev))); used += 1
        if i+1 < len(S) and S[i+1][0] > c[0]: out.flush(S[i+1][0]-128)
        if time.time()-last > 30: last = time.time(); print(f"{i+1}/{len(S)}  {used/(last-t0):.2f} cubes/s", flush=True)
    out.flush(); print(f"done: {used} cubes in {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__": main()
