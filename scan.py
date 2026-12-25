"""Find ink in a block of a scroll scan. No mesh or segmentation is used.

  python scan.py --volume URL_OR_PATH --out ink.zarr --z 13000 13256 [--y A B --x A B] [--centre centre.npy] [--resume]

Every prediction comes from one 256^3 cube (at most 2.4 mm at 9.37 um) and uses only voxels in that cube, plus
the scroll's centre line to know which side of the papyrus faces inward. Overlapping cubes are blended by
weighted averaging. Output: uint8 zarr (v2) at half resolution, 0 = nothing read, else 1 + 254 * probability."""
import argparse, json, os, threading, time, urllib.request, urllib.error
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
import cube_ink as ci
from readers import load_models
LAT, STEP, FILL, OB = 56, 6, 3, 64   # cube spacing, depth step, in-between depths, output block (all fixed for every scroll)
OFFS = np.arange(-30, 31, STEP)

class Volume:
    """Lazy reader for one uint8 zarr level, local or http, with an optional disk cache. Opens plain zarr v2 and sharded v3 (vc-delta3d)."""
    def __init__(s, src, cache=None, keep=700):
        s.src, s.cache, s.keep, s.mem, s.pool = str(src).rstrip("/"), cache and Path(cache), keep, OrderedDict(), ThreadPoolExecutor(12); s.shard = 0
        if s.cache: s.cache.mkdir(parents=True, exist_ok=True)
        raw = s._raw(".zarray")
        if not raw: return s._open_v3()
        m = json.loads(raw); s.shape, s.C = tuple(m["shape"]), m["chunks"][0]
        assert m["dtype"] in ("|u1", "u1") and len(set(m["chunks"])) == 1 and not m.get("filters"), "expects uint8, cubic chunks"
        s.sep = m.get("dimension_separator", "."); s.codec = None
        if m["compressor"]:
            import numcodecs; s.codec = numcodecs.get_codec(m["compressor"])
    def _open_v3(s):
        raw = s._raw("zarr.json")
        if not raw: raise SystemExit(f"no zarr array at {s.src} (give a resolution level, for example .../volume.zarr/0)")
        m = json.loads(raw); c = m["codecs"][0]; assert m["data_type"] == "uint8" and c["name"] == "sharding_indexed" and c["configuration"]["codecs"][-1]["name"] == "vc-delta3d", "expects uint8, sharded vc-delta3d"
        import vc_delta3d; s.d3 = vc_delta3d.decompress; s.shape, s.C = tuple(m["shape"]), c["configuration"]["chunk_shape"][0]; s.keep *= max(1, (128//s.C)**3)
        s.shard = m["chunk_grid"]["configuration"]["chunk_shape"][0]//s.C; s.index, s.lock, s.locks = {}, threading.Lock(), {}
    def _packed(s, k):
        """Compressed bytes of one chunk: read the shard's index once, then only this chunk's byte range."""
        S = tuple(a//s.shard for a in k); key = "c/"+"/".join(map(str, S))
        with s.lock: L = s.locks.setdefault(S, threading.Lock())
        with L:
            if S not in s.index:
                n = 16*s.shard**3+4; b = s._raw(key, (-n, n)); s.index[S] = np.frombuffer(b[:-4], "<u8").reshape((s.shard,)*3+(2,)) if b else None
        if s.index[S] is None: return b""
        o, n = map(int, s.index[S][tuple(a % s.shard for a in k)]); return b"" if o == 2**64-1 else s._raw(key, (o, n))
    def _raw(s, key, part=None):
        if not s.src.startswith("http"):
            p = Path(s.src)/key
            if not p.exists(): return b""
            if part is None: return p.read_bytes()
            with p.open("rb") as f: f.seek(part[0], 2 if part[0] < 0 else 0); return f.read(part[1])
        h = {} if part is None else {"Range": f"bytes={part[0]}" if part[0] < 0 else f"bytes={part[0]}-{part[0]+part[1]-1}"}
        for t in range(5):
            try: return urllib.request.urlopen(urllib.request.Request(f"{s.src}/{key}", headers=h), timeout=60).read()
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
            b = s._packed(k) if s.shard else s._raw(s.sep.join(map(str, k)))
            if f is not None: t = f.with_suffix(".part"); t.write_bytes(b); t.rename(f)
        if not b: return k, None
        if s.shard: return k, np.frombuffer(s.d3(b, s.C**3), np.uint8).reshape(s.C, s.C, s.C)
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
    t = torch.arange((len(p)-1)*FILL+1, device=dev)/FILL; i = t.floor().long().clamp(max=len(p)-2); f = (t-i)[:, None, None]
    r = r[i]*(1-f)+r[i+1]*f; f = f[..., None]; p = p[i]*(1-f)+p[i+1]*f      # fill in between the depths that were read
    w = torch.hann_window(2*ci.HALF+2, periodic=False)[1:-1].to(dev); W = (w[:, None]*w[None]).expand_as(r)
    v = torch.floor((p+.5)/2).long(); ok = ((v >= 0) & (v < 128)).all(-1); i = ((v[..., 0]*128+v[..., 1])*128+v[..., 2])[ok]
    acc = torch.zeros(2, 128**3, device=dev); acc[0].index_add_(0, i, (r*W)[ok]); acc[1].index_add_(0, i, W[ok].contiguous())
    k = [ci._g(.8)]*3; return ci._conv(acc.view(2, 1, 128, 128, 128), k)[:, 0].cpu().numpy()

def seeds(lo, hi, pad):
    ax = [np.arange(-(-(a-pad)//LAT), (b+pad)//LAT+1) for a, b in zip(lo, hi)]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); return g[g.sum(1) % 2 == 0]*LAT

class Out:
    def __init__(s, path, shape, lo, hi):
        s.p = Path(path); (s.p/"0").mkdir(parents=True, exist_ok=True); s.lo, s.hi, s.blk = np.asarray(lo)//2, -(-np.asarray(hi)//2), {}; s.mark = s.p/"progress.json"; s.done = 0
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
            n, d = s.blk.pop(k)
            if (k[0]+1)*OB <= s.done//2: continue      # written before the interruption
            q = np.where(d > 1e-2, 1+np.clip(n/np.maximum(d, 1e-2), 0, 1)*254, 0).round().astype(np.uint8)
            f = s.p/"0"/str(k[0])/str(k[1])/str(k[2]); f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(q.tobytes())
        if below is not None and below > s.done: s.mark.write_text(json.dumps(dict(done_below_z=int(below), block=s.block)))

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--volume", required=True); a.add_argument("--out", required=True); a.add_argument("--centre", help="centre line file; found from the scan itself if left out"); a.add_argument("--cache"); a.add_argument("--resume", action="store_true", help="continue an interrupted run with the same settings")
    for x in "zyx": a.add_argument(f"--{x}", type=int, nargs=2)
    a = a.parse_args(); V = Volume(a.volume, a.cache); dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    lo, hi = np.array([(getattr(a, x) or (0, n)) for x, n in zip("zyx", V.shape)]).T; lo, hi = np.maximum(lo, 0), np.minimum(hi, V.shape)
    if a.centre: ce = np.load(a.centre)
    else:
        import centre_line; f = Path(str(a.out).rstrip("/")+".centre.npy")
        if not (a.resume and f.exists()): centre_line.main(a.volume.rstrip("/").rsplit("/", 1)[0], int(lo[0]), int(hi[0]), f)
        ce = np.load(f)
    model = load_models(dev); S = seeds(lo, hi, 48); S = S[((S >= 0) & (S < V.shape)).all(1)]; out = Out(a.out, V.shape, lo, hi); out.block = [lo.tolist(), hi.tolist()]
    if a.resume and out.mark.exists():
        m = json.loads(out.mark.read_text())
        if m["block"] != out.block: raise SystemExit(f"--resume needs the same block as before: {m['block']}")
        out.done = m["done_below_z"]; S = S[S[:, 0]+128 > out.done//(2*OB)*2*OB]; print(f"resuming, finished up to z {out.done//(2*OB)*2*OB}")
    print(f"block {lo}..{hi}, {len(S)} cube positions, {dev}", flush=True); t0 = last = time.time(); used = 0
    ex = ThreadPoolExecutor(1); nxt = None
    for i, c in enumerate(S):
        cube = nxt.result() if nxt else V.read(c-128); nxt = ex.submit(V.read, S[i+1]-128) if i+1 < len(S) else None
        if (cube[80:176, 80:176, 80:176] > 0).mean() >= .05:
            d = [0, np.interp(c[0], ce[:, 0], ce[:, 1])-c[1], np.interp(c[0], ce[:, 0], ce[:, 2])-c[2]]
            out.add(c-128, cube_map(model, torch.from_numpy(cube.astype(np.float32)).to(dev), torch.tensor(d, dtype=torch.float32, device=dev))); used += 1
        if i+1 < len(S) and S[i+1][0] > c[0]: out.flush(S[i+1][0]-128)
        if time.time()-last > 30: last = time.time(); print(f"{i+1}/{len(S)}  {used/(last-t0):.2f} cubes/s", flush=True)
    out.flush(); out.mark.unlink(missing_ok=True); print(f"done: {used} cubes in {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__": main()
