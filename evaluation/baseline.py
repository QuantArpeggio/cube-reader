"""Run the official ink_9um model on a piece of a scroll it never trained on
(PHerc. 841, segment w00) and score it against the team's 2.4 um ink map."""
import json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent; CFG = json.loads((ROOT/"ink-test/tests.json").read_text())[os.environ.get("TEST", "0841")]
D = ROOT/"ink-test"/CFG["dir"]; D.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT/"villa/vesuvius/src"))
Image.MAX_IMAGE_PIXELS = None
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
B = f"{BUCKET}{CFG['scroll']}/segments/{CFG['segment']}/"
KEY, TEAM, VOL, MESH = (CFG[k] for k in ("key", "team", "sv", "mesh"))
C, S = 128, CFG["size"]
def shape():
    f = D/"sv_zarray.json"; get(f"{B}{VOL}/0/.zarray", f); return json.loads(f.read_text())["shape"]

def get(url, path):
    if not path.exists():
        tmp = path.with_suffix(".part"); tmp.write_bytes(urllib.request.urlopen(url, timeout=60).read()); tmp.rename(path)
    return path
def load_map(name, path):
    _, H, W = shape()
    im = Image.open(get(B+name, path)); print(path.name, im.size, im.mode)
    return np.asarray(im.convert("L").resize((W, H), Image.BOX), np.float32)
def auc(score, truth):
    s = score.ravel(); t = truth.ravel(); r = np.empty(s.size); o = np.argsort(s, kind="stable")
    ss = s[o]; _, i, c = np.unique(ss, return_index=True, return_counts=True)
    r[o] = np.repeat(i + (c+1)/2, c); n = t.sum()
    return (r[t].sum() - n*(n+1)/2) / (n*(t.size-n))
def normalize(p):
    p = p.astype(np.float32); lo, hi = np.percentile(p, (1, 99)); p = np.clip(p, lo, hi)
    m = np.median(p); s = 1.4826*np.median(np.abs(p-m))
    return ((p-m)/(s if s > 1e-6 else max(p.std(), 1e-6))).astype(np.float32)
MODEL = os.environ.get("MODEL", "v3"); FILES = dict(ink9="ink_9um_seed42_75k.pth", v3="reader-v3.pth", v4="reader-v4.pth", argus="argus-v3.pth")
def load_models(dev):
    """The two readers whose predictions are averaged."""
    return [load_model(dev, k) for k in ("v3", "v4")]
def load_model(dev, which=None):
    from vesuvius.models.build.build_network_from_config import NetworkFromConfig
    from importlib.util import spec_from_file_location, module_from_spec
    sp = spec_from_file_location("hyb", ROOT/"villa/vesuvius/src/vesuvius/ink_detection/models/hybrid_3d2d.py")
    hyb = module_from_spec(sp); sp.loader.exec_module(hyb)
    ck = torch.load(ROOT/"models"/FILES[which or MODEL], map_location="cpu", weights_only=True); c = ck["config"]
    mc = dict(c["model_config"]); ch = int(mc.pop("stem_channels", 16))
    net = NetworkFromConfig(SimpleNamespace(model_config=mc, train_patch_size=tuple(c["patch_size"][1:]), train_batch_size=64,
        in_channels=2*ch, model_name="ink", autoconfigure=True, spacing=(1, 1), targets=c["targets"],
        enable_deep_supervision=False, op_dims=2))
    m = hyb.Local3DStem2DUNet(net, input_depth=17, stem_channels=ch)
    m.load_state_dict({k.removeprefix("module."): v for k, v in ck["model"].items()}, strict=True)
    return m.eval().to(dev)
@torch.inference_mode()
def predict(m, vol, dev, tile=128):
    stride = tile//2; bs = max(1, 16*128*128//tile**2)
    z = (vol.shape[0]-17)//2; vol = vol[z:z+17]; h, w = vol.shape[1:]
    out = np.zeros((h, w), np.float32); wt = out.copy()
    g = np.hanning(tile+2)[1:-1]; g = np.outer(g, g).astype(np.float32) + 1e-3
    pos = [(y, x) for y in sorted({*range(0, h-tile+1, stride), h-tile}) for x in sorted({*range(0, w-tile+1, stride), w-tile})]
    for i in range(0, len(pos), bs):
        b = pos[i:i+bs]; x = np.stack([normalize(vol[:, y:y+tile, a:a+tile]) for y, a in b])[:, None]
        r = m(torch.from_numpy(x).to(dev)); r = r["ink"] if isinstance(r, dict) else r
        r = r[0] if isinstance(r, (list, tuple)) else r
        for (y, a), p in zip(b, r.float().sigmoid().cpu().numpy()[:, 0]):
            out[y:y+tile, a:a+tile] += p*g; wt[y:y+tile, a:a+tile] += g
    return out/np.maximum(wt, 1e-6)

if __name__ == "__main__":
    Z, H, W = shape()
    key, team = load_map(KEY, D/"key.tif"), load_map(TEAM, D/"team9um.tif")
    a = key.reshape(-1)[:0]
    cs = np.pad(key, ((1, 0), (1, 0))).cumsum(0, dtype=np.float64).cumsum(1)
    best = max(((cs[y+S, x+S]-cs[y, x+S]-cs[y+S, x]+cs[y, x]), y, x) for y in range(0, H-S, C) for x in range(0, W-S, C))
    _, Y, X = best; print("area", Y, X)
    def chunk(k):
        f = D/f"sv_{k[0]}_{k[1]}.raw"
        try: get(f"{B}{VOL}/0/0/{k[0]}/{k[1]}", f)
        except urllib.error.HTTPError as e:
            if e.code != 404: raise
            return k, 0
        return k, np.frombuffer(f.read_bytes(), np.uint8).reshape(Z, C, C)
    vol = np.zeros((Z, S, S), np.uint8); t = time.time()
    with ThreadPoolExecutor(8) as ex:
        for (r, c), v in ex.map(chunk, [(Y//C+i, X//C+j) for i in range(S//C) for j in range(S//C)]):
            i, j = r*C-Y, c*C-X; vol[:, i:i+C, j:j+C] = v
    print(f"download {time.time()-t:.1f}s, empty {(vol==0).mean():.1%}")
    np.savez_compressed(D/"area.npz", vol=vol, Y=Y, X=X)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"; m = load_model(dev)
    K, TM = key[Y:Y+S, X:X+S], team[Y:Y+S, X:X+S]; truth = K > 127; ok = (vol > 0).any(0)
    print(f"answer key marks {truth.mean():.1%} as ink")
    res = {}
    for name, v in (("forward", vol), ("reverse", vol[::-1])):
        t = time.time(); p = predict(m, v, dev); res[name] = p
        print(f"{name}: {time.time()-t:.1f}s  range {p.min():.2f}-{p.max():.2f}  AUC {auc(p[ok], truth[ok]):.3f}  corr {np.corrcoef(p[ok], K[ok])[0,1]:.3f}")
    print(f"team's published 9um map: AUC {auc(TM[ok], truth[ok]):.3f}  corr {np.corrcoef(TM[ok], K[ok])[0,1]:.3f}")
    np.savez_compressed(D/"pred.npz", **res)
    def u8(a):
        lo, hi = np.percentile(a, (50, 99.5)); return (np.clip((a-lo)/max(hi-lo, 1e-6), 0, 1)*255).astype(np.uint8)
    win = max(res, key=lambda n: auc(res[n][ok], truth[ok]))
    ct = vol[Z//2].astype(np.float32)
    Image.fromarray(np.hstack([u8(ct), u8(res[win]), K.astype(np.uint8)])).save(D/"baseline.png")
    print("best direction", win)
