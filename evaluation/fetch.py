import time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from baseline import D
q = np.load(D/"geom.npz"); C = int(q["C"]); V = (D/"vol_url.txt").read_text(); O = D/"raw"; O.mkdir(exist_ok=True)
c = q["P"][:, ::16, ::16].reshape(3, -1).T
need = sorted(map(tuple, q["need"]), key=lambda k: np.abs(c-(np.array(k)+.5)*C).max(1).min())
def one(k):
    f = O/("_".join(map(str, k))+".raw")
    if f.exists(): return
    for t in range(4):
        try: b = urllib.request.urlopen(V+"/"+"/".join(map(str, k)), timeout=60).read(); break
        except urllib.error.HTTPError as e:
            if e.code == 404: b = b""; break
        except Exception: pass
        time.sleep(1+t)
    else: raise RuntimeError(f"failed {k}")
    p = f.with_suffix(".part"); p.write_bytes(b); p.rename(f)
t = time.time()
with ThreadPoolExecutor(12) as ex: list(ex.map(one, need))
print("done", len(need), round(time.time()-t), "s")
