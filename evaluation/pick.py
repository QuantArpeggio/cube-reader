"""Pick test spots by lottery: a random sheet and a random 512x512 window lying wholly in the judged top third of each scroll."""
import json, re, io, urllib.request, numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from concurrent.futures import ThreadPoolExecutor as T
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; rng=np.random.default_rng(2026)
g=lambda u:urllib.request.urlopen(B+u,timeout=60).read()
def l(p): return [k[len(p):] for k in re.findall(r"<(?:Key|Prefix)>([^<]+)</",g(f"?list-type=2&delimiter=/&prefix={p}").decode()) if k!=p]
t=json.load(open("tests.json"))
for sc in ("PHerc0211","PHerc0306B","PHerc0343","PHerc0800","PHerc1447"):
    vols=sorted(v for v in l(sc+"/volumes/") if re.search(r"-[89]\.\d+um",v) and "vcd3d" not in v); Z={v.split("-")[0]:json.loads(g(f"{sc}/volumes/{v}0/.zarray"))["shape"][0] for v in vols}
    segs=[s for s in l(sc+"/segments/") if s.endswith("/") and s!="raw/" and "dbg" not in s]; rng.shuffle(segs); found=None
    for s in segs:
        p=f"{sc}/segments/{s}"; ink=[k for k in l(p+"ink-detection/") if "reader-v3" in k and k.endswith(".tif")]
        for m in l(p+"mesh/"):
            q=re.match(r"(\d+)-on-(\d+)-([89]\.\d+um)\.tifxyz/",m)
            if not q or q[2] not in Z: continue
            k=[i for i in ink if q[2] in i]
            if not k: continue
            with T(3) as ex: M=[np.asarray(Image.open(io.BytesIO(b)),np.float32) for b in ex.map(lambda c:g(f"{p}mesh/{m}{c}.tif"),"zyx")]
            sca=json.loads(g(f"{p}mesh/{m}meta.json"))["scale"][0]; w=int(512*sca)+2; ok=(M[2]>0)&(M[0]>Z[q[2]]*2/3); H,W=ok.shape
            c=np.pad(ok,((1,0),(1,0))).cumsum(0).cumsum(1)
            if H<=w or W<=w: continue
            full=(c[w:,w:]-c[:-w,w:]-c[w:,:-w]+c[:-w,:-w])==w*w; y=np.argwhere(full)
            if len(y): r,x=y[rng.integers(len(y))]; found=(s,q,k[0],int(r/sca)+1,int(x/sca)+1,len(y)); break
        if found: break
    if not found: print(sc,"no published sheet has a full window in the judged third"); continue
    s,q,k,r,x,nn=found; n="rand_"+sc[5:]; t[n]=dict(dir="data_"+n,scroll=sc,segment=s[:-1],volume=q[2],size=512,key="ink-detection/"+k,team="",sv="",mesh="mesh/"+q[0][:-1],rect=[r,x,512,512]); print(sc,s[:-1],"row",r,"col",x,"choices",nn)
json.dump(t,open("tests.json","w"),indent=1)
