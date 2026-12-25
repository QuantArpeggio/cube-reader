"""Sheet follower, a VIEWING AID only: walk along one papyrus layer from a start point and lay the ink out flat.
follow(V, start, inward_fn, rows, cols, model=None, snap=True) -> dict tile (r,c) -> (patch points, ink)"""
import numpy as np, torch, cube_ink as ci
from scipy.ndimage import gaussian_filter1d
STEP=96; H=ci.HALF; dev="mps"
def tile(V,pos,ref,off=0.):
    c=np.round(pos).astype(int); u=torch.from_numpy(V.read(c-128).astype(np.float32)).to(dev)
    r=torch.tensor(np.asarray(ref),dtype=torch.float32,device=dev); d0=float(np.dot(pos-c,ref/np.linalg.norm(ref)))+off
    p,k=ci.patches(u,torch.tensor([d0],dtype=torch.float32,device=dev),r)
    return c,u,p,k
def profile(u,p,k,m=14):
    d=torch.arange(-m,m+1,device=dev).float(); s=slice(H-48,H+48,4)
    x=ci.sample(u[None],p[0,s,s][None]+d[:,None,None,None]*k[0,s,s][None])[0].mean((1,2)).cpu().numpy(); return x
def corr(a,b): a=a-a.mean();b=b-b.mean(); return float((a*b).sum()/(np.sqrt((a*a).sum()*(b*b).sum())+1e-6))
def shift(tpl,x,m=14,w=9,mx=3):
    c=[corr(tpl[m-w:m+w+1],x[m-w+s:m+w+1+s]) for s in range(-mx,mx+1)]; i=int(np.argmax(c)); return i-mx,c[i]
def follow(V,start,inward,rows,cols,model=None,snap=True,offs=(0.,)):
    T={}; order=[(0,0,None)]+[(0,s*c,(0,s*(c-1))) for s in(1,-1) for c in range(1,cols+1)]
    order+=[(s*r,c,(s*(r-1),c)) for r in range(1,rows+1) for s in(1,-1) for c in range(-cols,cols+1)]
    for r,c,par in order:
        if par is None: pos,ref,tpl=np.asarray(start,float),inward(np.asarray(start,float)),None
        else:
            if par not in T: continue
            a=T[par]; i,j=H+STEP*(r-par[0]),H+STEP*(c-par[1]); pos=a["p"][i,j].astype(float); ref=a["k"][i,j].astype(float); tpl=a["tpl"]
        if (pos<130).any() or (pos>np.array(V.shape)-130).any(): continue
        cc,u,p,k=tile(V,pos,ref)
        if float((u>0).float().mean())<.7: continue
        x=profile(u,p,k); q=1.
        if tpl is not None and snap:
            s,q=shift(tpl,x)
            if s: cc,u,p,k=tile(V,pos,ref,float(s)); x=profile(u,p,k)
            tpl=.85*tpl+.15*x
        elif tpl is None: tpl=x
        ink=None
        if model is not None:
            d=torch.arange(17,device=dev).float()-8; o=torch.tensor(offs,device=dev)[:,None,None,None]
            pts=p+o*k; y=ci.norm_batch(ci.sample(u[None],pts[:,None]+d[None,:,None,None,None]*k[:,None])[0])
            with torch.inference_mode(),torch.autocast(dev,torch.float16):
                z=0
                for m in (model if isinstance(model,(list,tuple)) else [model]):
                    g=m(y[:,None]); g=g["ink"] if isinstance(g,dict) else g; g=g[0] if isinstance(g,(list,tuple)) else g; z=z+g.float().sigmoid()[:,0]
            ink=(z/(len(model) if isinstance(model,(list,tuple)) else 1)).mean(0).cpu().numpy()
        T[r,c]=dict(p=(p[0].cpu().numpy()+cc-128),k=k[0].cpu().numpy(),tpl=tpl,q=q,ink=ink)
    return T
def mosaic(T,rows,cols):
    h,w=(2*rows*STEP+2*H,2*cols*STEP+2*H); A=np.zeros((h,w),np.float32);B=A+1e-6; g=np.hanning(2*H+2)[1:-1]; g=g[:,None]*g
    for (r,c),t in T.items():
        s=np.s_[(r+rows)*STEP:(r+rows)*STEP+2*H,(c+cols)*STEP:(c+cols)*STEP+2*H]; A[s]+=t["ink"]*g; B[s]+=g
    return np.where(B>1e-3,A/B,0)
