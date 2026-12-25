"""Start at one point in a scroll scan, follow that papyrus layer from cube to cube, and save the ink laid out flat.

  python peek.py --volume <level-0 zarr, URL or folder> --centre centre.npy --at Z Y X --out ink.png [--rows 2 --cols 6]

No mesh is needed. This is a viewing tool: scan.py does not use it. Each step is 96 voxels; a density profile through the
layer keeps the walk from slipping onto a neighbouring layer, but it can still slip where layers are crushed together."""
import argparse, time
import numpy as np, torch, cube_ink as ci
STEP=96; H=ci.HALF; dev="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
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
            with torch.inference_mode(),torch.autocast(dev,torch.float16,enabled=dev!="cpu"):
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

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volume",required=True); p.add_argument("--centre",required=True); p.add_argument("--at",type=float,nargs=3,required=True,metavar=("Z","Y","X")); p.add_argument("--out",required=True)
    p.add_argument("--rows",type=int,default=2,help="steps up and down"); p.add_argument("--cols",type=int,default=6,help="steps left and right"); p.add_argument("--cache")
    a=p.parse_args(); from PIL import Image; from scan import Volume; from readers import load_models
    ce=np.load(a.centre); V=Volume(a.volume,a.cache,keep=300); t=time.time()
    if not ce[:,0].min()-300<=a.at[0]<=ce[:,0].max()+300: raise SystemExit("the centre file does not cover this z; rerun centre_line.py for it")
    inw=lambda c:np.array([0,np.interp(c[0],ce[:,0],ce[:,1])-c[1],np.interp(c[0],ce[:,0],ce[:,2])-c[2]])
    T=follow(V,a.at,inw,a.rows,a.cols,load_models(dev))
    if not T: raise SystemExit("could not start here: the point is outside the papyrus or too close to the edge of the scan")
    A=mosaic(T,a.rows,a.cols); Image.fromarray((np.clip((A-.25)/.5,0,1)*255).astype(np.uint8)).save(a.out)
    print(f"{len(T)} of {(2*a.rows+1)*(2*a.cols+1)} steps followed in {time.time()-t:.0f}s, saved {a.out}")
if __name__=="__main__": main()
