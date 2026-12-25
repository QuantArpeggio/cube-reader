import sys,numpy as np,scan,follow as f
from baseline import D,CFG
from scipy.spatial import cKDTree
q=np.load(D/"geom.npz"); P,n=q["P"],q["n"]; ce=np.load(D/"centre.npy"); V=scan.Volume((D/"vol_url.txt").read_text(),D/"raw",keep=300)
G=P[:,::3,::3].reshape(3,-1).T; N=n[:,::3,::3].reshape(3,-1).T; tr=cKDTree(G)
inw=lambda c:np.array([0,np.interp(c[0],ce[:,0],ce[:,1])-c[1],np.interp(c[0],ce[:,0],ce[:,2])-c[2]])
for x0 in (P.shape[2]//3,2*P.shape[2]//3):
    for snap in (True,False):
        T=f.follow(V,P[:,P.shape[1]//2,x0],inw,1,10,snap=snap); e={}
        for (r,c),t in T.items():
            d,i=tr.query(t["p"][112,112]); h=((t["p"][112,112]-G[i])*N[i]).sum()
            if np.sqrt(max(d*d-h*h,0))<8: e[r,c]=h
        print(CFG["scroll"],x0,"snap" if snap else "none","tiles",len(e),"|err|<6:",f"{np.mean(np.abs(list(e.values()))<6):.0%}","row0:",[round(float(e[0,c])) if (0,c) in e else None for c in range(-10,11)],flush=True)
