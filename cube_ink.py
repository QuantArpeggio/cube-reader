"""Find ink from small 3D cubes, with no unrolled sheet.
For one 256^3 cube (2.4 mm): estimate which way the papyrus layers lie, grow curved
layer-parallel patches through its middle, read each with ink_9um, and return ink
probabilities at 3D positions. Only voxels in that cube are used."""
import os, numpy as np, torch, torch.nn.functional as F
INTEG = float(os.environ.get("INTEG", 5))   # layer-direction smoothing, in 4-voxel steps
FAST = os.environ.get("FAST", "1") == "1"
TAG = "" if INTEG == 1.25 else f"_i{INTEG:g}"
R, HALF, DEPTH = 128, int(os.environ.get("HALF", 112)), 17   # HALF: half the tile width
def _g(s, d=0):
    r = int(3*s+.5); x = torch.arange(-r, r+1, dtype=torch.float32); k = torch.exp(-x*x/(2*s*s)); k /= k.sum()
    return -x/(s*s)*k if d else k
def _conv(v, ks):
    for ax, k in enumerate(ks):
        sh = [1, 1, 1, 1, 1]; sh[2+ax] = len(k); p = [0]*3; p[ax] = len(k)//2
        v = F.conv3d(v, k.to(v.device).view(sh), padding=p)
    return v
def normals(cube, grad=1.0, integ=INTEG):
    """Unit layer normals (z,y,x) on a quarter-resolution grid. cube: float tensor [256]^3."""
    v = F.avg_pool3d(cube[None, None], 2)
    G = [_conv(v, [_g(grad, int(a == i)) for a in range(3)]) for i in range(3)]
    J = [_conv(F.avg_pool3d(G[i]*G[j], 2), [_g(integ)]*3)[0, 0] for i, j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
    T = torch.stack([torch.stack([J[0],J[3],J[4]],-1), torch.stack([J[3],J[1],J[5]],-1), torch.stack([J[4],J[5],J[2]],-1)], -2)
    T = T/(T.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]+1e-6)
    for _ in range(5):
        T = T@T; T = T/(T.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]+1e-12)
    i = T.diagonal(dim1=-2, dim2=-1).argmax(-1)
    n = torch.gather(T, -1, i[..., None, None].expand(*i.shape, 3, 1))[..., 0]
    return n/(n.norm(dim=-1, keepdim=True)+1e-9), T
def sample(vol, p, mode="bilinear"):
    """vol [C,D,H,W]; p [...,3] zyx in units of vol voxels."""
    s = torch.tensor(vol.shape[1:], device=p.device, dtype=torch.float32)
    q = ((2*p+1)/s-1).flip(-1); sh = q.shape[:-1]
    return F.grid_sample(vol[None], q.reshape(1, 1, 1, -1, 3), mode=mode, align_corners=False)[0].reshape(vol.shape[0], *sh)
_f = {}
def _integrate(gu, gv):
    """Least-squares height from slopes (mirrored so edges are free)."""
    B, N, _ = gu.shape; dev = gu.device
    if N not in _f:
        w = 2*np.pi*np.fft.fftfreq(2*N); a, b = np.meshgrid(w, w, indexing="ij"); d = a*a+b*b; d[0, 0] = 1
        _f[N] = [torch.tensor(t, dtype=torch.float32) for t in (a, b, d)]
    a, b, d = _f[N]; gu, gv = gu.cpu(), gv.cpu()
    U = torch.cat([torch.cat([gu, gu.flip(2)], 2), torch.cat([-gu.flip(1), -gu.flip((1, 2))], 2)], 1)
    V = torch.cat([torch.cat([gv, -gv.flip(2)], 2), torch.cat([gv.flip(1), -gv.flip((1, 2))], 2)], 1)
    H = (-1j*a*torch.fft.fft2(U)-1j*b*torch.fft.fft2(V))/d; H[:, 0, 0] = 0
    h = torch.fft.ifft2(H).real[:, :N, :N]; c = N//2
    return (h-h[:, c-1:c+1, c-1:c+1].mean((1, 2), keepdim=True)).to(dev)
def patches(cube, offsets, sign_ref, iters=int(os.environ.get("ITERS", 6))):
    """Curved patches through the cube centre, shifted by `offsets` along the layer normal."""
    dev = cube.device; n, T = normals(cube)
    m = T[30:34, 30:34, 30:34].mean((0, 1, 2)); n0 = torch.linalg.eigh(m.cpu())[1][:, -1].to(dev)
    if (n0*sign_ref).sum() < 0: n0 = -n0
    z = torch.tensor([1., 0, 0], device=dev); e1 = z-(z@n0)*n0
    if e1.norm() < .2: e1 = torch.tensor([0, 1., 0], device=dev); e1 = e1-(e1@n0)*n0
    e1 = e1/e1.norm(); e2 = torch.linalg.cross(e1, n0); e2 = e2/e2.norm()
    st = 4; t = (torch.arange(2*HALF//st, device=dev)*st+st/2-HALF).float(); u, v = torch.meshgrid(t, t, indexing="ij")
    base = R-.5+u[..., None]*e1+v[..., None]*e2; off = offsets.view(-1, 1, 1); h = torch.zeros(len(offsets), *u.shape, device=dev)
    N = T.permute(3, 4, 0, 1, 2).reshape(9, *T.shape[:3])
    for _ in range(iters):
        p = base+(h+off)[..., None]*n0
        t9 = sample(N, (p-1.5)/4).permute(1, 2, 3, 0).reshape(*p.shape[:-1], 3, 3)
        k = (t9@n0); k = k/(k.norm(dim=-1, keepdim=True)+1e-9); c = (k@n0).clamp(min=.35)
        h = _integrate((-(k@e1)/c).clamp(-2, 2)*st, (-(k@e2)/c).clamp(-2, 2)*st).clamp(-40, 40)
    up = lambda a: F.interpolate(a, size=(2*HALF, 2*HALF), mode="bilinear", align_corners=False)
    p = up((base+(h+off)[..., None]*n0).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    k = up(k.permute(0, 3, 1, 2)).permute(0, 2, 3, 1); k = k/(k.norm(dim=-1, keepdim=True)+1e-9)
    return p, k
def norm_batch(x):
    f = x.flatten(1); s = f.sort(1).values; L = f.shape[1]-1
    q = lambda a, t: a[:, int(round(t*L))][:, None]
    lo, hi = q(s, .01), q(s, .99); f = f.clamp(lo, hi); m = q(s, .5)
    d = 1.4826*q((f-m).abs().sort(1).values, .5)
    d = torch.where(d > 1e-6, d, f.std(1, keepdim=True).clamp(min=1e-6))
    return ((f-m)/d).view_as(x)
@torch.inference_mode()
def read_cube(model, cube, offsets, sign_ref):
    """-> positions [K,128,128,3] (zyx in the cube) and ink probability [K,128,128]."""
    p, k = patches(cube, offsets, sign_ref)
    d = torch.arange(DEPTH, device=cube.device).float()-(DEPTH-1)/2
    x = sample(cube[None], p[:, None]+d[None, :, None, None, None]*k[:, None])[0]
    out = []; models = model if isinstance(model, (list, tuple)) else [model]
    for b in norm_batch(x)[:, None].split(max(1, 8*128*128//(2*HALF)**2)):
        with torch.autocast(b.device.type, torch.float16, enabled=b.device.type != "cpu" and FAST): rs = [m(b) for m in models]
        rs = [r["ink"] if isinstance(r, dict) else r for r in rs]; rs = [r[0] if isinstance(r, (list, tuple)) else r for r in rs]
        out.append(sum(r.float().sigmoid()[:, 0] for r in rs)/len(rs))
    return p, k, torch.cat(out)
