"""Load Reader V3 and V4 (Domenico Russo, MIT) with the network code from the Vesuvius Challenge `vesuvius` library."""
import importlib.util, os, sys
from pathlib import Path
from types import SimpleNamespace
import torch
HERE = Path(__file__).resolve().parent
VILLA = Path(os.environ.get("VILLA", HERE/"villa")); WEIGHTS = Path(os.environ.get("WEIGHTS", HERE/"weights"))
def load_model(dev, name):
    src = VILLA/"vesuvius/src"
    if not src.exists(): raise SystemExit(f"villa not found at {VILLA}. Clone it there or set VILLA (see README).")
    f = WEIGHTS/f"{name}.pth"
    if not f.exists(): raise SystemExit(f"missing {f}. Run: sh get_weights.sh or set WEIGHTS (see README).")
    sys.path.insert(0, str(src)); from vesuvius.models.build.build_network_from_config import NetworkFromConfig
    sp = importlib.util.spec_from_file_location("hybrid", src/"vesuvius/ink_detection/models/hybrid_3d2d.py"); hyb = importlib.util.module_from_spec(sp); sp.loader.exec_module(hyb)
    ck = torch.load(f, map_location="cpu", weights_only=True); c = ck["config"]; mc = dict(c["model_config"]); ch = int(mc.pop("stem_channels", 16))
    net = NetworkFromConfig(SimpleNamespace(model_config=mc, train_patch_size=tuple(c["patch_size"][1:]), train_batch_size=c["batch_size"], in_channels=2*ch,
        model_name="ink", autoconfigure=True, spacing=(1, 1), targets=c["targets"], enable_deep_supervision=False, op_dims=2))
    m = hyb.Local3DStem2DUNet(net, input_depth=17, stem_channels=ch); m.load_state_dict({k.removeprefix("module."): v for k, v in ck["model"].items()}, strict=True)
    return m.eval().to(dev)
def load_models(dev): return [load_model(dev, n) for n in ("reader-v3", "reader-v4")]
