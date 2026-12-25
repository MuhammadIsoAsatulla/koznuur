#!/usr/bin/env python3
"""Convert the nine networks for the browser.

    pip install onnx onnxruntime
    python browser/export_onnx.py <out folder>

DR weights are stored in 8 bits per channel, the small networks in 16. Both are
widened to 32 bits when the page loads them. browser/check_parity.py measures
what that costs.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import torch  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from app import config, model_runner as mr  # noqa: E402

OUT = Path(sys.argv[1])


class WithCam(torch.nn.Module):
    """The same number plus the Grad-CAM map. After the last block there is only
    average pooling and one linear layer, so the gradient is weight / (H * W)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        f = self.net.features(x)
        w = self.net.last_linear.weight.view(1, -1, 1, 1) / (f.shape[2] * f.shape[3])
        return self.net.logits(f), torch.relu((f * w).sum(1))


def shrink(model: onnx.ModelProto, bits: int) -> None:
    g, keep, new, nodes = model.graph, [], [], []
    for t in g.initializer:
        a = numpy_helper.to_array(t)
        if t.data_type != TensorProto.FLOAT or a.size < 1024:
            keep.append(t)
        elif bits == 8 and a.ndim >= 2:
            s = np.maximum(np.abs(a.reshape(a.shape[0], -1)).max(1), 1e-12) / 127
            v = np.clip(np.round(a / s.reshape(-1, *[1] * (a.ndim - 1))), -127, 127).astype(np.int8)
            parts = {"_q": v, "_s": s.astype(np.float32), "_z": np.zeros(len(s), np.int8)}
            new += [numpy_helper.from_array(p, t.name + k) for k, p in parts.items()]
            nodes.append(helper.make_node("DequantizeLinear", [t.name + k for k in parts], [t.name], axis=0))
        else:
            new.append(numpy_helper.from_array(a.astype(np.float16), t.name + "_h"))
            nodes.append(helper.make_node("Cast", [t.name + "_h"], [t.name], to=TensorProto.FLOAT))
    old = list(g.node)
    del g.initializer[:], g.node[:]
    g.initializer.extend(keep + new)
    g.node.extend(nodes + old)


def export(net, size: int, name: str, bits: int, outputs=("y",)) -> None:
    path = OUT / f"{name}.onnx"
    with torch.no_grad():
        torch.onnx.export(net.eval(), torch.randn(1, 3, size, size), str(path), input_names=["x"],
                          output_names=list(outputs), opset_version=17, dynamo=False)
    model = onnx.load(str(path))
    shrink(model, bits)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for fold in range(1, 6):
        net = mr._build()
        net.load_state_dict(torch.load(mr._WEIGHTS_DIR / f"model_{fold}.pth", map_location="cpu", weights_only=True))
        cam = fold == 2
        export(WithCam(net) if cam else net, 256, f"dr{fold}", 8, ("y", "cam") if cam else ("y",))
    bundle = json.loads((config.GLAUCOMA_DIR / "bundle.json").read_text("utf-8"))
    for name in ("locator", "segmenter", "classifier"):
        net = torch.jit.load(str(config.GLAUCOMA_DIR / bundle[name]["file"]), map_location="cpu").float()
        export(net, bundle[name]["input"], name, 16)
    gate = json.loads((config.QUALITY_DIR / "retina_gate.json").read_text("utf-8"))
    export(torch.jit.load(str(config.QUALITY_DIR / "retina_gate.pt"), map_location="cpu").float(), gate["input"], "gate", 16)


if __name__ == "__main__":
    main()
