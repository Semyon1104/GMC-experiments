"""Check the exported ONNX model: opset, node list and numerical agreement
between the PyTorch model and ONNX Runtime."""
import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import MINI_RESNET, MINI_RESNET_WEIGHTS
from make_mini_resnet import MiniResNet


def main() -> None:
    m = onnx.load(MINI_RESNET)
    onnx.checker.check_model(m)
    print("opset:", [(op.domain, op.version) for op in m.opset_import])
    print("nodes:", [n.op_type for n in m.graph.node])

    model = MiniResNet()
    model.load_state_dict(torch.load(MINI_RESNET_WEIGHTS))
    model.eval()
    x = torch.randn(1, 1, 16, 16)
    with torch.no_grad():
        y_torch = model(x).numpy()
    sess = ort.InferenceSession(MINI_RESNET, providers=["CPUExecutionProvider"])
    y_onnx = sess.run(None, {"x": x.numpy()})[0]
    diff = float(np.max(np.abs(y_torch - y_onnx)))
    print("max abs diff (torch vs onnxruntime):", diff)
    assert diff < 1e-5


if __name__ == "__main__":
    main()
