from common import MINI_RESNET, MINI_RESNET_FOLDED
import numpy as np
import onnx
import onnxruntime as ort

from onnx_parser import load_onnx, ValueRole
from b_in import build_B_in
from b_out import build_B_out
from a_op import build_A_op
from kappa import build_kappa_V
from fold_dce import fold_identity_constants, apply_folding
from ir_to_onnx import ir_to_onnx


def main():
    # ---------- 1. Загружаем исходную модель и IR ----------
    model_orig = onnx.load(MINI_RESNET)
    g = load_onnx(MINI_RESNET)

    V_input    = [v.idx for v in g.values if v.role == ValueRole.INPUT]
    V_init     = [v.idx for v in g.values if v.role == ValueRole.INITIALIZER]
    V_override = [v.idx for v in g.values if v.role == ValueRole.OVERRIDE]
    kappa_V = build_kappa_V(g, V_init, V_override)

    # ---------- 2. Folding ----------
    new_initializers, nodes_to_remove = fold_identity_constants(g, kappa_V, model_orig)
    g2 = apply_folding(g, new_initializers, nodes_to_remove)

    print(f"После folding: nodes={len(g2.nodes)}, values={len(g2.values)}")

    # ---------- 3. Собираем initializer_values: исходные + новые ----------
    from onnx import numpy_helper
    initializer_values = {}
    for t in model_orig.graph.initializer:
        initializer_values[t.name] = numpy_helper.to_array(t)
    for name, arr in new_initializers.items():
        initializer_values[name] = arr

    # ---------- 4. IR -> ONNX ----------
    model_new = ir_to_onnx(g2, initializer_values, opset=13)

    # ---------- 5. Валидация ----------
    onnx.checker.check_model(model_new)
    print("OK: onnx.checker прошёл")

    onnx.save(model_new, MINI_RESNET_FOLDED)
    print("Сохранено: mini_resnet_folded.onnx")

    # ---------- 6. Проверка семантики через ONNX Runtime ----------
    # Загружаем веса исходной модели в PyTorch, чтобы получить эталонный выход
    # (или просто используем ORT на исходной модели — это проще)
    sess_orig = ort.InferenceSession(MINI_RESNET, providers=["CPUExecutionProvider"])
    sess_new  = ort.InferenceSession(MINI_RESNET_FOLDED, providers=["CPUExecutionProvider"])

    np.random.seed(0)
    x = np.random.randn(1, 1, 16, 16).astype(np.float32)

    y_orig = sess_orig.run(None, {"x": x})[0]
    y_new  = sess_new.run(None, {"x": x})[0]

    diff = np.max(np.abs(y_orig - y_new))
    print(f"\nmax abs diff (orig vs folded): {diff:.2e}")
    assert diff < 1e-5, f"семантика изменилась: diff={diff}"

    print("OK: семантика сохранена")


if __name__ == "__main__":
    main()