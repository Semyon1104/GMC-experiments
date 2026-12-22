from common import G2_REGION_MATRICES, MINI_RESNET, MINI_RESNET_ELIMINATED
import pickle
import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto

from onnx_parser import load_onnx, ValueRole, Graph, Value, Node


def eliminate_region(g2, region_data, initializers):
    region_nodes = region_data["nodes"]
    assert len(region_nodes) == 2

    conv_node = g2.nodes[region_nodes[0]]
    bn_node   = g2.nodes[region_nodes[1]]

    assert conv_node.op_type == "Conv"
    assert bn_node.op_type == "BatchNormalization"

    # ---------- 1. Вес Conv (по ИМЕНИ, а не по индексу) ----------
    W_conv = initializers[g2.values[conv_node.inputs[1]].name]
    if len(conv_node.inputs) > 2:
        b_conv = initializers[g2.values[conv_node.inputs[2]].name]
    else:
        b_conv = None

    # ---------- 2. Коэффициенты BN ----------
    scale = initializers[g2.values[bn_node.inputs[1]].name]
    B     = initializers[g2.values[bn_node.inputs[2]].name]
    mean  = initializers[g2.values[bn_node.inputs[3]].name]
    var   = initializers[g2.values[bn_node.inputs[4]].name]
    eps   = bn_node.attributes.get("epsilon", 1e-5)

    a = scale / np.sqrt(var + eps)
    b_bn = B - a * mean

    # ---------- 3. Новый вес и bias ----------
    W_new = W_conv * a.reshape(-1, 1, 1, 1)
    if b_conv is not None:
        b_new = a * b_conv + b_bn
    else:
        b_new = b_bn

    return W_new, b_new, {
        "conv_node": conv_node,
        "bn_node": bn_node,
        "a": a,
        "b_bn": b_bn,
        "W_conv": W_conv,
        "b_conv": b_conv,
    }


def build_eliminated_graph(g2, region_data, W_new, b_new, initializers, model_orig):
    """Строит новый Graph: Conv -> BN заменяется на один Conv' с W_new, b_new.

    Conv' ВСТАВЛЯЕТСЯ на место первого узла региона (а не в конец),
    чтобы сохранить топологический порядок.
    """
    region_nodes = region_data["nodes"]
    region_set = set(region_nodes)
    conv_node = g2.nodes[region_nodes[0]]
    bn_node   = g2.nodes[region_nodes[1]]
    insert_pos = min(region_nodes)

    new_g = Graph()

    # ---------- 1. Значения: копируем, пропуская внутреннее v и старые initializer'ы ----------
    skip_value_names = {
        g2.values[conv_node.inputs[1]].name,   # W_conv
        g2.values[bn_node.inputs[1]].name,     # scale
        g2.values[bn_node.inputs[2]].name,     # B
        g2.values[bn_node.inputs[3]].name,     # mean
        g2.values[bn_node.inputs[4]].name,     # var
    }
    old_to_new_value = {}
    for v in g2.values:
        if v.idx == conv_node.outputs[0]:
            old_to_new_value[v.idx] = None
            continue
        if v.role == ValueRole.INITIALIZER and v.name in skip_value_names:
            old_to_new_value[v.idx] = None
            continue
        new_v = Value(
            name=v.name, idx=len(new_g.values),
            producer=None, consumers=[], shape=v.shape, dtype=v.dtype, role=v.role,
            is_model_input=v.is_model_input, is_model_output=v.is_model_output,
            is_initializer=v.is_initializer,
        )
        old_to_new_value[v.idx] = new_v.idx
        new_g.values.append(new_v)
        new_g.name_to_value[v.name] = new_v.idx

    # ---------- 2. Новые initializer'ы для Conv' ----------
    new_W_name = f"{conv_node.name or 'Conv'}_folded_W"
    new_b_name = f"{conv_node.name or 'Conv'}_folded_B"
    for name, arr in [(new_W_name, W_new), (new_b_name, b_new)]:
        new_v = Value(
            name=name, idx=len(new_g.values),
            role=ValueRole.INITIALIZER, is_initializer=True,
            dtype=TensorProto.FLOAT, shape=list(arr.shape),
        )
        new_g.values.append(new_v)
        new_g.name_to_value[name] = new_v.idx
        initializers[name] = arr

    # ---------- 3. Узлы: копируем, кроме region_set; Conv' вставляем на insert_pos ----------
    # Сначала подготовим список «нерегиональных» узлов
    other_nodes = [n for n in g2.nodes if n.idx not in region_set]

    # Строим новый порядок: всё, что было ДО insert_pos, потом Conv', потом всё остальное
    old_order = [n for n in g2.nodes if n.idx not in region_set]
    # insert_pos — это старый индекс; в новом списке other_nodes порядок сохраняется,
    # но позиция для Conv' — это количество других узлов с old_idx < insert_pos.
    before = [n for n in other_nodes if n.idx < insert_pos]
    after  = [n for n in other_nodes if n.idx >= insert_pos]
    ordered = before + [None] + after     # None — место для Conv'

    # ---------- 4. Создаём узлы в нужном порядке ----------
    old_to_new_node = {}
    for old_n in ordered:
        if old_n is None:
            # это место для Conv'
            folded = Node(
                op_type="Conv",
                name=(conv_node.name or "Conv") + "_folded",
                attributes=dict(conv_node.attributes),
            )
            folded.inputs = [
                old_to_new_value[conv_node.inputs[0]],       # X
                new_g.name_to_value[new_W_name],
                new_g.name_to_value[new_b_name],
            ]
            folded.outputs = [old_to_new_value[bn_node.outputs[0]]]
            folded.idx = len(new_g.nodes)
            new_g.nodes.append(folded)
        else:
            new_n = Node(op_type=old_n.op_type, name=old_n.name,
                         attributes=dict(old_n.attributes))
            new_n.inputs = [old_to_new_value[v] for v in old_n.inputs
                            if old_to_new_value[v] is not None]
            new_n.outputs = [old_to_new_value[v] for v in old_n.outputs
                             if old_to_new_value[v] is not None]
            new_n.idx = len(new_g.nodes)
            old_to_new_node[old_n.idx] = new_n.idx
            new_g.nodes.append(new_n)

    # ---------- 5. Восстанавливаем producer/consumers ----------
    for idx, n in enumerate(new_g.nodes):
        n.idx = idx
        for v in n.inputs:
            new_g.values[v].consumers.append(idx)
        for v in n.outputs:
            new_g.values[v].producer = idx

    # ---------- 6. model_inputs / model_outputs / initializers ----------
    new_g.model_inputs   = [v.idx for v in new_g.values if v.role == ValueRole.INPUT]
    new_g.model_outputs  = [v.idx for v in new_g.values if v.is_model_output]
    new_g.initializers   = [v.idx for v in new_g.values if v.role == ValueRole.INITIALIZER]

    return new_g, initializers


def ir_to_onnx(g, initializer_values, opset=13):
    """Собирает onnx.ModelProto из Graph (упрощённая версия)."""
    from ir_to_onnx import ir_to_onnx as _ir_to_onnx
    return _ir_to_onnx(g, initializer_values, opset)


def main():
    # ---------- 1. Загружаем g2 и регион ----------
    with open(G2_REGION_MATRICES, "rb") as f:
        data = pickle.load(f)

    g2 = data["graph"]
    regions = data["regions"]
    assert len(regions) == 1, "ожидается ровно один регион"
    comp_id, region_data = next(iter(regions.items()))

    model_orig = onnx.load(MINI_RESNET)

    # ---------- 2. initializer_values (все) ----------
    initializers = {}
    for t in model_orig.graph.initializer:
        initializers[t.name] = numpy_helper.to_array(t)

    # Для g2 initializer'ы — это 17 значений: исходные 7 + 10 новых (Identity-выходы)
    # Возьмём их из model_orig по имени (они там есть, потому что Identity свёрнуты
    # в initializer'ы на шаге 9)
    for v in g2.values:
        if v.role == ValueRole.INITIALIZER and v.name not in initializers:
            # значение уже есть в model_orig как initializer? нет — это новый
            # (выход Identity). Возьмём из new_initializers (шаг 9).
            pass

    # На самом деле, в g2 все 17 initializer'ов уже есть в model_orig
    # (7 исходных + 10 новых, потому что step9 добавил их в model_orig? нет, не добавил)
    # Поэтому — пересчитаем folding заново.
    from fold_dce import fold_identity_constants, apply_folding
    from kappa import build_kappa_V
    from onnx_parser import load_onnx

    g1 = load_onnx(MINI_RESNET)
    V_init = [v.idx for v in g1.values if v.role == ValueRole.INITIALIZER]
    V_override = [v.idx for v in g1.values if v.role == ValueRole.OVERRIDE]
    kappa = build_kappa_V(g1, V_init, V_override)
    new_inits, nodes_to_remove = fold_identity_constants(g1, kappa, model_orig)
    initializers.update(new_inits)

    # ---------- 3. Elimination ----------
    W_new, b_new, info = eliminate_region(g2, region_data, initializers)

    print("=== Elimination ===")
    print(f"Регион: {[g2.nodes[i].op_type for i in region_data['nodes']]}")
    print(f"Исключаем внутреннее значение: {g2.values[info['conv_node'].outputs[0]].name}")
    print(f"Старый вес Conv:  {info['W_conv'].shape}")
    print(f"Новый вес Conv:   {W_new.shape}")
    print(f"a (BN scale):     {info['a'].shape}, диапазон [{info['a'].min():.4f}, {info['a'].max():.4f}]")
    print(f"b_bn (BN shift):  {info['b_bn'].shape}")

    # ---------- 4. Строим g3 ----------
    g3, initializers = build_eliminated_graph(
        g2, region_data, W_new, b_new, initializers, model_orig
    )

    print(f"\nДо elimination:  nodes={len(g2.nodes)}, values={len(g2.values)}")
    print(f"После elimination: nodes={len(g3.nodes)}, values={len(g3.values)}")

    # ---------- 5. Валидация ----------
    from b_in import build_B_in
    from b_out import build_B_out
    from a_op import build_A_op
    B_in3 = build_B_in(g3)
    B_out3 = build_B_out(g3)
    A_op3 = build_A_op(B_in3, B_out3)
    assert np.all(np.triu(A_op3.toarray(), k=1) == A_op3.toarray())
    print("OK: g3 — DAG")

    # Проверка: BN исчез, Conv остался
    ops = [n.op_type for n in g3.nodes]
    n_bn_before = sum(1 for n in g2.nodes if n.op_type == "BatchNormalization")
    n_bn_after = sum(1 for n in g3.nodes if n.op_type == "BatchNormalization")
    assert n_bn_after == n_bn_before - 1, \
        f"BN должно стать на 1 меньше: было {n_bn_before}, стало {n_bn_after}"
    print(f"OK: BatchNormalization: было {n_bn_before}, стало {n_bn_after} "
          f"(свёрнут только BN[1], остальные вне региона)")
    assert ops.count("Conv") == 3, f"должно быть 3 Conv, а не {ops.count('Conv')}"
    print("OK: 3 Conv (stem, conv1, conv2)")

    # ---------- 6. Семантика через ONNX Runtime ----------
    from ir_to_onnx import ir_to_onnx as _ir_to_onnx

    model_new = _ir_to_onnx(g3, initializers, opset=13)
    onnx.checker.check_model(model_new)
    onnx.save(model_new, MINI_RESNET_ELIMINATED)

    import onnxruntime as ort
    sess_orig = ort.InferenceSession(MINI_RESNET, providers=["CPUExecutionProvider"])
    sess_new  = ort.InferenceSession(MINI_RESNET_ELIMINATED, providers=["CPUExecutionProvider"])

    np.random.seed(0)
    x = np.random.randn(1, 1, 16, 16).astype(np.float32)

    y_orig = sess_orig.run(None, {"x": x})[0]
    y_new  = sess_new.run(None, {"x": x})[0]

    diff = np.max(np.abs(y_orig - y_new))
    print(f"\nmax abs diff (orig vs eliminated): {diff:.2e}")
    assert diff < 1e-5, f"семантика изменилась: diff={diff}"
    print("OK: семантика сохранена")

    print("\nСохранено: mini_resnet_eliminated.onnx (открой в Netron)")


if __name__ == "__main__":
    main()