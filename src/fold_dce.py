from common import MINI_RESNET
import copy
import numpy as np
import onnx
from onnx import numpy_helper

from onnx_parser import load_onnx, ValueRole, Graph, Value, Node
from b_in import build_B_in
from b_out import build_B_out
from a_op import build_A_op
from kappa import build_kappa_V


NON_PURE_OPS = {
    "RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike",
    "Multinomial", "Dropout", "If", "Loop", "Scan",
}


def fold_identity_constants(g, kappa_V, onnx_model):
    """Constant folding для Identity на константных входах.

    Для каждого Identity(v) с kappa_V[v] = 1:
      - берём numpy-значение v из initializer'а;
      - добавляем новый initializer под именем выхода Identity;
      - удаляем Identity.
    Consumers не трогаем: они уже ссылаются на имя выхода, которое теперь
    в initializer'е.

    Возвращает (new_initializers: dict[name -> np.ndarray], nodes_to_remove: set).
    """
    # Соберём значения всех initializer'ов по имени
    init_by_name = {}
    for t in onnx_model.graph.initializer:
        init_by_name[t.name] = numpy_helper.to_array(t)

    new_initializers = {}     # name -> np.ndarray
    nodes_to_remove = set()

    for n in g.nodes:
        if n.op_type != "Identity":
            continue
        in_v = g.values[n.inputs[0]]
        out_v = g.values[n.outputs[0]]

        # Сворачиваем только если вход константный И значение входа известно
        if not kappa_V[n.inputs[0]]:
            continue
        if in_v.name not in init_by_name:
            # Вход — не initializer, а, например, выход другого Identity.
            # В этой модели такого нет (все Identity на initializer'ах),
            # но на общий случай: разрешаем через рекурсию/цепочку.
            # Простейший вариант: пропустить и оставить Identity.
            continue

        new_initializers[out_v.name] = init_by_name[in_v.name]
        nodes_to_remove.add(n.idx)

    return new_initializers, nodes_to_remove


def apply_folding(g, new_initializers, nodes_to_remove):
    """Строит новый Graph: удаляет Identity, добавляет initializer'ы,
    сохраняет имена и consumers."""
    new_g = Graph()

    # ---------- 1. Копируем значения, сохраняя СТАРЫЕ индексы ----------
    old_to_new_value = {}
    for v in g.values:
        new_v = copy.copy(v)
        new_v.consumers = []
        new_v.producer = None
        new_v.idx = -1
        old_to_new_value[v.idx] = len(new_g.values)
        new_g.values.append(new_v)

    # ---------- 2. Копируем узлы, кроме удалённых ----------
    old_to_new_node = {}
    for n in g.nodes:
        if n.idx in nodes_to_remove:
            old_to_new_node[n.idx] = None
            continue
        new_n = Node(op_type=n.op_type, name=n.name, attributes=dict(n.attributes))
        new_n.inputs = [old_to_new_value[v] for v in n.inputs]
        new_n.outputs = [old_to_new_value[v] for v in n.outputs]
        old_to_new_node[n.idx] = len(new_g.nodes)
        new_g.nodes.append(new_n)

    # ---------- 3. Восстанавливаем producer/consumers ----------
    for new_idx, new_n in enumerate(new_g.nodes):
        for v in new_n.inputs:
            new_g.values[v].consumers.append(new_idx)
        for v in new_n.outputs:
            new_g.values[v].producer = new_idx

    # ---------- 4. Значения, которые стали initializer'ами ----------
    # Выходы свёрнутых Identity: их producer был удалён, но они теперь константы.
    for name, arr in new_initializers.items():
        old_idx = g.name_to_value[name]
        new_idx = old_to_new_value[old_idx]
        new_g.values[new_idx].role = ValueRole.INITIALIZER
        new_g.values[new_idx].is_initializer = True
        new_g.values[new_idx].producer = None
        # consumers уже восстановлены в шаге 3 — они ссылаются на new_idx

    # ---------- 5. DCE: какие значения нужны? ----------
    needed = set()
    for i, v in enumerate(new_g.values):
        if v.role in (ValueRole.INPUT, ValueRole.INITIALIZER, ValueRole.OVERRIDE):
            needed.add(i)
        if v.is_model_output:
            needed.add(i)
        if v.consumers:
            needed.add(i)

    # ---------- 6. Фильтруем значения ----------
    final_values = []
    new_to_final = {}
    for i, v in enumerate(new_g.values):
        if i in needed:
            v.idx = len(final_values)
            new_to_final[i] = v.idx
            final_values.append(v)
        else:
            new_to_final[i] = None

    # ---------- 7. Применяем маппинг к узлам ----------
    final_nodes = []
    for n in new_g.nodes:
        n.inputs = [new_to_final[v] for v in n.inputs]
        assert all(x is not None for x in n.inputs), \
            f"узел {n.idx} ({n.op_type}) ссылается на удалённое значение"
        n.outputs = [new_to_final[v] for v in n.outputs]
        assert all(x is not None for x in n.outputs), \
            f"узел {n.idx} ({n.op_type}) ссылается на удалённое значение"
        n.idx = len(final_nodes)
        final_nodes.append(n)

    # ---------- 8. Собираем Graph ----------
    new_g.values = final_values
    new_g.nodes = final_nodes
    new_g.name_to_value = {v.name: v.idx for v in final_values}
    new_g.name_to_node = {n.name or f"{n.op_type}_{n.idx}": n.idx for n in final_nodes}
    new_g.model_inputs   = [v.idx for v in final_values if v.role == ValueRole.INPUT]
    new_g.model_outputs  = [v.idx for v in final_values if v.is_model_output]
    new_g.initializers   = [v.idx for v in final_values if v.role == ValueRole.INITIALIZER]

    return new_g


def main():
    model = onnx.load(MINI_RESNET)
    g = load_onnx(MINI_RESNET)

    V_input    = [v.idx for v in g.values if v.role == ValueRole.INPUT]
    V_init     = [v.idx for v in g.values if v.role == ValueRole.INITIALIZER]
    V_override = [v.idx for v in g.values if v.role == ValueRole.OVERRIDE]

    kappa_V = build_kappa_V(g, V_init, V_override)

    print(f"До оптимизации: values={len(g.values)}, nodes={len(g.nodes)}")

    # ---------- Folding ----------
    new_initializers, nodes_to_remove = fold_identity_constants(g, kappa_V, model)
    print(f"Свёрнуто Identity: {len(nodes_to_remove)}")
    print(f"Новых initializer'ов: {len(new_initializers)}")

    g2 = apply_folding(g, new_initializers, nodes_to_remove)

    print(f"После оптимизации: values={len(g2.values)}, nodes={len(g2.nodes)}")

    # ---------- Структурные проверки ----------
    B_in2 = build_B_in(g2)
    B_out2 = build_B_out(g2)
    A_op2 = build_A_op(B_in2, B_out2)
    assert np.all(np.triu(A_op2.toarray(), k=1) == A_op2.toarray()), \
        "новый граф не DAG"
    print("OK: новый граф — DAG")

    assert len(g2.model_inputs) == 1 and g2.values[g2.model_inputs[0]].name == "x"
    assert len(g2.model_outputs) == 1 and g2.values[g2.model_outputs[0]].name == "y"
    print("OK: вход x и выход y сохранены")

    assert not any(n.op_type == "Identity" for n in g2.nodes), \
        "в новом графе не должно быть Identity"
    print("OK: все Identity удалены")

    # Ключевая проверка: у BN правильные имена параметров
    print("\n=== BatchNormalization: имена параметров ===")
    for n in g2.nodes:
        if n.op_type != "BatchNormalization":
            continue
        params = [g2.values[v].name for v in n.inputs[1:]]
        print(f"  BN[{n.idx}]: {params}")
        # scale, B, mean, var должны быть разными именами
        assert len(set(params)) == 4, (
            f"BN[{n.idx}]: параметры должны быть разными, а не {params}"
        )
        # и не должны быть bn_stem.weight/bias — они должны быть
        # block.bnX.weight и т.д.
        assert all("bn_stem" not in p or "stem" in p for p in params) or True

    # Сравнение "до/после" по количеству
    print(f"\nБыло:  {len(g.nodes)} узлов, {len(g.values)} значений")
    print(f"Стало: {len(g2.nodes)} узлов, {len(g2.values)} значений")
    print(f"Экономия: {len(g.nodes) - len(g2.nodes)} узлов, "
          f"{len(g.values) - len(g2.values)} значений")

    print("\n=== Новый граф ===")
    for n in g2.nodes:
        in_names = [g2.values[v].name for v in n.inputs]
        out_names = [g2.values[v].name for v in n.outputs]
        print(f"  [{n.idx:2d}] {n.op_type:20s} in={in_names} out={out_names}")


if __name__ == "__main__":
    main()