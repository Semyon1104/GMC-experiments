from common import MINI_RESNET
from onnx_parser import load_onnx


def build_numbering(g):
    """Строит явные отображения и обратные массивы для шага 4."""

    # ---------- value_to_idx / idx_to_value ----------
    value_to_idx: dict[str, int] = {v.name: v.idx for v in g.values}
    idx_to_value = list(g.values)

    # ---------- op_to_idx / idx_to_op ----------
    # У ONNX-узла нет числового id, только имя (часто пустое).
    # Поэтому op_to_idx — это "имя узла -> индекс".
    # Для узлов без имени используем синтетическое "op_type_idx".
    op_to_idx: dict[str, int] = {}
    idx_to_op = list(g.nodes)

    for n in g.nodes:
        key = n.name if n.name else f"{n.op_type}_{n.idx}"
        if key in op_to_idx:
            raise ValueError(f"Дублирующееся имя узла: {key!r}")
        op_to_idx[key] = n.idx

    return value_to_idx, op_to_idx, idx_to_value, idx_to_op


def check_numbering(g, value_to_idx, op_to_idx, idx_to_value, idx_to_op):
    """Проверяет согласованность нумерации."""

    # 1. Размеры совпадают
    assert len(value_to_idx) == len(g.values) == len(idx_to_value), \
        "value_to_idx / g.values / idx_to_value рассинхронизированы"
    assert len(op_to_idx) == len(g.nodes) == len(idx_to_op), \
        "op_to_idx / g.nodes / idx_to_op рассинхронизированы"

    # 2. value_to_idx — обратное к idx_to_value
    for i, v in enumerate(idx_to_value):
        assert v.idx == i, f"idx_to_value[{i}].idx = {v.idx}, ожидалось {i}"
        assert value_to_idx[v.name] == i, \
            f"value_to_idx[{v.name!r}] = {value_to_idx[v.name]}, ожидалось {i}"

    # 3. op_to_idx — обратное к idx_to_op
    for i, n in enumerate(idx_to_op):
        assert n.idx == i, f"idx_to_op[{i}].idx = {n.idx}, ожидалось {i}"
        key = n.name if n.name else f"{n.op_type}_{n.idx}"
        assert op_to_idx[key] == i, \
            f"op_to_idx[{key!r}] = {op_to_idx[key]}, ожидалось {i}"

    # 4. Каждый producer/consumer — валидный индекс
    for v in g.values:
        if v.producer is not None:
            assert 0 <= v.producer < len(g.nodes), \
                f"Value {v.name!r}: producer={v.producer} вне диапазона"
        for c in v.consumers:
            assert 0 <= c < len(g.nodes), \
                f"Value {v.name!r}: consumer={c} вне диапазона"

    # 5. Каждый input/output узла — валидный индекс Value
    for n in g.nodes:
        for vidx in n.inputs + n.outputs:
            assert 0 <= vidx < len(g.values), \
                f"Node {n.idx} ({n.op_type}): vidx={vidx} вне диапазона"

    print("OK: нумерация согласована")


def main():
    g = load_onnx(MINI_RESNET)

    value_to_idx, op_to_idx, idx_to_value, idx_to_op = build_numbering(g)

    print(f"Значений: {len(idx_to_value)}, узлов: {len(idx_to_op)}")
    print()

    # ---------- Демонстрация ----------
    print("=== value_to_idx (первые 5) ===")
    for name, i in list(value_to_idx.items()):
        print(f"  {name!r:40s} -> {i}")

    print("\n=== op_to_idx (первые 5) ===")
    for name, i in list(op_to_idx.items()):
        print(f"  {name!r:40s} -> {i}")

    print("\n=== idx_to_value[29] ===")
    v = idx_to_value[29]
    print(f"  {v.name!r} role={v.role.value} shape={v.shape}")

    print("\n=== idx_to_op[10] ===")
    n = idx_to_op[10]
    print(f"  {n.op_type} in={n.inputs} out={n.outputs}")

    # ---------- Проверки ----------
    check_numbering(g, value_to_idx, op_to_idx, idx_to_value, idx_to_op)

    x_idx = value_to_idx["x"]

    # Найдём узел Conv по индексу, а не по синтетическому имени
    conv_idx = 10  # мы знаем, что Conv — это узел 10
    assert idx_to_op[conv_idx].op_type == "Conv"

    # Либо найдём его по реальному имени:
    conv_name = idx_to_op[conv_idx].name
    print(f"\nConv node: idx={conv_idx}, name={conv_name!r}")
    print(f"op_to_idx[{conv_name!r}] = {op_to_idx[conv_name]}")
    assert op_to_idx[conv_name] == conv_idx

    print(f"\nB_in[{x_idx}, {conv_idx}] = 1   # x -> Conv")


if __name__ == "__main__":
    main()