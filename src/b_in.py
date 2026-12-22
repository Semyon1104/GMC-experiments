from common import MINI_RESNET
import numpy as np
from scipy.sparse import csr_matrix

from onnx_parser import load_onnx


def build_B_in(g) -> csr_matrix:
    """B_in[v, o] = 1 iff value v is input to node o."""
    nV, nO = len(g.values), len(g.nodes)

    rows, cols = [], []
    for n in g.nodes:                 # n.idx — столбец
        for vidx in n.inputs:         # vidx — строка
            rows.append(vidx)
            cols.append(n.idx)

    B_in = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(nV, nO),
    )
    return B_in
def print_B_in_table(g, B_in, max_rows=None, max_cols=None):
    """Печатает B_in как таблицу с именами строк (Value) и столбцов (Node)."""
    nV, nO = B_in.shape

    # Заголовок столбцов: короткие имена узлов
    def col_name(j):
        n = g.nodes[j]
        name = n.name if n.name else f"{n.op_type}_{j}"
        # сократим длинные имена
        if len(name) > 10:
            name = name[:9] + "…"
        return f"{j}:{name}"

    def row_name(i):
        v = g.values[i]
        name = v.name
        if len(name) > 18:
            name = name[:17] + "…"
        return f"{i}:{name}"

    rows_to_show = range(nV) if max_rows is None else range(min(nV, max_rows))
    cols_to_show = range(nO) if max_cols is None else range(min(nO, max_cols))

    # Заголовок
    header = " " * 22 + "".join(f"{col_name(j):<12}" for j in cols_to_show)
    print(header)
    print("-" * len(header))

    # Строки
    B_in_dense = B_in.toarray()
    for i in rows_to_show:
        line = f"{row_name(i):<22}"
        for j in cols_to_show:
            line += f"{'1' if B_in_dense[i, j] else '.':<12}"
        print(line)

def main():
    g = load_onnx(MINI_RESNET)
    B_in = build_B_in(g)

    print(f"B_in: shape={B_in.shape}, nnz={B_in.nnz}")
    print(f"     ожидаем shape=(31, 23), nnz={sum(len(n.inputs) for n in g.nodes)}")

    # ---------- Инварианты ----------
    # 1. Размер
    assert B_in.shape == (len(g.values), len(g.nodes))

    # 2. nnz = сумма длин inputs по всем узлам
    expected_nnz = sum(len(n.inputs) for n in g.nodes)
    assert B_in.nnz == expected_nnz, \
        f"nnz={B_in.nnz}, ожидалось {expected_nnz}"

    # 3. Каждый n.inputs отражён в B_in
    for n in g.nodes:
        for vidx in n.inputs:
            assert B_in[vidx, n.idx] == 1, \
                f"B_in[{vidx}, {n.idx}] должен быть 1 ({g.values[vidx].name} -> {n.op_type})"

    # 4. Никаких лишних единиц
    coo = B_in.tocoo()
    for i, j in zip(coo.row, coo.col):
        assert i in g.nodes[j].inputs, \
            f"B_in[{i}, {j}] = 1, но {g.values[i].name} не входит в {g.nodes[j].op_type}"

    print("OK: B_in согласована с IR (inputs каждого узла отражены)")

    # ---------- Ручные проверки ----------
    checks = [
        (29, 10, "x -> /stem/Conv"),
        (28, 10, "stem.weight -> /stem/Conv"),
        (25, 0,  "bn_stem.weight -> Identity_0"),
        (25, 3,  "bn_stem.weight -> Identity_3"),
        (22, 1,  "bn_stem.bias -> Identity_1"),
    ]
    for v, o, desc in checks:
        assert B_in[v, o] == 1, f"B_in[{v}, {o}] должен быть 1: {desc}"
    print("OK: ручные проверки пройдены")

    # ---------- Демонстрация: shared weights ----------
    w_idx = g.name_to_value["bn_stem.weight"]
    row = B_in.getrow(w_idx)
    print(f"\nB_in[{w_idx}] (bn_stem.weight) -> {len(row.indices)} единиц:")
    for j in row.indices:
        print(f"  -> node {j} ({g.nodes[j].op_type}, name={g.nodes[j].name!r})")
        # bn_stem.weight идёт напрямую в /bn_stem/BatchNormalization (узел 11)
        # и через 5 Identity в block.bn1/block.bn2
        assert len(row.indices) == 6, \
            f"bn_stem.bias должен идти в 6 узлов, а не {len(row.indices)}"
        assert 11 in row.indices, "bn_stem.bias должен идти напрямую в BN[11]"

    b_idx = g.name_to_value["bn_stem.bias"]
    row = B_in.getrow(b_idx)
    print(f"\nB_in[{b_idx}] (bn_stem.bias) -> {len(row.indices)} единиц")
    assert len(row.indices) == 6, \
        f"bn_stem.bias должен идти в 6 узлов, а не {len(row.indices)}"
    assert 11 in row.indices, "bn_stem.bias должен идти напрямую в BN[11]"

    # ---------- Демонстрация: x ----------
    x_idx = g.name_to_value["x"]
    row = B_in.getrow(x_idx)
    print(f"\nB_in[{x_idx}] (x) -> {[(j, g.nodes[j].op_type) for j in row.indices]}")
    assert row.nnz == 1 and row.indices[0] == 10, "x идёт только в /stem/Conv"

    # ---------- Демонстрация: BatchNormalization[11] ----------
    bn_idx = 11
    col = B_in.getcol(bn_idx)
    print(f"\nB_in[:, {bn_idx}] (/bn_stem/BatchNormalization) <- "
          f"{[(i, g.values[i].name) for i in col.indices]}")
    # ожидаем: X (7), scale (15?), B (12?), mean (13?), var (14?) — 5 входов

    print("\n=== B_in (полная таблица) ===")
    print_B_in_table(g, B_in)


if __name__ == "__main__":
    main()