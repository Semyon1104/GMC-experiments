from common import MINI_RESNET
import numpy as np
from scipy.sparse import csr_matrix

from onnx_parser import load_onnx
from b_in import build_B_in


def build_B_out(g) -> csr_matrix:
    """B_out[o, v] = 1 iff node o produces value v."""
    nV, nO = len(g.values), len(g.nodes)

    rows, cols = [], []
    for n in g.nodes:                 # n.idx — строка
        for vidx in n.outputs:        # vidx — столбец
            rows.append(n.idx)
            cols.append(vidx)

    B_out = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(nO, nV),
    )
    return B_out


def print_B_out_edges(g, B_out):
    """Печатает все ненулевые ячейки B_out как рёбра node -> value."""
    coo = B_out.tocoo()
    edges = sorted(zip(coo.row, coo.col))
    for o, v in edges:
        n = g.nodes[o]
        n_name = n.name if n.name else f"{n.op_type}_{o}"
        print(f"  B_out[{o:2d}, {v:2d}] = 1   {n_name!r:35s} -> {g.values[v].name!r}")


def print_B_out_table(g, B_out):
    """Печатает B_out как таблицу: строки — узлы, столбцы — значения."""
    nO, nV = B_out.shape
    dense = B_out.toarray()

    def row_name(o):
        n = g.nodes[o]
        name = n.name if n.name else f"{n.op_type}_{o}"
        if len(name) > 18:
            name = name[:17] + "…"
        return f"{o}:{name}"

    def col_name(v):
        name = g.values[v].name
        if len(name) > 10:
            name = name[:9] + "…"
        return f"{v}:{name}"

    # Заголовок
    header = " " * 24 + "".join(f"{col_name(v):<12}" for v in range(nV))
    print(header)
    print("-" * len(header))

    for o in range(nO):
        line = f"{row_name(o):<24}"
        for v in range(nV):
            line += f"{'1' if dense[o, v] else '.':<12}"
        print(line)


def main():
    g = load_onnx(MINI_RESNET)
    B_in = build_B_in(g)
    B_out = build_B_out(g)

    print(f"B_in : shape={B_in.shape},  nnz={B_in.nnz}")
    print(f"B_out: shape={B_out.shape}, nnz={B_out.nnz}")
    print(f"       ожидаем shape=(23, 31), nnz={sum(len(n.outputs) for n in g.nodes)}")

    # ---------- Инварианты ----------
    # 1. Размер
    assert B_out.shape == (len(g.nodes), len(g.values))

    # 2. nnz = сумма длин outputs по всем узлам
    expected_nnz = sum(len(n.outputs) for n in g.nodes)
    assert B_out.nnz == expected_nnz, \
        f"nnz={B_out.nnz}, ожидалось {expected_nnz}"

    # 3. Каждый n.outputs отражён в B_out
    for n in g.nodes:
        for vidx in n.outputs:
            assert B_out[n.idx, vidx] == 1, \
                f"B_out[{n.idx}, {vidx}] должен быть 1 ({n.op_type} -> {g.values[vidx].name})"

    # 4. Никаких лишних единиц
    coo = B_out.tocoo()
    for o, v in zip(coo.row, coo.col):
        assert v in g.nodes[o].outputs, \
            f"B_out[{o}, {v}] = 1, но {g.nodes[o].op_type} не производит {g.values[v].name}"

    print("OK: B_out согласована с IR (outputs каждого узла отражены)")

    # ---------- Связь B_in и B_out ----------
    # B_in[v, o] = 1  <=>  v in inputs(o)
    # B_out[o, v] = 1 <=>  v in outputs(o)
    # Это РАЗНЫЕ отношения. B_in.T и B_out совпадают только для узлов,
    # у которых вход = выход (в SSA такого нет, кроме вырожденных случаев).
    edges_in = set(zip(*B_in.nonzero()))  # (v, o)
    edges_out = set(zip(*B_out.nonzero()))  # (o, v)
    edges_in_as_o_v = {(int(o), int(v)) for (v, o) in edges_in}
    edges_out_int = {(int(o), int(v)) for (o, v) in edges_out}
    common = edges_in_as_o_v & edges_out_int
    print(f"OK: рёбер в B_in={len(edges_in)}, в B_out={len(edges_out)}, "
          f"общих (o,v)={len(common)}")
    assert len(common) == 0, \
        f"в модели нет рёбер, где выход узла = его вход (common={common})"
    print("OK: B_in и B_out описывают разные отношения (не пересекаются)")

    # ---------- Ручные проверки ----------
    checks = [
        (10, 11, "/stem/Conv -> /stem/Conv_output_0"),
        (11, 7,  "/bn_stem/BN -> /bn_stem/BatchNormalization_output_0"),
        (22, 30, "/fc/Gemm -> y"),
        (0, 18,  "Identity_0 -> block.bn2.running_var"),
    ]
    for o, v, desc in checks:
        assert B_out[o, v] == 1, f"B_out[{o}, {v}] должен быть 1: {desc}"
    print("OK: ручные проверки пройдены")

    # ---------- Демонстрация: полный список рёбер ----------
    print(f"\n=== B_out: все {B_out.nnz} рёбер (node -> value) ===")
    print_B_out_edges(g, B_out)

    # ---------- Кто производит y? ----------
    y_idx = g.name_to_value["y"]
    rows, cols = B_out.nonzero()
    producers = [
        (int(o), g.nodes[int(o)].op_type, g.nodes[int(o)].name)
        for o, v in zip(rows, cols) if int(v) == y_idx
    ]
    print(f"\nB_out[:, {y_idx}] (y) <- производители: {producers}")
    assert len(producers) == 1 and producers[0][0] == 22, (
        f"y должен производиться ровно одним узлом — /fc/Gemm (22), "
        f"а не {producers}"
    )

    # ---------- Обратная проверка: у каждого узла сколько выходов? ----------
    print("\n=== Число выходов на узел ===")
    from collections import Counter
    cnt = Counter(len(n.outputs) for n in g.nodes)
    print(f"  распределение: {cnt}")
    assert cnt == {1: len(g.nodes)}, "в этой модели у каждого узла ровно 1 выход"

    # ---------- Таблица ----------
    print("\n=== B_out: полная таблица (строки — узлы, столбцы — значения) ===")
    print_B_out_table(g, B_out)


if __name__ == "__main__":
    main()