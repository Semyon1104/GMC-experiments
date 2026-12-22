from common import MINI_RESNET
import numpy as np
from scipy.sparse import csr_matrix

from onnx_parser import load_onnx
from b_in import build_B_in
from b_out import build_B_out


def build_A_op(B_in: csr_matrix, B_out: csr_matrix) -> csr_matrix:
    """A_op[i, j] = 1 iff output of node i is used by node j."""
    A_tmp = (B_out @ B_in).astype(np.int8)
    A_tmp.data[:] = 1          # sgn: любое ненулевое -> 1
    return A_tmp.tocsr()


def print_A_op_edges(g, A_op):
    """Печатает все ненулевые ячейки A_op как рёбра node -> node."""
    coo = A_op.tocoo()
    edges = sorted(zip(coo.row, coo.col))
    for i, j in edges:
        src = g.nodes[i]
        dst = g.nodes[j]
        src_name = src.name if src.name else f"{src.op_type}_{i}"
        dst_name = dst.name if dst.name else f"{dst.op_type}_{j}"
        print(f"  A_op[{i:2d}, {j:2d}] = 1   {src_name!r:35s} -> {dst_name!r}")


def print_A_op_table(g, A_op):
    """Печатает A_op как таблицу: строки и столбцы — узлы."""
    nO, _ = A_op.shape
    dense = A_op.toarray()

    def name(o):
        n = g.nodes[o]
        s = n.name if n.name else f"{n.op_type}_{o}"
        if len(s) > 10:
            s = s[:9] + "…"
        return f"{o}:{s}"

    header = " " * 24 + "".join(f"{name(j):<12}" for j in range(nO))
    print(header)
    print("-" * len(header))

    for i in range(nO):
        line = f"{name(i):<24}"
        for j in range(nO):
            line += f"{'1' if dense[i, j] else '.':<12}"
        print(line)


def main():
    g = load_onnx(MINI_RESNET)
    B_in = build_B_in(g)
    B_out = build_B_out(g)
    A_op = build_A_op(B_in, B_out)

    print(f"B_in : shape={B_in.shape},  nnz={B_in.nnz}")
    print(f"B_out: shape={B_out.shape}, nnz={B_out.nnz}")
    print(f"A_op : shape={A_op.shape},  nnz={A_op.nnz}")

    # ---------- Инварианты ----------
    nO = len(g.nodes)
    assert A_op.shape == (nO, nO)

    # 1. A_op[i, j] = 1  <=>  существует value v: B_out[i, v] = 1 и B_in[v, j] = 1
    A_dense = A_op.toarray()
    for i in range(nO):
        for j in range(nO):
            # проверяем через IR: есть ли value v, который производится i и потребляется j
            expected = 0
            for vidx in g.nodes[i].outputs:
                if j in g.values[vidx].consumers:
                    expected = 1
                    break
            assert A_dense[i, j] == expected, (
                f"A_op[{i}, {j}] = {A_dense[i, j]}, ожидалось {expected} "
                f"({g.nodes[i].op_type} -> {g.nodes[j].op_type})"
            )
    print("OK: A_op согласована с IR (каждое ребро проверено через producer/consumers)")

    # 2. A_op — DAG, значит строго верхнетреугольная (порядок топологический)
    assert np.all(np.triu(A_dense, k=1) == A_dense), \
        "A_op должна быть строго верхнетреугольной"
    print("OK: A_op строго верхнетреугольная (DAG, порядок топологический)")

    # 3. A_op — это в точности отношение "producer -> consumer"
    edges_A = set(zip(*A_op.nonzero()))
    edges_IR = set()
    for n in g.nodes:
        for vidx in n.inputs:
            prod = g.values[vidx].producer
            if prod is not None:
                edges_IR.add((prod, n.idx))
    assert edges_A == edges_IR, (
        f"различия: только в A_op={edges_A - edges_IR}, "
        f"только в IR={edges_IR - edges_A}"
    )
    print(f"OK: A_op совпадает с IR (оба содержат {len(edges_A)} рёбер)")

    # ---------- Ручные проверки ----------
    checks = [
        (10, 11, "/stem/Conv -> /bn_stem/BN"),
        (11, 12, "BN -> Relu"),
        (12, 13, "Relu -> /block/conv1/Conv (основная ветвь)"),
        (12, 18, "Relu -> /block/Add (residual)"),
        (18, 19, "Add -> Relu"),
        (19, 20, "Relu -> GAP"),
        (20, 21, "GAP -> Flatten"),
        (21, 22, "Flatten -> Gemm"),
        (0, 17,  "Identity_0 -> BN[17]"),
    ]
    for i, j, desc in checks:
        assert A_op[i, j] == 1, f"A_op[{i}, {j}] должен быть 1: {desc}"
    print("OK: ручные проверки пройдены")

    # ---------- У /fc/Gemm нет исходящих рёбер ----------
    assert A_op.getrow(22).nnz == 0, \
        "/fc/Gemm — последний узел, у него не должно быть исходящих рёбер"
    print("OK: у /fc/Gemm нет исходящих рёбер (последний узел)")

    # ---------- Демонстрация: список рёбер ----------
    print(f"\n=== A_op: все {A_op.nnz} рёбер (node -> node) ===")
    print_A_op_edges(g, A_op)

    # ---------- Демонстрация: таблица ----------
    print("\n=== A_op: полная таблица ===")
    print_A_op_table(g, A_op)


if __name__ == "__main__":
    main()