from common import G2_AFTER_FOLDING, G2_REGIONS
import pickle
import numpy as np
from scipy.sparse import diags, csr_matrix
from scipy.sparse.csgraph import connected_components


def build_A_aff(alpha_O, A_op):
    """A_aff = D_alpha · A_op · D_alpha.

    Оставляет только рёбра, у которых ОБА конца аффинные.
    """
    D_alpha = diags(alpha_O.astype(np.int8), dtype=np.int8)
    return (D_alpha @ A_op @ D_alpha).tocsr()


def build_W(A_aff):
    """W = A_aff ∨ A_aff^T — симметризованная матрица (неориентированный граф)."""
    W = (A_aff + A_aff.T).astype(bool)
    # Приводим к 0/1 (на случай, если A_aff + A_aff.T дала 2 в симметричной ячейке)
    W.data[:] = True
    return W.tocsr()


def find_regions(W, alpha_O):
    """Ищет компоненты связности в W, но только среди аффинных узлов.

    connected_components в scipy находит компоненты в графе W, включая изолированные
    вершины. Нам нужны только компоненты, состоящие из аффинных узлов.
    """
    n_components, labels = connected_components(
        W, directed=False, return_labels=True
    )

    # Группируем узлы по компонентам
    regions = {}
    for node_idx, comp_id in enumerate(labels):
        if not alpha_O[node_idx]:
            continue          # не аффинный узел — не в регионе
        regions.setdefault(comp_id, []).append(node_idx)

    # Оставляем только компоненты с >= 1 аффинным узлом
    # (изолированный аффинный узел — это регион из 1 узла; формально это регион,
    #  но для elimination он бесполезен — обсудим отдельно)
    return regions


def main():
    # ---------- 1. Загружаем g2 и маски ----------
    with open(G2_AFTER_FOLDING, "rb") as f:
        data = pickle.load(f)

    g2      = data["graph"]
    alpha_O = data["alpha_O"]
    A_op    = data["A_op"]

    nO = len(g2.nodes)

    # ---------- 2. A_aff = D_alpha · A_op · D_alpha ----------
    A_aff = build_A_aff(alpha_O, A_op)

    print(f"A_op : shape={A_op.shape}, nnz={A_op.nnz}")
    print(f"alpha_O: {int(alpha_O.sum())} аффинных узлов из {nO}")
    print(f"A_aff: shape={A_aff.shape}, nnz={A_aff.nnz} "
          f"(рёбра, где оба конца аффинные)")

    # ---------- 3. W = A_aff ∨ A_aff^T ----------
    W = build_W(A_aff)
    print(f"W    : shape={W.shape}, nnz={W.nnz} (симметризованная)")

    # ---------- 4. Компоненты связности ----------
    regions = find_regions(W, alpha_O)

    print(f"\n=== Аффинные регионы ===")
    print(f"Найдено регионов: {len(regions)}")
    for comp_id, nodes in sorted(regions.items()):
        print(f"\n  Регион {comp_id}: {len(nodes)} узлов")
        for n_idx in nodes:
            n = g2.nodes[n_idx]
            print(f"    [{n_idx:2d}] {n.op_type:20s} {n.name or ''}")
        # Внутренние рёбра региона
        if len(nodes) > 1:
            sub = A_aff[nodes][:, nodes]
            print(f"    внутренних рёбер: {sub.nnz}")

    # ---------- 5. Инварианты ----------
    # 1. Все узлы в регионах — аффинные
    for nodes in regions.values():
        for n_idx in nodes:
            assert alpha_O[n_idx], f"узел {n_idx} в регионе, но не аффинный"

    # 2. Все аффинные узлы — в каком-то регионе
    all_in_regions = set()
    for nodes in regions.values():
        all_in_regions.update(nodes)
    for n_idx in range(nO):
        if alpha_O[n_idx]:
            assert n_idx in all_in_regions, \
                f"аффинный узел {n_idx} не попал ни в один регион"

    # 3. A_aff — подграф A_op: все рёбра A_aff есть в A_op
    A_aff_dense = A_aff.toarray()
    A_op_dense  = A_op.toarray()
    assert np.all((A_aff_dense == 0) | (A_op_dense == 1)), \
        "A_aff содержит ребро, которого нет в A_op"
    print("\nOK: A_aff — подграф A_op")

    # 4. W симметрична
    W_dense = W.toarray()
    assert np.array_equal(W_dense, W_dense.T), "W должна быть симметричной"
    print("OK: W симметрична")

    print("\nOK: все инварианты выполнены")

    # ---------- 6. Сравнение с alpha_O ----------
    print(f"\n=== Сводка ===")
    print(f"Аффинных узлов:      {int(alpha_O.sum())}")
    print(f"Узлов в регионах:    {len(all_in_regions)}")
    print(f"Не аффинных узлов:   {nO - int(alpha_O.sum())}")

    # ---------- 7. Сохраняем регионы ----------
    with open(G2_REGIONS, "wb") as f:
        pickle.dump({
            "graph": g2,
            "alpha_O": alpha_O,
            "A_op": A_op,
            "A_aff": A_aff,
            "W": W,
            "regions": regions,
        }, f)
    print("\nСохранено: g2_regions.pkl (для шагов 15-16)")


if __name__ == "__main__":
    main()