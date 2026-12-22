from common import G2_REGIONS, G2_REGION_MATRICES
import pickle
import numpy as np

from onnx_parser import ValueRole


def classify_values(g2, region_nodes):
    """Для региона определяет x (входы), v (внутренние), y (выходы)."""
    region_set = set(region_nodes)

    # Значения, производимые узлами региона
    produced_in_region = set()
    for n_idx in region_nodes:
        for v in g2.nodes[n_idx].outputs:
            produced_in_region.add(v)

    # Значения, потребляемые узлами региона
    consumed_in_region = set()
    for n_idx in region_nodes:
        for v in g2.nodes[n_idx].inputs:
            consumed_in_region.add(v)

    # x — входы региона: потребляются, но НЕ производятся внутри региона
    x = sorted(consumed_in_region - produced_in_region)

    # v — внутренние: производятся и потребляются внутри региона
    v = sorted(produced_in_region & consumed_in_region)

    # y — выходы региона: производятся внутри, но потребляются СНАРУЖИ
    # (или являются выходом модели)
    y = []
    for vidx in produced_in_region:
        consumers = g2.values[vidx].consumers
        # если есть consumers вне региона — это выход
        if any(c not in region_set for c in consumers) or g2.values[vidx].is_model_output:
            y.append(vidx)
    y = sorted(y)

    # Проверка: v + y должны покрывать все produced_in_region
    assert set(v) | set(y) == produced_in_region, \
        f"не все произведённые значения классифицированы: " \
        f"produced={produced_in_region}, v={v}, y={y}"

    return x, v, y


def build_local_structure(g2, region_nodes, x, v, y):
    """Строит для региона локальные «матрицы» связей.

    В абстрактном виде:
        v_i = sum_j T[i,j] * v_j + sum_k S[i,k] * x_k + b_i
        y_i = sum_j O[i,j] * v_j + sum_k P[i,k] * x_k + c_i

    T, S, O, P — структурные (0/1), потому что реальные коэффициенты
    зависят от операции (Conv, BN) и здесь не вычисляются.
    b, c — сдвиги (для Conv без bias — 0; для BN — зависит от параметров).
    """
    v_to_idx = {vidx: i for i, vidx in enumerate(v)}
    x_to_idx = {vidx: i for i, vidx in enumerate(x)}
    y_to_idx = {vidx: i for i, vidx in enumerate(y)}

    nv, nx, ny = len(v), len(x), len(y)
    T = np.zeros((nv, nv), dtype=np.int8)
    S = np.zeros((nv, nx), dtype=np.int8)
    O = np.zeros((ny, nv), dtype=np.int8)
    P = np.zeros((ny, nx), dtype=np.int8)
    b = np.zeros(nv, dtype=object)    # object, чтобы хранить «символические» сдвиги
    c = np.zeros(ny, dtype=object)

    for n_idx in region_nodes:
        n = g2.nodes[n_idx]
        out = n.outputs[0]           # у каждого узла в mini_resnet один выход

        # Куда попадает выход узла: в v или в y
        if out in v_to_idx:
            row = ('v', v_to_idx[out])
        elif out in y_to_idx:
            row = ('y', y_to_idx[out])
        else:
            raise ValueError(f"выход {g2.values[out].name} не в v и не в y")

        # Заполняем строку
        for pos, vidx in enumerate(n.inputs):
            if vidx in v_to_idx:
                # зависимость от внутреннего значения
                j = v_to_idx[vidx]
                if row[0] == 'v':
                    T[row[1], j] = 1
                else:
                    O[row[1], j] = 1
            elif vidx in x_to_idx:
                # зависимость от входа региона
                k = x_to_idx[vidx]
                if row[0] == 'v':
                    S[row[1], k] = 1
                else:
                    P[row[1], k] = 1
            else:
                raise ValueError(f"вход {g2.values[vidx].name} не в x и не в v")

        # b/c: для Conv без bias — 0; для BN — символический сдвиг
        if n.op_type == "Conv":
            # bias опционален; в mini_resnet его нет
            b[row[1]] = 0 if row[0] == 'v' else None
        elif n.op_type == "BatchNormalization":
            # BN(v) = a*v + b_bn, где a и b_bn зависят от параметров
            shift_name = f"BN_shift({n.name})"
            if row[0] == 'v':
                b[row[1]] = shift_name
            else:
                c[row[1]] = shift_name
        else:
            # другие аффинные операции — пока не поддержаны в этом примере
            if row[0] == 'v':
                b[row[1]] = f"shift({n.name})"
            else:
                c[row[1]] = f"shift({n.name})"

    return T, S, b, O, P, c


def print_matrix(name, M, row_names, col_names):
    """Печатает матрицу с именами строк/столбцов."""
    print(f"\n{name} ({M.shape[0]}x{M.shape[1]}):")
    print("  " + " " * 30 + "  ".join(f"{c[:12]:>12}" for c in col_names))
    for i, r in enumerate(row_names):
        print(f"  {r[:30]:30}  " + "  ".join(f"{'1' if M[i,j] else '.':>12}"
                                              for j in range(M.shape[1])))


def main():
    with open(G2_REGIONS, "rb") as f:
        data = pickle.load(f)

    g2      = data["graph"]
    regions = data["regions"]

    print(f"Регионов: {len(regions)}")

    for comp_id, region_nodes in sorted(regions.items()):
        print(f"\n{'='*70}")
        print(f"РЕГИОН {comp_id}: узлы {region_nodes}")
        print(f"{'='*70}")

        for n_idx in region_nodes:
            n = g2.nodes[n_idx]
            print(f"  [{n_idx:2d}] {n.op_type:20s} {n.name or ''}")

        # ---------- 1. Классификация значений ----------
        x, v, y = classify_values(g2, region_nodes)

        print(f"\nВходы региона (x), {len(x)} шт.:")
        for i, vidx in enumerate(x):
            val = g2.values[vidx]
            print(f"  x[{i}] = [{vidx:2d}] {val.name!r:35s} role={val.role.value}")

        print(f"\nВнутренние значения (v), {len(v)} шт.:")
        for i, vidx in enumerate(v):
            val = g2.values[vidx]
            print(f"  v[{i}] = [{vidx:2d}] {val.name!r:35s} producer={val.producer}")

        print(f"\nВыходы региона (y), {len(y)} шт.:")
        for i, vidx in enumerate(y):
            val = g2.values[vidx]
            print(f"  y[{i}] = [{vidx:2d}] {val.name!r:35s} consumers={val.consumers}")

        # ---------- 2. Строим T, S, b, O, P, c ----------
        T, S, b, O, P, c = build_local_structure(g2, region_nodes, x, v, y)

        # ---------- 3. Печатаем ----------
        v_names = [g2.values[vidx].name for vidx in v]
        x_names = [g2.values[vidx].name for vidx in x]
        y_names = [g2.values[vidx].name for vidx in y]

        print(f"\n--- Система ---")
        print(f"v = T·v + S·x + b   (размеры: T={T.shape}, S={S.shape}, b={b.shape})")
        print(f"y = O·v + P·x + c   (размеры: O={O.shape}, P={P.shape}, c={c.shape})")

        print_matrix("T", T, v_names, v_names)
        print_matrix("S", S, v_names, x_names)
        print_matrix("O", O, y_names, v_names)
        print_matrix("P", P, y_names, x_names)

        print(f"\nb = {b.tolist()}")
        print(f"c = {c.tolist()}")

        # ---------- 4. Инварианты ----------
        # 1. T — строго нижнетреугольная (внутренние значения упорядочены)
        #    (в нашем случае T = 0, потому что Conv[0] не зависит от других v)
        assert np.all(np.triu(T, k=1) == 0), \
            "T должна быть нижнетреугольной (v_i не зависит от v_j при j > i)"
        print("\nOK: T нижнетреугольная (внутренние значения топологически упорядочены)")

        # 2. Каждая строка T, S, O, P имеет хотя бы одну единицу
        # (кроме случая, когда узел — константа, но в регионе таких нет)
        for i in range(len(v)):
            assert T[i].sum() + S[i].sum() >= 1, \
                f"v[{i}] не зависит ни от v, ни от x"
        for i in range(len(y)):
            assert O[i].sum() + P[i].sum() >= 1, \
                f"y[{i}] не зависит ни от v, ни от x"
        print("OK: каждое v и y зависит хотя бы от одного входа")

        # 3. Количество рёбер: T.nnz + S.nnz + O.nnz + P.nnz = число входов узлов
        total_edges = int(T.sum() + S.sum() + O.sum() + P.sum())
        expected = sum(len(g2.nodes[n_idx].inputs) for n_idx in region_nodes)
        assert total_edges == expected, \
            f"рёбер {total_edges}, ожидалось {expected}"
        print(f"OK: рёбер в T/S/O/P = {total_edges} = сумма входов узлов региона")

    # ---------- 5. Сохраняем ----------
    # (регион один, но сохраняем словарь по comp_id на будущее)
    region_data = {}
    for comp_id, region_nodes in regions.items():
        x, v, y = classify_values(g2, region_nodes)
        T, S, b, O, P, c = build_local_structure(g2, region_nodes, x, v, y)
        region_data[comp_id] = {
            "nodes": region_nodes,
            "x": x, "v": v, "y": y,
            "T": T, "S": S, "b": b,
            "O": O, "P": P, "c": c,
        }

    with open(G2_REGION_MATRICES, "wb") as f:
        pickle.dump({
            "graph": g2,
            "regions": region_data,
        }, f)
    print("\nСохранено: g2_T_S_b_O_P_c.pkl (для шага 16)")


if __name__ == "__main__":
    main()