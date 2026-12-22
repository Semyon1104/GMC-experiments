from common import MINI_RESNET
from onnx_parser import load_onnx


def check_topological_order(g) -> bool:
    """Проверяет, что узлы в g.nodes идут в топологическом порядке.

    Возвращает True, если для каждого ребра producer -> consumer
    выполняется producer.idx < consumer.idx.
    """
    ok = True
    for n in g.nodes:
        for vidx in n.inputs:
            prod = g.values[vidx].producer
            if prod is None:
                continue          # вход модели или initializer — не ребро
            if prod >= n.idx:
                v = g.values[vidx]
                print(
                    f"  НАРУШЕНИЕ: value {v.name!r} (idx={vidx}) "
                    f"produced by node {prod} ({g.nodes[prod].op_type}), "
                    f"consumed by node {n.idx} ({n.op_type})"
                )
                ok = False
    return ok


def toposort_nodes(g):
    """Возвращает список индексов узлов в топологическом порядке (Kahn's algorithm).

    Если порядок уже топологический — вернёт [0, 1, ..., m-1].
    """
    nO = len(g.nodes)
    indeg = [0] * nO
    # adjacency: producer -> [consumers]
    adj = [[] for _ in range(nO)]

    for n in g.nodes:
        for vidx in n.inputs:
            prod = g.values[vidx].producer
            if prod is None:
                continue
            adj[prod].append(n.idx)
            indeg[n.idx] += 1

    # Очередь узлов без входящих рёбер
    from collections import deque
    q = deque(i for i in range(nO) if indeg[i] == 0)

    order = []
    while q:
        i = q.popleft()
        order.append(i)
        for j in adj[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                q.append(j)

    if len(order) != nO:
        raise ValueError(
            f"Граф содержит цикл: обработано {len(order)} из {nO} узлов"
        )

    return order


def main():
    g = load_onnx(MINI_RESNET)

    print(f"Всего узлов: {len(g.nodes)}")

    # ---------- 1. Проверка текущего порядка ----------
    print("\n=== Проверка текущего порядка узлов ===")
    if check_topological_order(g):
        print("OK: узлы уже в топологическом порядке")
    else:
        print("ВНИМАНИЕ: порядок узлов НЕ топологический — нужна пересортировка")

    # ---------- 2. Пересортировка (если нужно) ----------
    print("\n=== Топологическая сортировка (Kahn) ===")
    order = toposort_nodes(g)
    if order == list(range(len(g.nodes))):
        print("OK: порядок совпадает с [0, 1, ..., m-1] — пересортировка не нужна")
    else:
        print(f"Порядок отличается: {order[:10]}... (первые 10)")
        # Здесь можно было бы переупорядочить g.nodes и переиндексировать,
        # но для mini_resnet это не нужно.

        # ---------- 3. Проверка через producer/consumers (без матриц) ----------
        print("\n=== Проверка порядка напрямую по IR ===")
        violations = []
        for n in g.nodes:
            for vidx in n.inputs:
                prod = g.values[vidx].producer
                if prod is None:
                    continue
                if prod >= n.idx:
                    violations.append((prod, n.idx, g.values[vidx].name))

        if not violations:
            print("OK: для каждого ребра producer -> consumer выполняется producer.idx < consumer.idx")
            print("    => A_op (когда её построим на шагах 5-7) будет строго верхнетреугольной")
        else:
            print(f"НАРУШЕНИЙ: {len(violations)}")
            for prod, cons, name in violations[:5]:
                print(f"  value {name!r}: node {prod} -> node {cons}")


if __name__ == "__main__":
    main()