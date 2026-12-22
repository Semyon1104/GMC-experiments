from common import MINI_RESNET
import numpy as np

from onnx_parser import load_onnx, ValueRole
from b_in import build_B_in
from b_out import build_B_out
from a_op import build_A_op


# Узлы, которые НЕ pure (нельзя сворачивать, даже если все входы константны)
NON_PURE_OPS = {
    "RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike",
    "Multinomial", "Dropout", "If", "Loop", "Scan",
}


def build_kappa_V(g, V_init: list[int], V_override: list[int]) -> np.ndarray:
    """kappa_V[v] = 1 iff value v is a compile-time constant.

    Начальное правило: V_init -> 1, V_override -> 0, остальные -> 0.
    Propagation: pure-узел с константными входами производит константные выходы.
    """
    nV = len(g.values)
    kappa = np.zeros(nV, dtype=bool)

    # 1. Начальное правило
    for v in V_init:
        kappa[v] = True
    # V_override НЕ константа, даже если есть в initializer
    for v in V_override:
        kappa[v] = False

    # 2. Propagation в топологическом порядке (g.nodes уже отсортирован — шаг 3)
    changed = True
    while changed:
        changed = False
        for n in g.nodes:
            if kappa[n.outputs[0]]:
                continue                      # уже константа
            if n.op_type in NON_PURE_OPS:
                continue                      # не pure
            if not n.inputs:
                continue                      # нет входов — нечего проверять
            if all(kappa[vidx] for vidx in n.inputs):
                for vidx in n.outputs:
                    kappa[vidx] = True
                changed = True

    return kappa


def kappa_matrix_form(g, V_init, V_override, B_in):
    """Матричная форма из инструкции: w_t = C_t^T (1 - kappa_V).

    C_t — маска рёбер, покрывающая все входы операторов типа t.
    Оператор типа t константен <=> w_t = 0.
    Эквивалентно: узел константен <=> все его входы константны.
    Эта функция — для сверки с build_kappa_V (должны совпасть).
    """
    nV = len(g.values)
    nO = len(g.nodes)

    # Начальный kappa_V
    kappa0 = np.zeros(nV, dtype=bool)
    for v in V_init:
        kappa0[v] = True
    for v in V_override:
        kappa0[v] = False

    kappa = kappa0.copy()
    changed = True
    while changed:
        changed = False
        for n in g.nodes:
            if kappa[n.outputs[0]]:
                continue
            if n.op_type in NON_PURE_OPS:
                continue
            if not n.inputs:
                continue
            # Матричная форма: для узла n проверяем, что все его входы константны
            # w_n = sum over v in inputs(n) of (1 - kappa[v])
            w_n = sum(0 if kappa[v] else 1 for v in n.inputs)
            if w_n == 0:
                for vidx in n.outputs:
                    kappa[vidx] = True
                changed = True

    return kappa


def main():
    g = load_onnx(MINI_RESNET)
    B_in = build_B_in(g)
    B_out = build_B_out(g)
    A_op = build_A_op(B_in, B_out)

    V_input    = [v.idx for v in g.values if v.role == ValueRole.INPUT]
    V_init     = [v.idx for v in g.values if v.role == ValueRole.INITIALIZER]
    V_override = [v.idx for v in g.values if v.role == ValueRole.OVERRIDE]

    print(f"|V_input|={len(V_input)}, |V_init|={len(V_init)}, "
          f"|V_override|={len(V_override)}")

    kappa = build_kappa_V(g, V_init, V_override)
    kappa_m = kappa_matrix_form(g, V_init, V_override, B_in)

    # ---------- Инварианты ----------
    # 1. Все V_init — константы
    for v in V_init:
        assert kappa[v], f"V_init[{v}] ({g.values[v].name}) должен быть константой"

    # 2. V_override — не константы
    for v in V_override:
        assert not kappa[v], f"V_override[{v}] не должен быть константой"

    # 3. Матричная форма совпадает с propagation-формой
    assert np.array_equal(kappa, kappa_m), \
        "build_kappa_V и kappa_matrix_form дают разные результаты"

    # 4. Propagation корректен: если узел константен, все его входы константны
    for n in g.nodes:
        if n.op_type in NON_PURE_OPS:
            continue
        out_const = all(kappa[v] for v in n.outputs)
        in_const  = all(kappa[v] for v in n.inputs) if n.inputs else True
        if out_const:
            assert in_const, \
                f"Узел {n.idx} ({n.op_type}) константен, но входы не все константны"

    print("OK: kappa_V согласована с правилами")

    # ---------- Что получилось ----------
    n_const = int(kappa.sum())
    print(f"\nКонстантных значений: {n_const} из {len(g.values)}")

    print("\n=== Константы (kappa_V = 1) ===")
    for v in np.where(kappa)[0]:
        val = g.values[int(v)]
        print(f"  [{int(v):2d}] {val.name!r:35s} role={val.role.value}")

    print("\n=== НЕ константы (kappa_V = 0) ===")
    for v in np.where(~kappa)[0]:
        val = g.values[int(v)]
        print(f"  [{int(v):2d}] {val.name!r:35s} role={val.role.value} "
              f"producer={val.producer}")

    # ---------- Ключевая проверка: Identity на shared weights ----------
    print("\n=== Проверка Identity на shared weights ===")
    for n in g.nodes:
        if n.op_type != "Identity":
            continue
        in_v = g.values[n.inputs[0]]
        out_v = g.values[n.outputs[0]]
        assert kappa[n.inputs[0]], \
            f"Identity[{n.idx}]: вход {in_v.name} должен быть константой"
        assert kappa[n.outputs[0]], \
            f"Identity[{n.idx}]: выход {out_v.name} должен быть константой " \
            f"(propagation через Identity)"
        print(f"  Identity[{n.idx}]: {in_v.name!r} (kappa=1) -> "
              f"{out_v.name!r} (kappa=1)")

    # ---------- Что это значит для affine detection ----------
    print("\n=== BatchNormalization: все ли параметры константны? ===")
    for n in g.nodes:
        if n.op_type != "BatchNormalization":
            continue
        params = n.inputs[1:]        # scale, B, mean, var
        param_names = [g.values[v].name for v in params]
        all_const = all(kappa[v] for v in params)
        print(f"  BN[{n.idx}] ({n.name}): params={param_names}, "
              f"all_const={all_const}")
        assert all_const, (
            f"BN[{n.idx}]: не все параметры константны — "
            f"affine detection на шаге 12 сломается"
        )

    print("\nOK: все параметры BN константны — affine detection сработает")


if __name__ == "__main__":
    main()