from common import MINI_RESNET
import numpy as np

from onnx_parser import load_onnx, ValueRole
from b_in import build_B_in
from b_out import build_B_out
from a_op import build_A_op
from kappa import build_kappa_V


def build_alpha_V_initial(g, V_input, V_override, kappa_V) -> np.ndarray:
    """Начальная маска аффинных значений.

    alpha_V^(0) = V_input OR V_override OR kappa_V
    - V_input: x = I*x + 0 — аффинно
    - V_override: это вход, а не константа, но аффинно (пользователь подаёт x)
    - kappa_V: константа — вырожденный аффинный оператор (A=0, b=const)
    """
    nV = len(g.values)
    alpha = np.zeros(nV, dtype=bool)
    for v in V_input:
        alpha[v] = True
    for v in V_override:
        alpha[v] = True
    alpha |= kappa_V
    return alpha


def main():
    g = load_onnx(MINI_RESNET)

    V_input    = [v.idx for v in g.values if v.role == ValueRole.INPUT]
    V_init     = [v.idx for v in g.values if v.role == ValueRole.INITIALIZER]
    V_override = [v.idx for v in g.values if v.role == ValueRole.OVERRIDE]

    kappa_V = build_kappa_V(g, V_init, V_override)
    alpha_V = build_alpha_V_initial(g, V_input, V_override, kappa_V)

    # ---------- Инварианты ----------
    # 1. Все входы модели — аффинны
    for v in V_input:
        assert alpha_V[v], f"V_input[{v}] ({g.values[v].name}) должен быть affine"

    # 2. V_override (если есть) — аффинны (это вход)
    for v in V_override:
        assert alpha_V[v], f"V_override[{v}] должен быть affine (это вход)"

    # 3. Все константы — аффинны
    for v in V_init:
        assert alpha_V[v], f"V_init[{v}] ({g.values[v].name}) должен быть affine"

    # 4. alpha_V — надмножество kappa_V и V_input
    assert np.all(alpha_V[kappa_V]), "все константы должны быть аффинными"
    for v in V_input:
        assert alpha_V[v], "все входы должны быть аффинными"

    print("OK: alpha_V^(0) согласована с правилами")

    # ---------- Что получилось ----------
    n_affine = int(alpha_V.sum())
    print(f"\nАффинных значений на шаге 10: {n_affine} из {len(g.values)}")
    print("(это только начальная маска; на шаге 13 propagation добавит ещё)")

    print("\n=== Аффинные (alpha_V = 1) ===")
    for v in np.where(alpha_V)[0]:
        val = g.values[int(v)]
        kind = "input" if val.role == ValueRole.INPUT else (
            "const" if kappa_V[v] else val.role.value
        )
        print(f"  [{int(v):2d}] {val.name!r:35s} kind={kind}")

    print("\n=== НЕ аффинные (alpha_V = 0) ===")
    for v in np.where(~alpha_V)[0]:
        val = g.values[int(v)]
        print(f"  [{int(v):2d}] {val.name!r:35s} role={val.role.value} "
              f"producer={val.producer}")

    # ---------- Что это значит для регионов ----------
    print("\n=== Почему не все значения аффинны ===")
    print("  Значения, которые зависят от нелинейных операторов (ReLU),")
    print("  НЕ аффинны. Они станут границами регионов на шаге 14.")
    print("  Пример: /relu/Relu_output_0 — выход ReLU, не аффинен.")
    print("  Пример: /block/Add_output_0 — выход Add(BN(x), residual),")
    print("          зависит от ReLU, поэтому не аффинен.")


if __name__ == "__main__":
    main()