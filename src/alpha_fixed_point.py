from common import G2_AFTER_FOLDING, MINI_RESNET
import numpy as np
from scipy.sparse import csr_matrix
import onnx

from onnx_parser import load_onnx, ValueRole
from b_in import build_B_in
from b_out import build_B_out
from a_op import build_A_op
from kappa import build_kappa_V
from alpha_v import build_alpha_V_initial
from rules import RULES, InputKind

# Шаг 9: folding + DCE
from fold_dce import fold_identity_constants, apply_folding


# Явный список нелинейных операторов: даже если правило формально "var",
# они НЕ аффинны (MaxPool, например)
NON_AFFINE_OPS = {
    "Relu", "LeakyRelu", "Sigmoid", "Softmax", "Gelu", "Tanh",
    "Exp", "Log", "Sqrt", "Pow", "MaxPool",
    "If", "Loop", "Scan", "Dropout",
    "RandomNormal", "RandomUniform",
}


def build_alpha_O(g, alpha_V, kappa_V):
    """alpha_O[o] = 1 iff node o is affine (по текущим alpha_V, kappa_V)."""
    nO = len(g.nodes)
    alpha_O = np.zeros(nO, dtype=bool)

    for n in g.nodes:
        # 1. Нелинейность / control flow / random — не аффинны всегда
        if n.op_type in NON_AFFINE_OPS:
            continue

        # 2. Нет правила — считаем не аффинным (осторожный дефолт)
        rule = RULES.get(n.op_type)
        if rule is None:
            continue

        # 3. Пустые inputs — не аффинный
        if not rule.inputs:
            continue

        # 4. Специальное правило "один affine, другой const" (Mul, Div)
        if rule.special == "one_affine_one_const":
            if len(n.inputs) != 2:
                continue
            a, b = n.inputs
            a_aff, b_aff = alpha_V[a], alpha_V[b]
            a_const, b_const = kappa_V[a], kappa_V[b]
            ok = (a_aff and b_const) or (a_const and b_aff)
            if ok:
                alpha_O[n.idx] = True
            continue

        # 5. Общее правило: все VAR -> affine, все CONST -> constant
        ok = True
        for pos, vidx in enumerate(n.inputs):
            kind = rule.inputs[pos] if pos < len(rule.inputs) else InputKind.ANY
            if kind == InputKind.VAR:
                if not alpha_V[vidx]:
                    ok = False
                    break
            elif kind == InputKind.CONST:
                if not kappa_V[vidx]:
                    ok = False
                    break
        if ok:
            alpha_O[n.idx] = True

    return alpha_O


def update_alpha_V(g, alpha_V, alpha_O, B_out):
    """alpha_V_new = alpha_V | B_out^T @ alpha_O."""
    produced_by_affine = (B_out.T @ alpha_O.astype(np.int8)).astype(bool)
    return alpha_V | produced_by_affine


def fixed_point(g, alpha_V0, kappa_V, B_out, max_iter=50):
    """Итеративно обновляет alpha_O и alpha_V до стабилизации."""
    alpha_V = alpha_V0.copy()
    history = []

    for it in range(max_iter):
        alpha_O = build_alpha_O(g, alpha_V, kappa_V)
        alpha_V_new = update_alpha_V(g, alpha_V, alpha_O, B_out)

        changed = not np.array_equal(alpha_V, alpha_V_new)
        history.append((it, int(alpha_O.sum()), int(alpha_V.sum()), changed))

        if not changed:
            return alpha_O, alpha_V, history

        alpha_V = alpha_V_new

    raise RuntimeError(f"fixed point не достигнут за {max_iter} итераций")


def main():
    # ---------- 1. Загружаем исходную модель и IR ----------
    model_orig = onnx.load(MINI_RESNET)
    g = load_onnx(MINI_RESNET)

    V_input    = [v.idx for v in g.values if v.role == ValueRole.INPUT]
    V_init     = [v.idx for v in g.values if v.role == ValueRole.INITIALIZER]
    V_override = [v.idx for v in g.values if v.role == ValueRole.OVERRIDE]

    # ---------- 2. Шаг 9: folding Identity ----------
    kappa_V_g = build_kappa_V(g, V_init, V_override)
    new_initializers, nodes_to_remove = fold_identity_constants(g, kappa_V_g, model_orig)
    g2 = apply_folding(g, new_initializers, nodes_to_remove)

    print(f"Исходный граф:  nodes={len(g.nodes)}, values={len(g.values)}")
    print(f"После folding:  nodes={len(g2.nodes)}, values={len(g2.values)}")
    print(f"Свёрнуто Identity: {len(nodes_to_remove)}")

    # ---------- 3. Пересчитываем всё на g2 ----------
    V_input2    = [v.idx for v in g2.values if v.role == ValueRole.INPUT]
    V_init2     = [v.idx for v in g2.values if v.role == ValueRole.INITIALIZER]
    V_override2 = [v.idx for v in g2.values if v.role == ValueRole.OVERRIDE]

    print(f"\nНа g2: V_input={len(V_input2)}, V_init={len(V_init2)}, "
          f"V_override={len(V_override2)}")

    B_in2  = build_B_in(g2)
    B_out2 = build_B_out(g2)
    A_op2  = build_A_op(B_in2, B_out2)

    # На g2 все initializer'ы — это V_init; propagation через Identity не нужен,
    # потому что Identity уже свёрнуты (их выходы стали initializer'ами).
    # Но build_kappa_V всё равно нужен — для случаев, когда остались pure-узлы
    # с константными входами (в mini_resnet таких нет, но код общий).
    kappa_V2 = build_kappa_V(g2, V_init2, V_override2)

    alpha_V0_2 = build_alpha_V_initial(g2, V_input2, V_override2, kappa_V2)

    print(f"\nkaippa_V на g2: {int(kappa_V2.sum())} из {len(g2.values)} констант")
    print(f"alpha_V^(0) на g2: {int(alpha_V0_2.sum())} из {len(g2.values)}")

    # ---------- 4. Fixed point на g2 ----------
    alpha_O2, alpha_V2, history = fixed_point(g2, alpha_V0_2, kappa_V2, B_out2)

    # ---------- 5. История итераций ----------
    print("\n=== Итерации fixed point (на g2) ===")
    print(f"  {'iter':>4} {'|alpha_O|':>10} {'|alpha_V|':>10} {'changed':>8}")
    for it, nO, nV, changed in history:
        print(f"  {it:>4} {nO:>10} {nV:>10} {str(changed):>8}")

    # ---------- 6. Инварианты ----------
    for v in V_input2:
        assert alpha_V2[v], f"V_input[{v}] должен быть affine"
    assert np.all(alpha_V2[kappa_V2]), "все константы должны быть аффинными"
    assert len(alpha_O2) == len(g2.nodes)
    assert np.all(alpha_V0_2 <= alpha_V2), "alpha_V должна только расти"

    print("\nOK: fixed point достигнут на g2, инварианты выполнены")

    # ---------- 7. Результат ----------
    print(f"\nАффинных операторов на g2: {int(alpha_O2.sum())} из {len(g2.nodes)}")
    print(f"Аффинных значений на g2:   {int(alpha_V2.sum())} из {len(g2.values)}")

    print("\n=== alpha_O: аффинные операторы ===")
    for n in g2.nodes:
        if alpha_O2[n.idx]:
            print(f"  [{n.idx:2d}] {n.op_type:20s} {n.name or ''}")

    print("\n=== alpha_O: НЕ аффинные операторы ===")
    for n in g2.nodes:
        if not alpha_O2[n.idx]:
            reason = "нелинейность" if n.op_type in NON_AFFINE_OPS else "вход не аффинный"
            print(f"  [{n.idx:2d}] {n.op_type:20s} {n.name or '':30s} ({reason})")

    # ---------- 8. Диагностика ----------
    print("\n=== Диагностика: чего не хватает ===")
    for n in g2.nodes:
        if alpha_O2[n.idx]:
            continue
        if n.op_type in NON_AFFINE_OPS:
            continue
        rule = RULES.get(n.op_type)
        if rule is None or not rule.inputs:
            continue
        missing = []
        for pos, vidx in enumerate(n.inputs):
            kind = rule.inputs[pos] if pos < len(rule.inputs) else InputKind.ANY
            if kind == InputKind.VAR and not alpha_V2[vidx]:
                missing.append(f"in[{pos}]={g2.values[vidx].name} (VAR, alpha_V=0)")
            elif kind == InputKind.CONST and not kappa_V2[vidx]:
                missing.append(f"in[{pos}]={g2.values[vidx].name} (CONST, kappa_V=0)")
        if missing:
            print(f"  [{n.idx:2d}] {n.op_type:20s}: {', '.join(missing)}")

    # ---------- 9. Сохраняем g2 в pickle для следующих шагов ----------
    import pickle
    with open(G2_AFTER_FOLDING, "wb") as f:
        pickle.dump({
            "graph": g2,
            "alpha_O": alpha_O2,
            "alpha_V": alpha_V2,
            "kappa_V": kappa_V2,
            "B_in": B_in2,
            "B_out": B_out2,
            "A_op": A_op2,
        }, f)
    print("\nСохранено: g2_after_folding.pkl (для шагов 13-16)")


if __name__ == "__main__":
    main()