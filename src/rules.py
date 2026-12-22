from common import MINI_RESNET
from dataclasses import dataclass, field
from enum import Enum


class InputKind(Enum):
    VAR   = "var"     # должен быть affine (alpha_V = 1)
    CONST = "const"   # должен быть constant (kappa_V = 1)
    ANY   = "any"     # не проверяется


@dataclass
class AffineRule:
    """Правило аффинности для одного типа оператора."""
    op_type: str
    # позиции входов: VAR — должен быть affine, CONST — constant, ANY — не проверяется
    inputs: list[InputKind]
    # специальное правило: если True, то правило не "все входы", а "один так, другой так"
    special: str | None = None
    comment: str = ""


# ---------- Таблица правил ----------
# Для каждого op_type — список InputKind по позициям входов.
# Если входов больше, чем элементов в списке, "хвост" считается ANY
# (например, Gemm может иметь опциональный bias).
RULES: dict[str, AffineRule] = {
    # --- Линейные операции с постоянными весами ---
    "MatMul": AffineRule(
        "MatMul",
        [InputKind.VAR, InputKind.CONST],
        comment="MatMul(X, W): X affine, W constant",
    ),
    "Gemm": AffineRule(
        "Gemm",
        [InputKind.VAR, InputKind.CONST, InputKind.CONST],
        comment="Gemm(X, W, B): X affine, W/B constant (B опционален)",
    ),
    "Conv": AffineRule(
        "Conv",
        [InputKind.VAR, InputKind.CONST, InputKind.CONST],
        comment="Conv(X, W, B): X affine, W/B constant",
    ),
    "ConvTranspose": AffineRule(
        "ConvTranspose",
        [InputKind.VAR, InputKind.CONST, InputKind.CONST],
    ),

    # --- BatchNorm в inference-режиме: affine при константных параметрах ---
    "BatchNormalization": AffineRule(
        "BatchNormalization",
        [InputKind.VAR, InputKind.CONST, InputKind.CONST,
         InputKind.CONST, InputKind.CONST],
        comment="BN(X, scale, B, mean, var): X affine, все параметры constant",
    ),

    # --- Аддитивные ---
    "Add": AffineRule(
        "Add",
        [InputKind.VAR, InputKind.VAR],
        comment="Add(a, b): оба входа affine",
    ),
    "Sub": AffineRule(
        "Sub",
        [InputKind.VAR, InputKind.VAR],
    ),

    # --- Мультипликативные: специальное правило ---
    "Mul": AffineRule(
        "Mul",
        [InputKind.ANY, InputKind.ANY],   # специальное правило, см. special
        special="one_affine_one_const",
        comment="Mul(a, b): affine <=> один affine, другой const",
    ),
    "Div": AffineRule(
        "Div",
        [InputKind.ANY, InputKind.ANY],
        special="one_affine_one_const",
        comment="Div(a, b): affine <=> a affine, b const",
    ),

    # --- Перестановки / reshape: линейны, но форма — атрибут/вход ---
    "Transpose": AffineRule(
        "Transpose",
        [InputKind.VAR],
        comment="Transpose(X, perm): X affine; perm — атрибут",
    ),
    "Reshape": AffineRule(
        "Reshape",
        [InputKind.VAR, InputKind.CONST],
        comment="Reshape(X, shape): X affine, shape constant",
    ),
    "Flatten": AffineRule(
        "Flatten",
        [InputKind.VAR],
        comment="Flatten(X): X affine; axis — атрибут",
    ),
    "Squeeze": AffineRule(
        "Squeeze",
        [InputKind.VAR],
    ),
    "Unsqueeze": AffineRule(
        "Unsqueeze",
        [InputKind.VAR],
    ),
    "Concat": AffineRule(
        "Concat",
        [InputKind.VAR] * 10,   # все входы affine (max 10 — с запасом)
        comment="Concat(X1, X2, ...): все входы affine",
    ),

    # --- Пул: линеен, но зависит от входа ---
    "GlobalAveragePool": AffineRule(
        "GlobalAveragePool",
        [InputKind.VAR],
        comment="GAP(X): линеен, X affine",
    ),
    "AveragePool": AffineRule(
        "AveragePool",
        [InputKind.VAR],
    ),
    "MaxPool": AffineRule(
        "MaxPool",
        [InputKind.VAR],
        comment="MaxPool: НЕ линеен, но правила формально можно задать; "
                "на шаге 12 он будет исключён как нелинейный",
    ),

    # --- Тождественная операция ---
    "Identity": AffineRule(
        "Identity",
        [InputKind.VAR],
        comment="Identity(X): X affine",
    ),

    # --- Нелинейности: не аффинны ---
    "Relu": AffineRule(
        "Relu",
        [],
        comment="ReLU — нелинейность, НЕ аффинна",
    ),
    "LeakyRelu": AffineRule("LeakyRelu", []),
    "Sigmoid": AffineRule("Sigmoid", []),
    "Softmax": AffineRule("Softmax", []),
    "Gelu": AffineRule("Gelu", []),
    "Tanh": AffineRule("Tanh", []),
    "Exp": AffineRule("Exp", []),
    "Log": AffineRule("Log", []),
    "Sqrt": AffineRule("Sqrt", []),
    "Pow": AffineRule("Pow", []),

    # --- Control flow / random: не pure, не аффинны ---
    "If": AffineRule("If", []),
    "Loop": AffineRule("Loop", []),
    "Scan": AffineRule("Scan", []),
    "Dropout": AffineRule("Dropout", []),
    "RandomNormal": AffineRule("RandomNormal", []),
    "RandomUniform": AffineRule("RandomUniform", []),
}


def get_rule(op_type: str) -> AffineRule | None:
    """Возвращает правило для op_type или None, если правило не задано."""
    return RULES.get(op_type)


# ---------- Матричная форма: R_t^var и R_t^const ----------
def build_R_masks(g, B_in, rule: AffineRule):
    """Для одного типа t строит две маски рёбер R_t^var, R_t^const.

    R_t^var[v, o] = 1, если value v входит в узел o типа t
                    на позиции, где требуется affine (VAR)
    R_t^const[v, o] = 1, если value v входит в узел o типа t
                      на позиции, где требуется constant (CONST)
    """
    import numpy as np
    from scipy.sparse import lil_matrix

    nV, nO = B_in.shape
    R_var   = lil_matrix((nV, nO), dtype=np.int8)
    R_const = lil_matrix((nV, nO), dtype=np.int8)

    for o, n in enumerate(g.nodes):
        if n.op_type != rule.op_type:
            continue
        for pos, vidx in enumerate(n.inputs):
            if pos >= len(rule.inputs):
                kind = InputKind.ANY
            else:
                kind = rule.inputs[pos]
            if kind == InputKind.VAR:
                R_var[vidx, o] = 1
            elif kind == InputKind.CONST:
                R_const[vidx, o] = 1
    return R_var.tocsr(), R_const.tocsr()


def main():
    import numpy as np
    from onnx_parser import load_onnx
    from b_in import build_B_in

    g = load_onnx(MINI_RESNET)
    B_in = build_B_in(g)

    # ---------- Проверки таблицы ----------
    # 1. Все op_type в модели покрыты правилами
    model_ops = {n.op_type for n in g.nodes}
    missing = model_ops - set(RULES.keys())
    assert not missing, f"нет правил для: {missing}"
    print(f"OK: все op_type модели покрыты ({len(model_ops)} типов)")

    # 2. Печать таблицы правил
    print("\n=== Правила аффинности ===")
    for op_type in sorted(RULES.keys()):
        rule = RULES[op_type]
        inputs_str = ", ".join(k.value for k in rule.inputs) if rule.inputs else "—"
        special = f" [special: {rule.special}]" if rule.special else ""
        print(f"  {op_type:22s} inputs=[{inputs_str}]{special}")
        if rule.comment:
            print(f"  {'':22s} {rule.comment}")

    # 3. Для каждого op_type модели — применить правило к B_in
    print("\n=== Применение правил к модели ===")
    for op_type in sorted(model_ops):
        rule = RULES[op_type]
        R_var, R_const = build_R_masks(g, B_in, rule)
        nodes_of_type = [n for n in g.nodes if n.op_type == op_type]
        print(f"\n  {op_type}: узлов={len(nodes_of_type)}, "
              f"R_var.nnz={R_var.nnz}, R_const.nnz={R_const.nnz}")
        for n in nodes_of_type:
            parts = []
            for pos, vidx in enumerate(n.inputs):
                kind = rule.inputs[pos] if pos < len(rule.inputs) else InputKind.ANY
                parts.append(f"{pos}:{g.values[vidx].name}({kind.value})")
            print(f"    [{n.idx}] {', '.join(parts)}")

    # 4. Ключевая проверка: у Conv и BN вход X — VAR, остальные — CONST
    for op_type in ["Conv", "BatchNormalization", "Gemm"]:
        rule = RULES[op_type]
        assert rule.inputs[0] == InputKind.VAR, f"{op_type}: вход 0 должен быть VAR"
        for k in rule.inputs[1:]:
            if k == InputKind.ANY:
                continue
            assert k == InputKind.CONST, f"{op_type}: вход >0 должен быть CONST"
    print("\nOK: правила для Conv/BN/Gemm корректны (X — VAR, параметры — CONST)")

    # 5. Нелинейности: пустые правила (не аффинны)
    for op_type in ["Relu", "Sigmoid", "Softmax", "Gelu", "Tanh"]:
        assert RULES[op_type].inputs == [], \
            f"{op_type}: нелинейность должна иметь пустые inputs"
    print("OK: нелинейности помечены как не аффинные (пустые inputs)")


if __name__ == "__main__":
    main()