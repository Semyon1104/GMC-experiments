from common import G2_AFTER_FOLDING
import pickle
import numpy as np

from alpha_fixed_point import update_alpha_V


def main():
    # ---------- 1. Загружаем g2 и маски из pickle ----------
    with open(G2_AFTER_FOLDING, "rb") as f:
        data = pickle.load(f)

    g2      = data["graph"]
    alpha_V = data["alpha_V"]     # финальная (после fixed point)
    alpha_O = data["alpha_O"]     # финальная (после fixed point)
    kappa_V = data["kappa_V"]
    B_out   = data["B_out"]

    nV = len(g2.values)

    # ---------- 2. Начальная alpha_V (только входы + константы) ----------
    # Восстанавливаем alpha_V^(0) из kappa_V и V_input, чтобы показать,
    # что один проход даёт промежуточный результат, а fixed point — финальный.
    from onnx_parser import ValueRole
    from alpha_v import build_alpha_V_initial

    V_input = [v.idx for v in g2.values if v.role == ValueRole.INPUT]
    V_override = [v.idx for v in g2.values if v.role == ValueRole.OVERRIDE]
    alpha_V0 = build_alpha_V_initial(g2, V_input, V_override, kappa_V)

    # ---------- 3. Один проход propagation ----------
    alpha_V_1 = update_alpha_V(g2, alpha_V0, alpha_O, B_out)

    print(f"alpha_V^(0)  (входы + константы):     {int(alpha_V0.sum())} из {nV}")
    print(f"alpha_V^(1)  (один проход):           {int(alpha_V_1.sum())} из {nV}")
    print(f"alpha_V      (fixed point, шаг 12):   {int(alpha_V.sum())} из {nV}")

    # ---------- 4. Что добавилось за один проход ----------
    added = np.where(alpha_V_1 & ~alpha_V0)[0]
    print(f"\nДобавлено за один проход: {len(added)} значений")
    for v in added:
        print(f"  [{int(v):2d}] {g2.values[int(v)].name}")

    # ---------- 5. Что добавилось за fixed point ----------
    added_fp = np.where(alpha_V & ~alpha_V_1)[0]
    print(f"\nДобавлено за оставшиеся итерации fixed point: {len(added_fp)} значений")
    for v in added_fp:
        print(f"  [{int(v):2d}] {g2.values[int(v)].name}")

    # ---------- 6. Проверка: fixed point — надмножество одного прохода ----------
    assert np.all(alpha_V_1 <= alpha_V), \
        "один проход должен быть подмножеством fixed point"
    print("\nOK: alpha_V^(1) ⊆ alpha_V (fixed point)")

    # ---------- 7. Если один проход уже совпал с fixed point ----------
    if np.array_equal(alpha_V_1, alpha_V):
        print("OK: в mini_resnet один проход уже даёт финальный результат")
    else:
        print("ВНИМАНИЕ: в mini_resnet один проход НЕ даёт финальный результат — "
              "нужен fixed point (это ожидаемо для моделей с цепочками аффинных операторов)")

    # ---------- 8. Почему один проход не всегда достаточен ----------
    print("\n=== Почему нужен fixed point ===")
    print("  Если Conv[0] аффинный, его выход добавляется в alpha_V на проходе 1.")
    print("  Но BN[1] проверяется ДО того, как Conv[0] попал в alpha_V,")
    print("  поэтому на проходе 1 BN[1] ещё не аффинный.")
    print("  На проходе 2 BN[1] уже видит /stem/Conv_output_0 в alpha_V — и становится аффинным.")
    print("  Это и есть итеративность: alpha_O и alpha_V уточняют друг друга.")


if __name__ == "__main__":
    main()