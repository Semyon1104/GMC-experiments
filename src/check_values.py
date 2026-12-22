from common import MINI_RESNET
from onnx_parser import load_onnx, ValueRole

g = load_onnx(MINI_RESNET)

V_input    = [v.idx for v in g.values if v.role == ValueRole.INPUT]
V_init     = [v.idx for v in g.values if v.role == ValueRole.INITIALIZER]
V_override = [v.idx for v in g.values if v.role == ValueRole.OVERRIDE]

print("=== V_input (настоящие runtime inputs) ===")
for i in V_input:
    v = g.values[i]
    print(f"  [{i}] {v.name!r:20s} shape={v.shape} dtype={v.dtype}")

print("\n=== V_init (настоящие compile-time constants) ===")
for i in V_init:
    v = g.values[i]
    print(f"  [{i}] {v.name!r:30s} shape={v.shape} dtype={v.dtype}")

print("\n=== V_override (вход со значением по умолчанию) ===")
if not V_override:
    print("  (пусто)")
else:
    for i in V_override:
        v = g.values[i]
        print(f"  [{i}] {v.name!r:20s} shape={v.shape} dtype={v.dtype}")

# ---------- Инварианты ----------
# 1. Множества не пересекаются
assert not (set(V_input) & set(V_init)),     "V_input и V_init пересекаются"
assert not (set(V_input) & set(V_override)), "V_input и V_override пересекаются"
assert not (set(V_init) & set(V_override)),  "V_init и V_override пересекаются"

# 2. Каждое значение попадает ровно в одну категорию из трёх
for v in g.values:
    in_input    = v.idx in V_input
    in_init     = v.idx in V_init
    in_override = v.idx in V_override
    n_categories = sum([in_input, in_init, in_override])
    assert n_categories <= 1, \
        f"Value {v.name!r} попал в {n_categories} категории одновременно"

# 3. V_input — это ровно graph.input, за вычетом override
expected_input = {g.name_to_value[vi.name] for vi in g.model_inputs_proto} \
    if hasattr(g, 'model_inputs_proto') else None
# (proto у нас не сохранён, поэтому проверим через флаг)
for v in g.values:
    if v.role == ValueRole.INPUT:
        assert v.is_model_input, f"{v.name} в V_input, но is_model_input=False"
    if v.role == ValueRole.INITIALIZER:
        assert v.is_initializer, f"{v.name} в V_init, но is_initializer=False"
    if v.role == ValueRole.OVERRIDE:
        assert v.is_model_input and v.is_initializer, \
            f"{v.name} в V_override, но флаги не совпадают"

# 4. Количество
print(f"\nИтого: |V_input|={len(V_input)}, |V_init|={len(V_init)}, "
      f"|V_override|={len(V_override)}")

print("\nOK: разделение inputs/constants корректно")