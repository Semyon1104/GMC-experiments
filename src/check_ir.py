from common import MINI_RESNET
from onnx_parser import load_onnx, ValueRole

g = load_onnx(MINI_RESNET)

print(f"values: {len(g.values)}, nodes: {len(g.nodes)}")
print(f"initializers: {len(g.initializers)}")

# 1. Все значения имеют dtype?
missing_dtype = [v for v in g.values if v.dtype is None]
print("values without dtype:", [(v.idx, v.name) for v in missing_dtype])
assert not missing_dtype, "у всех значений должен быть dtype"

# 2. Все значения имеют shape?
missing_shape = [v for v in g.values if v.shape is None]
print("values without shape:", [(v.idx, v.name) for v in missing_shape])
assert not missing_shape, "у всех значений должна быть shape"

# 3. Кто такой x и куда он идёт?
x_idx = g.name_to_value["x"]
x = g.values[x_idx]
print(f"\nx idx={x_idx}, role={x.role.value}, shape={x.shape}, dtype={x.dtype}")
print(f"x consumers: {[(n, g.nodes[n].op_type) for n in x.consumers]}")

# 4. Куда идут Identity
print("\nIdentity-узлы:")
for n in g.nodes:
    if n.op_type != "Identity":
        continue
    in_v = g.values[n.inputs[0]]
    out_v = g.values[n.outputs[0]]
    print(f"  [{n.idx}] {in_v.name!r} ({in_v.role.value}) -> {out_v.name!r} "
          f"-> consumers {[(c, g.nodes[c].op_type) for c in out_v.consumers]}")

# 5. Проверка: у каждого промежуточного значения есть producer
for v in g.values:
    if v.role in (ValueRole.INTERMEDIATE, ValueRole.OUTPUT):
        assert v.producer is not None, f"no producer for {v.name}"

print("\nOK: IR корректен")

for n in g.nodes:
    if n.op_type == "Identity":
        in_v = g.values[n.inputs[0]]
        assert in_v.role == ValueRole.INITIALIZER, \
            f"Identity[{n.idx}] input is {in_v.role}, expected INITIALIZER"

# Сколько Identity имеют ровно одного consumer'а?
for n in g.nodes:
    if n.op_type == "Identity":
        out_v = g.values[n.outputs[0]]
        assert len(out_v.consumers) == 1, \
            f"Identity[{n.idx}] output has {len(out_v.consumers)} consumers"
print("OK: все Identity — на initializer'ах, с одним consumer'ом")