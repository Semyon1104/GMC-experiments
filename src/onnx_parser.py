from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import onnx
from onnx import TensorProto


class ValueRole(Enum):
    INPUT = "input"
    INITIALIZER = "initializer"
    OVERRIDE = "override"          # и в initializer, и в graph.input
    INTERMEDIATE = "intermediate"
    OUTPUT = "output"


@dataclass
class Value:
    name: str
    idx: int = -1
    producer: Optional[int] = None       # индекс Node, который производит значение
    consumers: list[int] = field(default_factory=list)  # индексы Node, которые потребляют
    shape: Optional[list] = None         # list[int | str | None] или None
    dtype: Optional[int] = None          # onnx.TensorProto.DataType как int
    role: ValueRole = ValueRole.INTERMEDIATE
    is_model_input: bool = False
    is_model_output: bool = False
    is_initializer: bool = False


@dataclass
class Node:
    op_type: str
    idx: int = -1
    name: str = ""
    inputs: list[int] = field(default_factory=list)    # индексы Value
    outputs: list[int] = field(default_factory=list)   # индексы Value
    attributes: dict = field(default_factory=dict)     # имя -> значение (упрощённо)


@dataclass
class Graph:
    values: list[Value] = field(default_factory=list)
    nodes: list[Node] = field(default_factory=list)
    name_to_value: dict[str, int] = field(default_factory=dict)
    name_to_node: dict[str, int] = field(default_factory=dict)

    # удобные ссылки
    model_inputs: list[int] = field(default_factory=list)
    model_outputs: list[int] = field(default_factory=list)
    initializers: list[int] = field(default_factory=list)


def _shape_from_value_info(vi) -> Optional[list]:
    """Достаёт список размерностей из ValueInfoProto. None, если неизвестно."""
    if not vi.type.HasField("tensor_type"):
        return None
    tt = vi.type.tensor_type
    if not tt.HasField("shape"):
        return None
    dims = []
    for d in tt.shape.dim:
        if d.HasField("dim_value"):
            dims.append(d.dim_value)
        elif d.HasField("dim_param"):
            dims.append(d.dim_param)   # символьная размерность
        else:
            dims.append(None)
    return dims


def _dtype_from_value_info(vi) -> Optional[int]:
    if not vi.type.HasField("tensor_type"):
        return None
    return vi.type.tensor_type.elem_type


def _attr_to_python(attr):
    """Упрощённое преобразование ONNX-атрибута в Python-значение."""
    import onnx.helper as h
    from onnx import AttributeProto

    if attr.type == AttributeProto.INT:
        return attr.i
    if attr.type == AttributeProto.FLOAT:
        return attr.f
    if attr.type == AttributeProto.STRING:
        return attr.s.decode("utf-8")
    if attr.type == AttributeProto.INTS:
        return list(attr.ints)
    if attr.type == AttributeProto.FLOATS:
        return list(attr.floats)
    if attr.type == AttributeProto.STRINGS:
        return [s.decode("utf-8") for s in attr.strings]
    if attr.type == AttributeProto.TENSOR:
        return h.get_attribute_value(attr)
    if attr.type == AttributeProto.TENSORS:
        return h.get_attribute_value(attr)
    # для остальных типов оставляем сырое значение
    return h.get_attribute_value(attr)


def load_onnx(path: str) -> Graph:
    model = onnx.load(path)
    g_proto = model.graph

    graph = Graph()

    # ---------- 1. Собираем имена и роли ----------
    init_names = {t.name for t in g_proto.initializer}
    input_names = {vi.name for vi in g_proto.input}
    output_names = {vi.name for vi in g_proto.output}

    # Все имена, которые упоминаются в узлах
    all_names: set[str] = set()
    for n in g_proto.node:
        for name in n.input:
            if name:            # пустая строка = опциональный вход
                all_names.add(name)
        for name in n.output:
            if name:
                all_names.add(name)
    all_names |= input_names | output_names | init_names

    # ---------- 2. Создаём Value для каждого имени ----------
    for name in sorted(all_names):
        idx = len(graph.values)
        v = Value(name=name, idx=idx)

        if name in init_names and name in input_names:
            v.role = ValueRole.OVERRIDE
            v.is_model_input = True
            v.is_initializer = True
        elif name in init_names:
            v.role = ValueRole.INITIALIZER
            v.is_initializer = True
        elif name in input_names:
            v.role = ValueRole.INPUT
            v.is_model_input = True
        else:
            v.role = ValueRole.INTERMEDIATE

        if name in output_names:
            v.is_model_output = True

        graph.name_to_value[name] = idx
        graph.values.append(v)

    # ---------- 3. Заполняем shape/dtype из graph.input ----------
    for vi in g_proto.input:
        idx = graph.name_to_value[vi.name]
        graph.values[idx].shape = _shape_from_value_info(vi)
        graph.values[idx].dtype = _dtype_from_value_info(vi)

    # ---------- 4. Заполняем shape/dtype из graph.output ----------
    for vi in g_proto.output:
        idx = graph.name_to_value[vi.name]
        # не перетираем, если уже есть
        if graph.values[idx].shape is None:
            graph.values[idx].shape = _shape_from_value_info(vi)
        if graph.values[idx].dtype is None:
            graph.values[idx].dtype = _dtype_from_value_info(vi)

    # ---------- 5. Заполняем shape/dtype из value_info (если есть) ----------
    for vi in g_proto.value_info:
        idx = graph.name_to_value.get(vi.name)
        if idx is None:
            continue
        if graph.values[idx].shape is None:
            graph.values[idx].shape = _shape_from_value_info(vi)
        if graph.values[idx].dtype is None:
            graph.values[idx].dtype = _dtype_from_value_info(vi)

    # ---------- 5b. Заполняем shape/dtype из initializer'ов ----------
    for t in g_proto.initializer:
        idx = graph.name_to_value[t.name]
        graph.values[idx].dtype = t.data_type
        if graph.values[idx].shape is None:
            graph.values[idx].shape = list(t.dims)

    # ---------- 6. Создаём Node и связи producer/consumers ----------
    for node_idx, n in enumerate(g_proto.node):
        node = Node(op_type=n.op_type, name=n.name or f"{n.op_type}_{node_idx}")
        node.idx = node_idx

        for name in n.input:
            if not name:
                continue
            vidx = graph.name_to_value[name]
            node.inputs.append(vidx)
            graph.values[vidx].consumers.append(node_idx)

        for name in n.output:
            if not name:
                continue
            vidx = graph.name_to_value[name]
            node.outputs.append(vidx)
            # producer должен быть один
            if graph.values[vidx].producer is not None:
                raise ValueError(
                    f"Value '{name}' has multiple producers: "
                    f"{graph.values[vidx].producer} and {node_idx}"
                )
            graph.values[vidx].producer = node_idx

        for attr in n.attribute:
            node.attributes[attr.name] = _attr_to_python(attr)

        graph.name_to_node[node.name] = node_idx
        graph.nodes.append(node)

    # ---------- 7. Ссылки на входы/выходы/initializer'ы ----------
    graph.model_inputs = [graph.name_to_value[vi.name] for vi in g_proto.input]
    graph.model_outputs = [graph.name_to_value[vi.name] for vi in g_proto.output]
    graph.initializers = [graph.name_to_value[t.name] for t in g_proto.initializer]

    return graph