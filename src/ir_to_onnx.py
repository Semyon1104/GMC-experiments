import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

from onnx_parser import ValueRole


# Соответствие onnx.TensorProto.DataType <-> numpy dtype
ONNX_TO_NP = {
    TensorProto.FLOAT:    np.float32,
    TensorProto.DOUBLE:   np.float64,
    TensorProto.FLOAT16:  np.float16,
    TensorProto.INT8:     np.int8,
    TensorProto.INT16:    np.int16,
    TensorProto.INT32:    np.int32,
    TensorProto.INT64:    np.int64,
    TensorProto.UINT8:    np.uint8,
    TensorProto.BOOL:     np.bool_,
}


def _value_info(name, dtype, shape):
    """Собирает ValueInfoProto с формой и типом."""
    if shape is None:
        shape = []
    dims = []
    for d in shape:
        if isinstance(d, int):
            dims.append(d)
        elif isinstance(d, str):
            dims.append(d)      # символьная размерность
        else:
            dims.append(None)   # неизвестная
    # None в dims -> используем пустой TensorShapeProto.Dimension
    tensor_type = helper.make_tensor_type_proto(dtype, dims)
    return helper.make_value_info(name, tensor_type)


def ir_to_onnx(g, initializer_values: dict, opset: int = 13):
    """Собирает onnx.ModelProto из нашего Graph.

    initializer_values: dict[name -> np.ndarray] — значения всех initializer'ов
    (исходных + новых после folding).
    """
    nodes_proto = []

    # ---------- 1. Узлы ----------
    for n in g.nodes:
        inputs = [g.values[v].name for v in n.inputs]
        outputs = [g.values[v].name for v in n.outputs]

        # Преобразуем атрибуты обратно в onnx-формат
        attrs = {}
        for k, v in n.attributes.items():
            if isinstance(v, bool):
                attrs[k] = int(v)
            elif isinstance(v, int):
                attrs[k] = v
            elif isinstance(v, float):
                attrs[k] = v
            elif isinstance(v, str):
                attrs[k] = v
            elif isinstance(v, (list, tuple)):
                # ints/floats/strings
                if all(isinstance(x, int) for x in v):
                    attrs[k] = list(v)
                elif all(isinstance(x, float) for x in v):
                    attrs[k] = list(v)
                elif all(isinstance(x, str) for x in v):
                    attrs[k] = list(v)
            # numpy arrays / tensors пропускаем — для mini_resnet их нет

        node_proto = helper.make_node(
            op_type=n.op_type,
            inputs=inputs,
            outputs=outputs,
            name=n.name or f"{n.op_type}_{n.idx}",
            **attrs,
        )
        nodes_proto.append(node_proto)

    # ---------- 2. graph.input ----------
    inputs_proto = []
    for v in g.values:
        if v.role != ValueRole.INPUT:
            continue
        inputs_proto.append(_value_info(v.name, v.dtype or TensorProto.FLOAT, v.shape))

    # ---------- 3. graph.output ----------
    outputs_proto = []
    for v in g.values:
        if not v.is_model_output:
            continue
        outputs_proto.append(_value_info(v.name, v.dtype or TensorProto.FLOAT, v.shape))

    # ---------- 4. graph.initializer ----------
    initializers_proto = []
    for v in g.values:
        if v.role != ValueRole.INITIALIZER:
            continue
        if v.name not in initializer_values:
            raise ValueError(f"initializer {v.name!r} нет в initializer_values")
        arr = initializer_values[v.name]
        initializers_proto.append(numpy_helper.from_array(arr, v.name))

    # ---------- 5. graph.value_info (для промежуточных) ----------
    value_info_proto = []
    for v in g.values:
        if v.role in (ValueRole.INPUT, ValueRole.INITIALIZER, ValueRole.OVERRIDE):
            continue
        if v.is_model_output:
            continue
        if v.shape is None:
            continue
        value_info_proto.append(_value_info(v.name, v.dtype or TensorProto.FLOAT, v.shape))

    # ---------- 6. Собираем GraphProto ----------
    graph_proto = helper.make_graph(
        nodes_proto,
        "mini_resnet_folded",
        inputs_proto,
        outputs_proto,
        initializer=initializers_proto,
        value_info=value_info_proto,
    )

    # ---------- 7. ModelProto ----------
    model_proto = helper.make_model(
        graph_proto,
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="ir_to_onnx",
    )
    model_proto.ir_version = 10    # совместимо с opset 13
    return model_proto