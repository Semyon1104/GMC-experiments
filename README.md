# GMC-experiments

Репозиторий: <https://github.com/Semyon1104/GMC-experiments>

Эксперименты по **матричному представлению вычислительного графа ONNX-модели**, выделению
аффинных регионов и исключению внутренних переменных (прототип идей GMC — Graph-Matrix Compiler).

## Что реализовано

1. Парсинг ONNX-графа в структуру «значения `V` + операторы `O`» (`src/onnx_parser.py`).
2. Структурные матрицы:
   - `B_in` (`|V| × |O|`): `B_in[v, o] = 1`, если значение `v` подаётся на вход оператору `o`;
   - `B_out` (`|O| × |V|`): `B_out[o, v] = 1`, если оператор `o` производит значение `v`;
   - `A_op = sgn(B_out · B_in)` (`|O| × |O|`).
3. Маски:
   - `kappa_V` — константные значения (инициализаторы + распространение через `Identity`);
   - `alpha_V` — аффинные значения;
   - `alpha_O` — аффинные операторы (сохраняют аффинность);
   - `alpha_V` и `alpha_O` уточняются итеративно до неподвижной точки.
4. Аффинные регионы: `A_aff = D_alpha · A_op · D_alpha`, `W = A_aff ∨ A_affᵀ`,
   регионы — компоненты связности `W`.
5. Матрицы региона `T, S, b, O, P, c`:
   `v = T·v + S·x + b`, `y = O·v + P·x + c`,
   где `x` — входы региона, `v` — внутренние значения, `y` — выходы.
6. Исключение внутренних переменных: `y = (O·S + P)·x + (O·b + c)`;
   для региона `Conv → BN`: `W' = a·W`, `b' = a·b_conv + b_bn`,
   `a = scale / sqrt(var + eps)`, `b_bn = B − a·mean`.
7. Проверка семантики через ONNX Runtime (`max|Δ|` между выходами исходной и преобразованной моделей).

## Модель

`mini_resnet` (PyTorch): вход `1 × 1 × 16 × 16`, `Conv(1→8, 3×3) → BN → ReLU`,
residual-блок (две свёртки `8→8` с BN и ReLU, `Add`, ReLU), `GlobalAveragePool → Flatten → Linear(8→10)`.
Экспортирована в ONNX с `opset 13`, `do_constant_folding=False` (чтобы сохранить 10 узлов `Identity`,
возникающих из-за общих весов BatchNorm), статические формы.

## Результаты (полный прогон `python run_all.py`)

| Показатель | Значение |
|---|---|
| Узлов / значений в `mini_resnet` | 23 / 31 |
| `B_in` | 31 × 23, `nnz = 41` |
| `B_out` | 23 × 31, `nnz = 23` |
| `A_op` | 23 × 23, `nnz = 23` (строго верхнетреугольная) |
| `kappa_V` (константы) | 17 из 31 |
| `alpha_V` (аффинные значения) | 20 из 31 (fixed point; начальное значение — 18) |
| `alpha_O` (аффинные операторы) | 2 из 13 (после свёртки 10 `Identity`) |
| Аффинные регионы | 1 регион: `Conv → BatchNormalization` (2 узла) |
| `T / S / O / P` | `1×1 (nnz 0)` / `1×6 (nnz 2)` / `1×1 (nnz 1)` / `1×6 (nnz 4)`; `b = [0]`, `c = BN_shift(...)` |
| После свёртки `Identity` | 13 узлов, 31 значение |
| После исключения внутренней переменной | 12 узлов, 27 значений |
| `max|Δ|` (исходная vs folded) | `0.00e+00` |
| `max|Δ|` (исходная vs eliminated) | `0.00e+00` |

## Структура репозитория

```
GMC-experiments/
├── README.md
├── requirements.txt
├── run_all.py              # запуск всего пайплайна по порядку
├── .gitignore
├── models/
│   ├── mini_resnet.onnx
│   ├── mini_resnet_folded.onnx
│   ├── mini_resnet_eliminated.onnx
│   └── mini_resnet_weights.pt
└── src/
    ├── common.py           # пути к моделям и build/
    ├── onnx_parser.py      # ONNX -> V, O
    ├── make_mini_resnet.py # генерация модели (PyTorch, опционально)
    ├── check_model.py      # сверка PyTorch vs ONNX Runtime (опционально)
    ├── check_ir.py, check_values.py, check_toposort.py, numbering.py
    ├── b_in.py, b_out.py, a_op.py     # структурные матрицы
    ├── kappa.py, alpha_v.py, rules.py, alpha_fixed_point.py, alpha_propagation.py
    ├── fold_dce.py, check_folding.py  # свёртка Identity (+ DCE) и проверка
    ├── regions.py                     # аффинные регионы
    ├── region_matrices.py             # T, S, b, O, P, c
    └── elimination.py                 # исключение внутренних переменных
```

## Запуск

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python run_all.py
```

Промежуточные `*.pkl` складываются в `build/` (не коммитятся).
Отдельный шаг можно запустить так:

```bash
python src/b_in.py
```

`torch` нужен только для `make_mini_resnet.py` (перегенерация модели) и `check_model.py`
(сверка с PyTorch); остальной пайплайн использует `numpy`, `scipy`, `onnx`, `onnxruntime`.

## Соответствие шагам отчёта

| Скрипт | Шаг |
|---|---|
| `b_in.py`, `b_out.py`, `a_op.py` | 2.2.1 — структурные матрицы |
| `kappa.py`, `alpha_v.py`, `rules.py`, `alpha_fixed_point.py`, `alpha_propagation.py` | 2.2.2 — маски |
| `fold_dce.py`, `check_folding.py` | свёртка `Identity` (подготовка графа) |
| `regions.py` | 2.2.3 — выделение аффинных регионов |
| `region_matrices.py` | 2.2.4 — матрицы региона `T, S, b, O, P, c` |
| `elimination.py` | 2.3.1–2.3.2 — исключение внутренних переменных |
