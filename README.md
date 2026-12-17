<div align="center">
  <img src="assets/exaone_logo.png" alt="EXAONE Tabular" width="160">
  <h1>EXAONE Tabular</h1>
</div>

<br>

<div align="center">
  <a href="https://huggingface.co/LG-AI-Research/EXAONE-Tabular" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/🤗-HuggingFace-FC926C?style=for-the-badge" alt="HuggingFace">
  </a>
  <a href="https://github.com/LGAI-Research/EXAONE-Tabular" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/🖥️-GitHub-2B3137?style=for-the-badge" alt="GitHub">
  </a>
  <br><br>
  <strong>EXAONE Tabular v1.5 is here.</strong>
</div>

<br><br>

**EXAONE Tabular** is a transformer-based **foundation model for tabular data** that solves
**classification** and **regression** through **in-context learning**: you pass the labeled
rows to `fit` and the model predicts new rows — **no gradient
updates and no per-dataset training**.

This repository is the **`exaonetabular` inference runtime** — a self-contained package
that loads a released checkpoint and serves predictions through a small, scikit-learn-style API.
The code here is permissively licensed; the released **weights are non-commercial** — see
[License](#license).

`EXAONETabularClassifier` and `EXAONETabularRegressor` each fetch their own weights on the
first `fit`. To load them immediately, use `from_pretrained()`. See
[Available checkpoints](#available-checkpoints).

For more details, please refer to the [GitHub repository](https://github.com/LGAI-Research/EXAONE-Tabular) and [v1.0 Technical Report](EXAONE_Tabular_v1.0_Technical_Report.pdf)


## Model Configuration

### v1.5

| Module | Embedding dimension | Attention heads | Transformer layers |
|---|---:|---:|---:|
| Column | 256 | 8 | 6 |
| Row | 256 | 8 | 6 |
| Context | 1,024 | 16 | 24 |

- Total parameters
  - Classification: 216,263,930 (≈216.3M)
  - Regression: 217,266,135 (≈217.3M)

### v1.0

<div style="background-color: rgba(128, 128, 128, 0.1); border-radius: 12px; padding: 12px 24px;">

- Model Type: In-context tabular foundation model (Cross-axis Summary Transformer (CAST))

- Embedding dimension: 192
- Attention heads: 6
- Transformer layers: 12
- Feed-forward expansion: 4x
- MLP sharing: Single
- Feature-attention operations per layer: 2
- Item-summary tokens per item: 3
- Feature-summary tokens per feature: 32
- Attention normalization: SSMax

Item-summary tokens have shape `[batch, items, 3, width]` and are concatenated
with cell representations along the feature axis. Feature-summary tokens have
shape `[batch, 32, features, width]` and are concatenated with support-item
representations along the item axis.

- Total parameters
  - Classification: 20,807,866 (≈20.8M)
  - Regression: 21,110,247 (≈21.1M)

</div>

The diagram below shows how item-summary and feature-summary tokens are arranged across CAST's
feature and item axes.

<p align="center">
  <img src="assets/cast_summary_token_layout.png" alt="CAST item-summary and feature-summary token layout" width="100%">
</p>


## Evaluation Results

The figures and tables below report results for **EXAONE Tabular v1.0**.

### TabArena

EXAONE Tabular achieves an overall Elo of **1,755** on TabArena without per-dataset tuning or ensembling. It ranks second overall, first on classification with an Elo of **1,759**, and second on regression with an Elo of **1,883**, while using approximately 21M parameters.

All TabArena results reported below are taken from the official [TabArena leaderboard](https://huggingface.co/spaces/TabArena/leaderboard).

<div align="center">
  <img src="figures/tabarena_overall_elo_model_parameters.svg" alt="Overall TabArena Elo versus model parameters" width="92%">
  <br>
  <em>Figure 1. Overall TabArena Elo versus model size. EXAONE Tabular achieves competitive performance with approximately 21M parameters.</em>
</div>

<div align="center">
  <img src="figures/tabarena_elo_cls_reg.svg" alt="TabArena classification Elo on the left and regression Elo on the right" width="94%">
  <br>
  <em>Figure 2. TabArena Elo scores on classification (left) and regression (right) tasks.</em>
</div>

**Table 1.** *TabArena Elo scores and computational costs. Training and prediction costs are median seconds per 1,000 samples.*

| Model type | Model | Configuration | Overall Elo ↑ | Cls. Elo ↑ | Reg. Elo ↑ | Cost: train / predict (s/1K) ↓ |
|:--|:--|:--|--:|--:|--:|--:|
| **Foundation Model** | **EXAONE Tabular** | **Default** | **1,755** | **1,759** | **1,883** | **5.79 / 0.605** |
| Foundation Model | TabFM | Default | 1,765 | 1,746 | 1,993 | 38.81 / 6.985 |
| Foundation Model | TabPFN-3 | Default | 1,642 | 1,635 | 1,793 | 3.66 / 0.399 |
| Foundation Model | TabPFN-2.6 | Default | 1,592 | 1,586 | 1,734 | 5.48 / 0.555 |
| Foundation Model | RealTabPFN-2.5 | Tuned + ensembled | 1,572 | 1,562 | 1,731 | 2,040.22 / 8.908 |
| Foundation Model | TabICLv2 | Default | 1,569 | 1,574 | 1,672 | 2.05 / 0.151 |
| Neural Network | RealMLP | Tuned + ensembled | 1,482 | 1,468 | 1,648 | 2,950.72 / 11.975 |
| Foundation Model | TabDPT | Tuned + ensembled | 1,437 | 1,398 | 1,715 | 4,910.38 / 286.537 |
| Neural Network | TabM | Tuned + ensembled | 1,426 | 1,446 | 1,449 | 2,450.13 / 2.247 |
| Tree-based | LightGBM | Tuned + ensembled | 1,410 | 1,415 | 1,477 | 417.05 / 2.639 |
| Tree-based | CatBoost | Tuned + ensembled | 1,398 | 1,398 | 1,484 | 1,346.21 / 0.344 |
| Tree-based | XGBoost | Tuned + ensembled | 1,357 | 1,364 | 1,404 | 693.49 / 1.689 |
| Foundation Model | TabSwift | Default | 1,334 | 1,339 | 1,397 | 1.18 / 0.072 |
| Foundation Model | Nori-30M | Default | 1,156 | — | 1,753 | 0.53 / 0.080 |

Elo scores are reported for the same configuration shown in the `Configuration` column. Cost is the median training and prediction time per 1,000 samples from the overall TabArena results; lower is better. Nori-30M has no classification result in the source data.

### ScoringBench

The results below are taken from the official [ScoringBench leaderboard](https://scoringbench.com/). The reported average ranks were computed against the full ScoringBench comparison pool of 51 model entries across 102 datasets. Figure 3 visualizes a selected set of 28 models, while Table 2 displays only the 10 model families that overlap with the TabArena table; neither the figure nor the table recomputes ranks on these subsets.

<div align="center">
  <img src="figures/scoringbench_r2_crps_site_style_tikz.svg" alt="ScoringBench R-squared and CRPS mean ranks" width="92%">
  <br>
  <em>Figure 3. Mean-rank comparison on ScoringBench across R² and CRPS; lower ranks are better.</em>
</div>

**Table 2.** *ScoringBench average ranks for models also included in the TabArena comparison. Lower is better.*

| Model | R² average rank ↓ | CRPS average rank ↓ |
|:--|--:|--:|
| **EXAONE Tabular** | **8.75** | **6.07** |
| TabPFN-3 | 10.03 | 6.16 |
| Nori-30M | 14.90 | 11.59 |
| TabICLv2 | 15.99 | 11.88 |
| TabPFN-2.6 | 16.87 | 18.89 |
| RealTabPFN-2.5 | 20.70 | 19.96 |
| CatBoost | 33.52 | 34.62 |
| TabM | 35.95 | 33.79 |
| RealMLP | 36.14 | 34.05 |
| XGBoost | 38.83 | 38.76 |

The benchmark-specific ScoringBench entries for RealTabPFN-2.5, CatBoost, TabM, RealMLP, and XGBoost are `tabpfn_realv2_5`, `catboost_quantile`, `tabm_d`, `pytabkit_realmlp_td`, and `xgb_vector`, respectively. Models are matched across the two benchmarks by model family, so their configurations may differ: for example, Table 1 reports the tuned-and-ensembled RealTabPFN-2.5, whereas Table 2 uses the `tabpfn_realv2_5` entry evaluated by ScoringBench.


## Requirements

- **Python** ≥ 3.11
- **Linux** with an **NVIDIA CUDA GPU**. CPU inference is unsupported in v1.5.
- **PyTorch** ≥ 2.6, < 3 with CUDA support and the native CUDA memory allocator
- NumPy ≥ 1.26, < 3 · pandas ≥ 2 · psutil · scikit-learn ≥ 1.7.2, < 2 · safetensors ≥ 0.4 · huggingface_hub ≥ 0.24

Install the package — the dependencies above come with it:

```bash
pip install "exaonetabular @ git+https://github.com/LGAI-Research/EXAONE-Tabular.git@v1.5"
```

From a checkout, `pip install .` (add `-e` for an editable install) or `uv sync` do the same.

For optional Triton kernels, use `pip install '.[kernels]'`. Compilation requires a C compiler
and Python development headers. For the AutoGluon classifier, use `pip install '.[autogluon]'`.

`huggingface_hub` is included, so `from_pretrained` can fetch the released weights out of the box.
Downloads honor the standard Hub environment (`HF_HOME` for the cache, `HF_TOKEN` for a gated repo).

Verify the install:

```python
import exaonetabular
print(exaonetabular.__version__)
```

> Dependency ranges are declared in
> [`pyproject.toml`](pyproject.toml)
> (distribution name `exaonetabular`).


## Quickstart

EXAONE Tabular ships as **scikit-learn-style estimators**. `EXAONETabularClassifier` and
`EXAONETabularRegressor` both expose the familiar `fit` / `predict` surface, return `self` from
`fit`, and set the usual fitted attributes — `classes_`, `n_classes_` and `n_features_in_` on the
classifier, `n_features_in_` on the regressor — so they slot into the workflow you already use,
including as the final step of a `sklearn.pipeline.Pipeline`. `predict_proba` is classification
only; the regressor returns point estimates from `predict`.

Choose one of the following initializations.

```python
from exaonetabular import EXAONETabularClassifier

model = EXAONETabularClassifier()                 # Base
model = EXAONETabularClassifier(preset="fast")    # Fast
model = EXAONETabularClassifier(device="cuda:1")  # Base on the second GPU
```

Both estimators default to `device="cuda"`, the current PyTorch CUDA device.
The constructor stores your settings. The first `fit` loads the weights onto the GPU.
Subsequent calls to `fit` reuse the weights and replace the training context.

- **Base** (default) uses a fixed ensemble of 32 members split into two equal groups.
- **Fast** uses one member with robust scaling. Each preset has its own classification and regression weights.

The classification and regression examples below use built-in scikit-learn datasets.

> **Inputs.** Pass a 2-D NumPy array, a pandas DataFrame or a dictionary of columns as `X`.
> Keep the same column order at prediction time. `y` is 1-D with one nonmissing label or
> regression target per row.

> **scikit-learn interop.** Both estimators inherit from `BaseEstimator` and support
> `get_params`, `set_params`, `score` and `sklearn.base.clone`. After changing parameters
> or cloning an estimator, call `fit` before predicting.

<details open>
<summary><b>Classification</b></summary>

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from exaonetabular import EXAONETabularClassifier

X_train, X_test, y_train, y_test = train_test_split(
    *load_breast_cancer(return_X_y=True), test_size=0.25, random_state=0
)

clf = EXAONETabularClassifier()  # Base

clf.fit(X_train, y_train)              # no training — stores context + fits preprocessors
proba  = clf.predict_proba(X_test)     # (n_samples, n_classes)
labels = clf.predict(X_test)           # (n_samples,)
```

Each group aligns the class labels, averages the member logits and applies softmax.
The classifier averages the resulting probabilities across groups.

Datasets with more than the model's class capacity are handled automatically via **ECOC**;
tables wider than the feature limit are reduced by built-in
[**feature selection**](#feature-selection-wide-tables).

To use the same data with a scikit-learn `Pipeline`, put the classifier last.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipeline = make_pipeline(StandardScaler(), EXAONETabularClassifier(preset="fast"))
pipeline.fit(X_train, y_train)
labels = pipeline.predict(X_test)
```

</details>

<details open>
<summary><b>Regression</b></summary>

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from exaonetabular import EXAONETabularRegressor

X_train, X_test, y_train, y_test = train_test_split(
    *load_diabetes(return_X_y=True), test_size=0.25, random_state=0
)

reg = EXAONETabularRegressor(preset="fast")  # Fast

reg.fit(X_train, y_train)          # stores context and fitted transforms
y_pred = reg.predict(X_test)       # (n_samples,) float64 point estimates
```

The head predicts 999 quantiles per row. The regressor restores each member's quantiles to
the original target scale in `float64` and averages them to obtain a point estimate.
It then averages the member estimates within each group and the predictions across groups.

Targets use support-fitted population standardization and member-specific sign flips;
prediction reverses both. Targets must be finite.
</details>

> **NaNs and categoricals.** Both estimators infer categorical columns, including text columns.
> To override this, pass `fit(X, y, categorical_mask=mask)` with a 1-D boolean NumPy array
> containing one flag per input column. Missing and unseen categories share code `-1`.

### Overrides

`from_pretrained` accepts the same settings as the constructor and loads the weights immediately.

```python
clf = EXAONETabularClassifier.from_pretrained(
    device="cuda:0",
    preset="base",
    ensemble_count=8, n_groups=2, seed=0,
    revision="main",           # use a tag or commit to pin the Hub revision
    max_vram_bytes=24 << 30,   # cap the GPU memory budget (see Out-of-memory below)
)

# To use a local v1.5 checkpoint, pass its path to the constructor.
local_clf = EXAONETabularClassifier(weights="/path/to/my-classifier.safetensors")
```

You can also redirect the weights without touching code via the environment:
`EXAONETABULAR_CLASSIFIER_WEIGHTS` / `EXAONETABULAR_REGRESSOR_WEIGHTS` (a local path or a repo id).

> **Precision.** The runtime converts numerical inputs to `float32` before preprocessing.
> Nearby values with a large common offset can become identical. Subtract the offset in
> `float64` before calling `fit` and apply the same offset to new rows.

<details>
<summary><b>Advanced options for ensembles and checkpoints</b></summary>

For Base, `ensemble_count` sets the total number of members and `n_groups` sets the number
of equal groups. Each group uses power transforms, identity and robust scaling in a 1:1:2
ratio, so `ensemble_count` must be a multiple of `4 * n_groups`. For example,
`ensemble_count=24, n_groups=3` gives each group two power, two identity and four robust
members. All groups share the same weights and use consecutive seeds starting at `seed`.
Fast always uses a single robust member.

By default, `fit` caches the context if host memory allows. Otherwise, the estimator
recomputes it for each prediction request and keeps the full ensemble. Set `keep_context=False`
to skip caching. With caching enabled, setting `adaptive_ensemble=True` lets Base reduce
the number of members per group at fit time while keeping the group count fixed.
For example, with two groups, Base tries 32, 16 and then 8 members in total. If the
smallest configuration still exceeds the cache budget, it runs without caching.

An explicit `weights` argument takes precedence over the environment variable, which in turn
overrides the default Hub source. Pass a local file, a directory or a Hub repo ID.
Use `hf://owner/repo` to distinguish a Hub repository from a local path.
Local directories and custom repositories default to `classification.safetensors` or
`regression.safetensors`. Set `filename` to select another file, `cache_dir` to choose
a Hub cache and `warmup=False` to skip Triton precompilation.
</details>


### Feature selection (wide tables)

Both estimators fit preprocessing on the support set and reuse it for queries. Numerical
columns in Base use a mix of power transforms, identity and robust scaling across members.
Fast uses robust scaling. Categorical columns use
support-fitted ordinal codes; columns with more than 50 categories also add log-count features.

By default, each member uses a Latin column permutation and keeps at most **500 columns**
after preprocessing. Set `column_cap` to change the limit. `n_features_in_` retains the
original width.

### Controlling the GPU memory budget

Before running, the estimator measures the GPU and plans how many ensemble members
to run at once and how to split query rows into batches. `max_vram_bytes` sets the
GPU memory budget explicitly.

```python
clf = EXAONETabularClassifier.from_pretrained(device="cuda:0", max_vram_bytes=24 << 30)
```

This setting can lower the PyTorch allocator limit for **the entire process** on the
selected GPU. Other models in that process share the limit. A later call with a larger
value or no limit does not restore it. Use a separate process to isolate the limit.

**To spend a proportion of the GPU, compute the bytes yourself** — there is no
separate fraction argument, because the proportion is only meaningful once you
choose what it is a proportion *of*:

```python
import torch

free, total = torch.cuda.mem_get_info(0)   # free = unused now, total = card capacity
clf = EXAONETabularClassifier.from_pretrained(
    device="cuda:0",
    max_vram_bytes=int(0.7 * free),    # 70% of what is actually free right now
)
```

> **Pick the denominator deliberately.** `total` is the card's capacity; `free` is
> what is unused at that moment. On a shared GPU a fraction of `total` can exceed
> what your process is able to obtain, which plans a forward that cannot run — use
> `free` unless you own the whole device.

### Out-of-memory and memory fragmentation

Large support sets on a memory-constrained GPU can trigger a CUDA out-of-memory
error. The planner can also raise `ResourceError` if it cannot find a feasible plan.
With `clf` and `X_test` from the classification example, you can retry a failed prediction
with smaller query batches.

```python
import torch

try:
    proba = clf.predict_proba(X_test)
except torch.cuda.OutOfMemoryError:
    proba = clf.predict_proba(X_test, batch_rows=16)
```

Before concluding the model does not fit, check whether the failure is
**external fragmentation** rather than a true capacity limit. In the CUDA error,
compare the amount it *tried to allocate* against the `reserved but unallocated`
figure. A large reserved but unallocated amount can indicate fragmentation.
In that case, try PyTorch's expandable-segments allocator.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python your_script.py
```

> It is a **process-global** setting and must be present in the environment
> **before** CUDA initializes.

If memory is still tight, try the following steps.

1. **Lower `max_vram_bytes`** to encourage smaller batches. The planner must still
   be able to fit the smallest batch.
2. **Lower `ensemble_count`** or use `preset="fast"` to run a single member.
3. **Shrink the in-context support set** by passing fewer rows to `fit`.
4. **Use a larger GPU.**


## Available checkpoints

By default, the runtime downloads `config.json` and the v1.5 file for the selected task and preset from
[LG-AI-Research/EXAONE-Tabular](https://huggingface.co/LG-AI-Research/EXAONE-Tabular)
at revision `main` and reuses the Hugging Face cache.

| Preset | File | Task | Head | Dtype |
|---|---|---|---|---|
| Base | `v1.5/exaone-tabular-classifier-v1.5_default.safetensors` | Classification | 10-class | float32 |
| Base | `v1.5/exaone-tabular-regressor-v1.5_default.safetensors` | Regression | 999 quantiles | float32 |
| Fast | `v1.5/exaone-tabular-classifier-v1.5_fast.safetensors` | Classification | 10-class | float32 |
| Fast | `v1.5/exaone-tabular-regressor-v1.5_fast.safetensors` | Regression | 999 quantiles | float32 |

For both presets, the classifier handles more than 10 classes via ECOC and the regressor
returns one point estimate per row. Each checkpoint contains only tensors for its task.

The loader checks tensor names, shapes and dtypes. Set `expected_digest` to a trusted
SHA-256 digest to verify the exact file.

For v1.0 checkpoints, use the [v1.0 source snapshot](https://github.com/LGAI-Research/EXAONE-Tabular/tree/d149d0f0441053f0cf6b2b45f4b2067a81619cf9)
in a separate environment. The two versions use different checkpoint formats.


## Intended use

EXAONE Tabular is intended for **supervised tabular** classification and regression on structured
(row/column) data, for datasets within the tested sample/feature envelope. High-dimensional inputs
are handled by built-in [feature selection](#feature-selection-wide-tables); large support sets are
subsampled. Use of the released weights is limited to
**non-commercial research and educational** purposes by the EXAONE model license.

**Not intended for:** unstructured data (images, raw text, audio, video); inputs substantially
beyond the tested envelope, where accuracy and runtime are not guaranteed; any **commercial** use
of the released weights, or any use excluded by the [license](#license).


## Limitation

**Class-Count Handling**.
The native classification head supports up to 10 classes. Datasets with larger label
spaces are handled through an ECOC-based decomposition at inference time. This procedure requires
multiple predictions and therefore increases inference cost as the number of classes grows.

**Large-Context Inference**.
With `keep_context=True` (the default), the estimator reuses cached support representations
when they fit in host memory. Otherwise it recomputes them per request.
Support sets beyond the configured inference limit are currently subsampled.
Large requests can exhaust host memory even when GPU memory is sufficient.
Split query rows across calls to limit request size. The `batch_rows` argument to
`predict` and `predict_proba` limits rows per internal batch.

**Inputs and refitting**.
Copy reversed array views before use and convert nullable numeric pandas columns to
NumPy-backed floats with missing values represented as NaN. A failed refit can discard
the previous context. Fit a separate estimator if the current one must remain available.


## License

Two licenses apply, to two different things:

- **The code in this repository** — the `exaonetabular` inference runtime — is released under the
  [BSD-3-Clause-LG AI Research License](LICENSE), which permits commercial use.
- **The released model weights** are licensed separately under the **EXAONE AI Model License
  Agreement 1.2 - NC**, which limits use to non-commercial research and education. The full terms
  ship with the weights on the [Hugging Face repository](https://huggingface.co/LG-AI-Research/EXAONE-Tabular).

Installing this package therefore does not grant commercial rights to the weights it downloads.


## Citation

```bibtex
@article{eo2026exaonetabular,
  title         = {EXAONE Tabular 1.0: Technical Report},
  author        = {Eo, Moonjung and Suh, Min-Kook and Cho, Hye-Seung and Kim, Jiwon and Kim, Seoyoon and Nam, Sangjun and Lee, Soonyoung},
  year          = {2026},
  eprint        = {2608.25774},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## Contact

LG AI Research Technical Support: contact_us@lgresearch.ai
