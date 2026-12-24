# ChipDataKit

A lightweight Python toolkit for EDA data processing, legal 2-D circuit placement synthesis, dynamic ECO sequence generation, and multilevel hypergraph clustering.

The core package requires only Python >= 3.10 and NumPy. Optional extras add Matplotlib visualization, PyTorch CUDA acceleration for hypergraph clustering, and PyTorch Geometric `.pt` export.

## Modules

- **`data_processor` (`cdk-proc`)**: Gate-level Verilog-to-graph conversion with standard-cell library lookup and identifier anonymization, DEF 5.8 / Bookshelf physical metric extraction, streaming 5-D Verilog corpus diversity analysis, dataset legality/uniqueness auditing, and area-balanced multilevel hypergraph clustering (`fast_cluster`) with an optional PyTorch CUDA backend.
- **`layout_generator` (`cdk-gen`)**: Deterministic legal 2-D macro and standard-cell placement generation (`recursive_2d`, `perimeter_macro`, `shelf`), vectorized Rent-rule netlist synthesis, incremental ECO sequence generation (`add`, `delete`, `replace`, `resize`, `rewire`), and an independent $O(N \log N)$ sweep-line legality verifier.

## Supported Formats

| Task | Command / Module | Input Formats | Output Formats |
| :--- | :--- | :--- | :--- |
| Netlist to graph & anonymization | `cdk-proc netlist2pyg` | Gate-level Verilog (`.v`), cell library CSV | `.npz`, PyG `.pt`, summary `.json`, anonymized `.v` |
| Physical layout metrics | `cdk-proc extract-metrics` | DEF 5.8 (`.def`), Bookshelf (`.aux/.nodes/.pl/.nets`) | Text or `.json` report (HPWL, density, 32x32 wire grid, legality) |
| Hypergraph clustering | `cdk-proc fast-cluster` | Bookshelf (`.aux`), synthetic `.npz` | Partition maps, clustered netlist, `.json` metrics |
| Corpus diversity & auditing | `cdk-proc eval-diversity`, `audit-dataset` | Verilog directories, static/ECO dataset directories | `.csv` per-file stats, `.json` summary report |
| Synthetic layout & ECO generation | `cdk-gen generate`, `generate-eco` | Preset name or YAML config (`.yaml`) | `.npz`, PyG `.pt`, Bookshelf, DEF 5.8, `.json`, `.png` |

## Installation

```bash
pip install -e .

# Optional extras
pip install -e ".[viz]"       # Matplotlib layout plotting
pip install -e ".[gpu]"       # PyTorch CUDA/CPU backend for fast_cluster
pip install -e ".[viz,pyg]"   # Plotting + PyTorch Geometric .pt export
pip install -e ".[test]"      # Test dependencies
```

## Quick Start

### Python API

```python
from layout_generator import EcoConfig, LayoutGenConfig, generate_eco_sequence, generate_layout, verify_layout
from data_processor import cluster_bookshelf, extract_layout_metrics

# 1. Generate a legal mixed macro/standard-cell placement and verify zero overlaps
cfg = LayoutGenConfig.preset("mixed_macro_cell")
sample = generate_layout(cfg)
report = verify_layout(sample)
assert report.is_legal

# 2. Generate a 5-step incremental ECO perturbation sequence
events = generate_eco_sequence(sample, EcoConfig(num_events=5, seed=42))

# 3. Extract DEF 5.8 or Bookshelf layout metrics
metrics = extract_layout_metrics("examples/sample_data/example_1.def", grid_size=32)

# 4. Run area-balanced multilevel hypergraph clustering on a Bookshelf netlist
# result = cluster_bookshelf("design.aux", num_clusters=512, ub_factor=10.0, device="auto")
```

### CLI: Data Processing (`cdk-proc`)

```bash
# Convert a gate-level Verilog netlist + Sky130 cell library to a graph with anonymization
cdk-proc netlist2pyg \
  --input examples/sample_data/example.v \
  --cell-lib examples/sample_data/sky130.csv \
  --output outputs/example_graph.npz \
  --anonymize \
  --anonymized-v outputs/example_anon.v

# Extract wirelength, density, 32x32 congestion grid, and legality from DEF or Bookshelf
cdk-proc extract-metrics \
  --input examples/sample_data/example_1.def \
  --format text

# Multilevel hypergraph clustering on Bookshelf netlists (preserves macros and ports)
cdk-proc fast-cluster \
  --input design.aux \
  --num-clusters 512 \
  --max-net-degree 50 \
  --ub-factor 10 \
  --device auto \
  --quality-mode high \
  --output-dir outputs/clustered

# Spatial Morton clustering + topological refinement on a generated NPZ layout
cdk-proc fast-cluster \
  --input outputs/mixed/layout_00000.npz \
  --num-clusters 16 \
  --algorithm spatial_topo \
  --output-dir outputs/spatial

# Streaming 5-D Verilog corpus diversity evaluation
cdk-proc eval-diversity \
  --input-dir examples/sample_data \
  --csv-out outputs/corpus_metrics.csv \
  --json-out outputs/corpus_diversity.json

# Audit static layouts or dynamic ECO sequences for legality and uniqueness
cdk-proc audit-dataset \
  --input-dir outputs/mixed \
  --json-out outputs/dataset_audit.json
```

Notes on `fast-cluster`:
- `--device auto` selects PyTorch CUDA when available and falls back to pure NumPy CPU (`--device cpu` requires no PyTorch).
- `balanced` and `high` use batched multilevel recursive bisection followed by global K-way V-cycle refinement; `fast` uses single-shot K-way partitioning.
- Preserved macros and ports participate as zero-area connectivity hubs during partitioning (`--no-macro-aware` disables this) and are mapped back to indices `K .. K+M-1` without consuming standard-cell cluster area capacity.

### CLI: Layout & ECO Generation (`cdk-gen`)

```bash
# Generate synthetic placements using a built-in preset
cdk-gen generate \
  --preset mixed_macro_cell \
  --num-samples 50 \
  --workers 8 \
  --formats npz,json,bookshelf,def,png \
  --output outputs/mixed

# Generate a 10-step dynamic ECO sequence from an existing legal layout
cdk-gen generate-eco \
  --input outputs/mixed/layout_00000.npz \
  --num-events 10 \
  --png \
  --output outputs/eco

# Verify legality (overlaps, die bounds, pin bounds, isolated cells, HPWL)
cdk-gen verify outputs/mixed/layout_00000.npz
```

## Layout Modes & Visual Examples

Available placement modes (`--placement-mode` or YAML `placement_mode`):

| Mode | Presets | Floorplan Family |
| :--- | :--- | :--- |
| `recursive_2d` | `small_v1`, `medium_v2`, `large_2k`, `chipdiffusion_v1`, `chipdiffusion_v2` | Slicing-tree hierarchical floorplan via area-weighted 2-D guillotine partitioning. |
| `perimeter_macro` | `mixed_macro_cell` | Periphery-macro SoC floorplan with macros along die boundaries and standard cells in the core. |
| `shelf` | — | Row-based horizontal strip/shelf packing. |

### Placement Modes (1,024 nodes, 41 macros, density 0.85, 0 overlaps)

![Placement Modes Comparison](examples/figures/placement_modes_comparison.png)

### Mixed Macro/Cell Layout and Dynamic ECO Diff

| `perimeter_macro` (512 nodes, density 0.82) | Dynamic ECO local diff highlight |
| :---: | :---: |
| ![Mixed Macro Layout](examples/figures/mixed_macro_layout.png) | ![Dynamic ECO Diff](examples/figures/dynamic_eco_diff.png) |

## Repository Layout

```text
ChipDataKit/
├── data_processor/            # Netlist/layout preprocessing, auditing, and clustering
│   ├── cell_lib.py            # Standard-cell library CSV parser
│   ├── netlist2pyg.py         # Gate-level Verilog parser, anonymizer, graph export
│   ├── layout_metrics.py      # DEF 5.8 / Bookshelf wirelength & congestion metrics
│   ├── fast_cluster.py        # Multilevel hypergraph clustering (NumPy CPU)
│   ├── fast_cluster_gpu.py    # Optional PyTorch CUDA/CPU tensor backend
│   ├── corpus_quality.py      # Streaming 5-D Verilog diversity metrics
│   ├── audit.py               # Dataset legality, integrity, and scale auditing
│   └── cli.py                 # `cdk-proc` CLI entry point
├── layout_generator/          # Legal layout, netlist, and dynamic ECO generator
│   ├── config.py              # Dataclass configs, presets, YAML I/O
│   ├── placer.py              # 2-D guillotine, perimeter-macro, and shelf placement
│   ├── netlist.py             # Vectorized Rent-rule hypergraph netlist synthesis
│   ├── verifier.py            # O(N log N) sweep-line overlap and bounds verifier
│   ├── dynamic_eco.py         # Incremental ECO operators and local legalization
│   ├── exporter.py            # NPZ, PyG .pt, Bookshelf, DEF 5.8, JSON export
│   ├── visualizer.py          # Matplotlib layout and ECO diff plotting
│   └── cli.py                 # `cdk-gen` CLI entry point
├── examples/
│   ├── sample_data/           # Verilog samples, DEF 5.8 examples, Sky130 cell CSV
│   └── figures/               # Sample placement and ECO diff visualizations
├── tests/                     # Unit tests
├── .github/workflows/ci.yml   # GitHub Actions CI (Python 3.10-3.12)
├── pyproject.toml
└── LICENSE                    # MIT
```

## Testing

```bash
pip install -e ".[test]"
pytest -q
```

## License

MIT License. Copyright (c) 2026 ChipDataKit Contributors, Shanghai Jiao Tong University. See [LICENSE](LICENSE).
