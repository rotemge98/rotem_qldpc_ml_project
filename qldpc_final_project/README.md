# QLDPC Screening: A Simulation-Free ML Framework

**Accelerating the discovery of high-performance Quantum Error Correction codes using classical topological features.**

---

## 🚀 Project Overview

The realization of fault-tolerant quantum computing relies on **Quantum Low-Density Parity-Check (QLDPC) codes**. However, identifying high-performance codes within the vast parameter space is computationally expensive. Evaluating a single code candidate typically requires Monte Carlo simulations (BP-OSD decoding) that can take minutes to hours.

This project introduces a **Machine Learning framework** to solve this *Search Problem*: by analyzing the classical seed graphs used to construct quantum codes, we extract cheap topological features (such as **Spectral Gap** and **Cycle Counts**), then train an XGBoost classifier to predict whether a code will be **"Elite"** (high threshold) or **"Standard"**—without running a full simulation.

### Key Capabilities

| Area | Description |
|------|-------------|
| **Code Generation** | Automated construction of Hypergraph Product (HGP) and Bivariate Bicycle (BB) codes. |
| **Physics Simulation** | Integrated BP-OSD decoder to calculate ground-truth Logical Error Rates (LER). |
| **Feature Extraction** | Algorithms to compute spectral radius, spectral gap, and short cycles from classical seed graphs. |
| **ML Prediction** | A trained classifier that filters poor code candidates with ~80% accuracy, accelerating discovery by orders of magnitude. |

---

## 🔬 Scientific Background

### The "Spectral Gap" Hypothesis

Our research verifies that the *quantum destiny* of a code is largely determined by the **expansion properties** of its classical seed.

- **Theory:** According to Cheeger's Inequality, a small spectral gap (λ₁ − λ₂) implies the existence of "bottlenecks" (small cuts) in the graph.
- **Impact:** These bottlenecks trap error chains, causing the Belief Propagation decoder to fail.
- **Solution:** By screening for seeds with **high spectral gaps**, we mathematically maximize connectivity and error suppression.

### Supported Code Families

| Family | Description | Regime |
|--------|-------------|--------|
| **Hypergraph Product (HGP)** | Constructed from random regular bipartite graphs. | Asymptotic (*n* ≈ 2,000–10,000+ physical qubits) |
| **Bivariate Bicycle (BB)** | Constructed from commuting polynomials over a torus lattice. | Near-term (*n* ≈ 72–400 physical qubits) |

---

## 📂 Repository Structure

```
qldpc_final_project/
├── src/
│   ├── HGP_generator.py    # HGP code construction & bipartite spectral features
│   ├── HGP_main.py         # HGP data collection pipeline
│   ├── BB_generator.py     # BB codes from polynomial cyclic shifts A(x,y), B(x,y)
│   ├── BB_main.py          # BB data collection pipeline
│   ├── BB_unified.py       # Unified BB utilities
│   ├── simulator.py        # BP-OSD Monte Carlo engine
│   ├── LER_finder.py       # Batch LER stats over datasets in data/
│   └── binaric_ml_model.py # XGBoost classifier & feature importance
├── data/                   # Generated CSV datasets (qldpc_dataset_*.csv)
└── README.md
```

### 1. Code Generators (`*_generator.py`)

- **`HGP_generator.py`** — Wraps `bposd.hgp`. Generates codes from sparse random matrices; extracts bipartite spectral features.
- **`BB_generator.py`** — Wraps `bposd.css`. Generates codes from polynomial cyclic shifts *A(x,y)* and *B(x,y)*.

### 2. Experiment Scripts (`*_main.py`)

- **`HGP_main.py`** — Runs the loop for HGP codes (configurable block sizes).
- **`BB_main.py`** — Runs the loop for BB codes (lattice sizes *L* = 6, 7, … 13).

### 3. Simulation & Analysis

- **`simulator.py`** — Core physics engine: Monte Carlo (BP+OSD0) under depolarizing noise.
- **`LER_finder.py`** — Scans all `data/qldpc_dataset_*.csv` and reports code count, average 4-cycles, and average LER per dataset.

### 4. Machine Learning

- **`binaric_ml_model.py`** — Loads CSVs, labels "Elite" (e.g. top 20%), trains XGBoost, outputs feature importance (validating the Spectral Gap hypothesis).

---

## 🛠️ Installation

### Prerequisites

- **Python 3.8+**
- Core scientific stack:

```bash
pip install numpy scipy pandas networkx tqdm xgboost scikit-learn
```

- **Quantum simulation (Munich Quantum Toolkit):**

```bash
pip install bposd ldpc
```

---

## 💻 Usage

### Step 1: Generate Data

From the project root (or with `src` on `PYTHONPATH`):

```bash
python src/BB_unified.py
```

- Configure lattice sizes (*L*) and weights (*w*) in the `CONFIG` list inside `BB_main.py`.
- Output: CSVs under `data/` (e.g. `qldpc_dataset_bb02.csv`).

For HGP:

```bash
python src/HGP_main.py
```

### Step 2: Train the ML Model

After collecting data (or using existing datasets in `data/`):

```bash
python src/binaric_ml_model.py
```

Output: Accuracy, F1, ROC-AUC, and a bar chart of feature importance (e.g. `seed_spectral_gap`).

### Step 3: Dataset LER Summary

To see aggregate stats (code count, avg 4-cycles, avg LER) for every dataset in `data/`:

```bash
python src/LER_finder.py
```

### Step 4: Single-Code Analysis

Example: build one BB code, get features, and run a quick simulation:

```python
from src.BB_generator import BBCodeWrapper  # or adjust import path
from src.simulator import QLDPCSimulator

# 1. Create a specific code (e.g. L=12, weight 3)
code = BBCodeWrapper(L=12, weight_a=3, weight_b=3)

# 2. Extract features
print("Features:", code.extract_features())

# 3. Run a quick simulation
sim = QLDPCSimulator(physical_error_rate=0.02)
result = sim.run(code)
print("Simulation Result:", result)
```

---

## 📊 Sample Results (HGP, PER = 0.03)

The XGBoost model shows that classical topological features are highly predictive of quantum performance:

| Metric | Score |
|--------|--------|
| **Accuracy** | 79.95% |
| **Recall*     |  80%  |
| **Precision** |  90%  |

**Dominant feature:** `seed_spectral_gap` (normalized importance > 40%).

Codes with higher spectral expansion in their seed graphs consistently outperform those with poor expansion, validating the project hypothesis.

---

## ✍️ Author

**Rotem Gefen**  
Final Project in Quantum Computing  
Department of Physics / Computer Science
