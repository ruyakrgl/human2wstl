# WSTL-GP: Weighted Signal Temporal Logic with Gurobi Programming

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![Gurobi](https://img.shields.io/badge/solver-Gurobi-red.svg)](https://www.gurobi.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![codecov](https://codecov.io/gh/ruyakrgl/human2wstl/branch/main/graph/badge.svg)](https://codecov.io/gh/ruyakrgl/human2wstl)

A Python framework for learning WSTL formulas from preference or demonstration data using Mixed-Integer Linear Programming (MILP) with Gurobi optimization.

## Installation

### Prerequisites

- Python 3.10
- Gurobi Optimizer (requires license, [free academic licenses available](https://www.gurobi.com/features/academic-named-user-license/))
- Numpy, Matplotlib

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ruyakrgl/human2wstl.git
   cd human2wstl
   ```

2. **Create a virtual environment (optional but highly recommended):**
   ```bash
   python -m venv ws_wstlgp
   source ws_wstlgp/bin/activate  # On Windows use `ws_wstlgp\Scripts\activate`
   ```
3. **Install PyWSTL** (not on PyPI — see `requirements.txt` for details):
   ```bash
   pip install --no-build-isolation "git+https://github.com/ruyakrgl/pywstl.git"
   ```

4. **Install this package:**
   ```bash
   pip install -e .
   ```

5. **Set up [Gurobi license](https://www.gurobi.com/features/academic-named-user-license/):**
   ```bash
   # Follow Gurobi installation guide for your license
   grbgetkey YOUR-LICENSE-KEY
   ```

6. **Verify installation:**
   ```bash
   python -m pytest tests/
   ```

## Quick Start

### Project Structure

```
human2wstl/
├── src/
│   ├── wstlgp/           # Core WSTL
│   │   └── wstlgp.py     # Formula classes and Gurobi integration
│   ├── utils/            # Utilities (evaluation, logging, visualization)
│   └── solver.py         # Main MILP optimization solver
├── tests/                # Test suite
├── experiments/
│   ├── formula1/         # F1 standings prediction experiment
│   └── robotics/         # Robot trajectory synthesis experiment
└── data/                 # Example datasets
```


### Basic Formula Construction

```python
import numpy as np
import wstlgp as wgp

# Create a set of 5 signals of length 15 in [15, 35]
signal_data = 15 + 20 * np.random.rand(5, 15)  # (n_signals, time_length)
signal = wgp.Signal("temperature", signal_data)

# Build WSTL formula: Always[0,10](temperature <= 25.0)
predicate = wgp.LessThan(signal, 25.0)
formula = wgp.Always(predicate, interval=[0, 10])

print(f"Formula: {formula}")

# Compute STL robustness (uniform weights = 1)
formula.set_weights(signal)
stl_robustness = formula.robustness(signal)
print(f"STL Robustness: {stl_robustness}, shape: {stl_robustness.shape}")

# Compute WSTL robustness with random weights
formula.set_weights(signal, random=True, w_range = [0.5,2.0])
wstl_robustness = formula.robustness(signal)
print(f"WSTL Robustness (random): {wstl_robustness}, shape: {wstl_robustness.shape}")
```

### Preference Learning

```python
from solver import Solver

# Initialize solver
solver = Solver(verbose=True)

# Prepare preference dataset
# dataset format: list of (signal1, signal2, preference) tuples
# preference: 0 if signal1 is preferred over signal2, 1 if signal2 is preferred
dataset = [(0, 1, 1), (2, 3, 0)]

# Learn weights
result = solver.solve(formula, signal, dataset, worklimit=300)

print(f"Learned weights: {result.weights}")
print(f"Training accuracy: {result.metrics['accuracy']:.3f}")
```


## Examples

### 1. Robotics Task Execution

```bash
python experiments/robotics/run_robotics_experiment.py
```

### 2. F1 Standings Prediction

```bash
bash experiments/formula1/run_f1_experiment.sh
```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for bug fixes, improvements, or new features.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

You can reach out for questions, suggestions, or collaborations to me, Ruya Karagulle,
via [email](mailto:ruyakrgl@umich.edu).

## Acknowledgments

This project was made possible thanks to the support and contributions from:
[Cristian Ioan Vasile](https://cristianvasile.com), and [Gustavo A. Cardona](https://sites.google.com/view/gustavoacardona/home).


## 📖 Citation

If you use this software in your research, please cite:

```bibtex
@misc{karagulle2026sopl,
      title={Safe and Optimal Learning from Preferences via Weighted Temporal Logic with Applications in Robotics and Formula 1},
      author={Ruya Karagulle and Cristian-Ioan Vasile and Necmiye Ozay},
      year={2026},
      eprint={2511.08502},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2511.08502},
}
```
