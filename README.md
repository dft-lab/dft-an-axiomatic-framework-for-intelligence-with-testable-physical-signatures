# Data Field Theory (DFT)

A Python implementation of Data Field Theory: An Axiomatic Framework for Intelligence with Testable Physical Signatures.

## Overview

Data Field Theory (DFT) is a field-theoretic framework where intelligence emerges from the self-organization of a data field on a geometric manifold. This repository contains the complete implementation for the paper:

**"Data Field Theory: An Axiomatic Framework for Intelligence with Testable Physical Signatures"**

## Quick Start

### Installation

```bash
git clone https://github.com/dft-lab/dft-an-axiomatic-framework-for-intelligence-with-testable-physical-signatures.git
cd dft-an-axiomatic-framework-for-intelligence-with-testable-physical-signatures
pip install -r requirements.txt
```

### Basic Usage

```python
from dft import SphericalManifold, DFT_Simulator

# Create a spherical manifold
sphere = SphericalManifold(n_nodes=1024)

# Initialize DFT simulator
simulator = DFT_Simulator(
    manifold=sphere,
    alpha=0.1,
    beta=1.0,
    gamma=1.0
)

# Run simulation
field = simulator.evolve(steps=1000)

# Analyze physical observables
observables = simulator.compute_observables()
```

### Generate Paper Figures

```bash
python generate_figures.py --all
python generate_figures.py --figure 8 11
```

## Project Structure

```
dft/
  __init__.py          # Package exports
  core.py              # DFT_Simulator with Ginzburg-Landau dynamics
  manifolds.py         # Manifold classes (Spherical, Toroidal, Graph)
  visualization.py     # Publication-quality plotting tools
basic_simulation.py    # Example simulation script
generate_figures.py    # Reproduce all paper figures
BASICUSAGE.py          # Minimal usage example
requirements.txt       # Python dependencies
README.md              # This file
.gitignore             # Git ignore rules
```

## Dependencies

- numpy >= 1.21.0
- scipy >= 1.7.0
- matplotlib >= 3.5.0
- scikit-learn >= 1.0.0
- networkx >= 2.6.0
- tqdm >= 4.62.0

## Citation

```bibtex
@article{nehzati2026data,
  title={Data Field Theory: An Axiomatic Framework for Intelligence with Testable Physical Signatures},
  author={Nehzati, Mohammadreza},
  year={2026}
}
```
