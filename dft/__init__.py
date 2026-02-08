"""
Data Field Theory (DFT) - A field-theoretic framework for intelligence.
"""

from .core import DFT_Simulator
from .manifolds import Manifold, SphericalManifold, GraphManifold, ToroidalManifold
from .visualization import DFT_Visualizer, set_publication_style

__all__ = [
    'DFT_Simulator',
    'Manifold',
    'SphericalManifold',
    'GraphManifold',
    'ToroidalManifold',
    'DFT_Visualizer',
    'set_publication_style',
]
