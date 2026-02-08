"""
Manifold constructions for DFT.
"""

import numpy as np
from scipy import sparse
import networkx as nx
from sklearn.neighbors import kneighbors_graph
from typing import Tuple


class Manifold:
    """Base class for manifolds."""

    def __init__(self, n_nodes: int):
        self.n_nodes = n_nodes
        self.positions = None
        self.laplacian = None
        self.adjacency = None

    def get_geodesic_distances(self, source_node: int) -> np.ndarray:
        """Get geodesic distances from source node."""
        raise NotImplementedError

    def get_all_geodesic_distances(self) -> np.ndarray:
        """Get all pairwise geodesic distances."""
        raise NotImplementedError


class SphericalManifold(Manifold):
    """Spherical manifold S^2 with uniform sampling."""

    def __init__(self, n_nodes: int = 1024):
        super().__init__(n_nodes)
        self._generate_positions()
        self._build_graph()

    def _generate_positions(self):
        """Generate uniformly distributed points on sphere (Fibonacci spiral)."""
        indices = np.arange(0, self.n_nodes, dtype=float)
        phi = np.arccos(1 - 2 * indices / self.n_nodes)
        theta = np.pi * (1 + 5**0.5) * indices

        self.positions = np.zeros((self.n_nodes, 3))
        self.positions[:, 0] = np.sin(phi) * np.cos(theta)
        self.positions[:, 1] = np.sin(phi) * np.sin(theta)
        self.positions[:, 2] = np.cos(phi)

    def _build_graph(self, k: int = 6):
        """Build k-nearest neighbor graph."""
        # Build adjacency matrix using kNN
        self.adjacency = kneighbors_graph(
            self.positions,
            n_neighbors=k,
            mode='connectivity',
            include_self=False
        )

        # Convert to symmetric adjacency
        self.adjacency = (self.adjacency + self.adjacency.T) / 2
        self.adjacency.data = np.ones_like(self.adjacency.data)

        # Compute Laplacian: L = D - A
        degree = np.array(self.adjacency.sum(axis=1)).flatten()
        D = sparse.diags(degree)
        self.laplacian = D - self.adjacency

    def get_geodesic_distances(self, source_node: int) -> np.ndarray:
        """Geodesic distances on sphere (great-circle distances)."""
        source_pos = self.positions[source_node]
        # Cosine of angles between points
        cos_angles = np.dot(self.positions, source_pos)
        cos_angles = np.clip(cos_angles, -1, 1)
        angles = np.arccos(cos_angles)
        return angles  # In radians (radius = 1)

    def get_all_geodesic_distances(self) -> np.ndarray:
        """All pairwise great-circle distances."""
        # Compute cosine similarity matrix
        cos_sim = np.dot(self.positions, self.positions.T)
        cos_sim = np.clip(cos_sim, -1, 1)
        distances = np.arccos(cos_sim)
        # Ensure exact zero on diagonal (arccos precision fix)
        np.fill_diagonal(distances, 0.0)
        return distances


class GraphManifold(Manifold):
    """Manifold from arbitrary graph."""

    def __init__(self, adjacency: sparse.csr_matrix):
        super().__init__(adjacency.shape[0])
        self.adjacency = adjacency
        self._compute_laplacian()

    def _compute_laplacian(self):
        """Compute graph Laplacian."""
        degree = np.array(self.adjacency.sum(axis=1)).flatten()
        D = sparse.diags(degree)
        self.laplacian = D - self.adjacency

    def get_geodesic_distances(self, source_node: int) -> np.ndarray:
        """Geodesic distances using graph shortest paths."""
        G = nx.from_scipy_sparse_array(self.adjacency)
        lengths = nx.single_source_shortest_path_length(G, source_node)
        distances = np.full(self.n_nodes, np.inf)
        for node, dist in lengths.items():
            distances[node] = dist
        return distances

    def get_all_geodesic_distances(self) -> np.ndarray:
        """All pairwise geodesic distances using graph shortest paths."""
        G = nx.from_scipy_sparse_array(self.adjacency)
        path_lengths = dict(nx.all_pairs_shortest_path_length(G))
        distances = np.full((self.n_nodes, self.n_nodes), np.inf)
        for i, lengths in path_lengths.items():
            for j, d in lengths.items():
                distances[i][j] = d
        return distances


class ToroidalManifold(Manifold):
    """Torus manifold T^2."""

    def __init__(self, grid_size: Tuple[int, int] = (32, 32)):
        n_nodes = grid_size[0] * grid_size[1]
        super().__init__(n_nodes)
        self.grid_size = grid_size
        self._generate_positions()
        self._build_graph()

    def _generate_positions(self):
        """Generate positions on torus parameterized by angles."""
        u = np.linspace(0, 2*np.pi, self.grid_size[0])
        v = np.linspace(0, 2*np.pi, self.grid_size[1])
        U, V = np.meshgrid(u, v)

        R = 1.0  # Major radius
        r = 0.3  # Minor radius

        self.positions = np.zeros((self.n_nodes, 3))
        self.positions[:, 0] = (R + r * np.cos(V.flat)) * np.cos(U.flat)
        self.positions[:, 1] = (R + r * np.cos(V.flat)) * np.sin(U.flat)
        self.positions[:, 2] = r * np.sin(V.flat)

    def _build_graph(self):
        """Build 4-connected grid with periodic boundary."""
        # Create grid graph with periodic boundaries
        rows, cols = self.grid_size
        adjacency = sparse.lil_matrix((self.n_nodes, self.n_nodes))

        for i in range(rows):
            for j in range(cols):
                node = i * cols + j

                # Right neighbor
                right = i * cols + ((j + 1) % cols)
                adjacency[node, right] = 1

                # Left neighbor
                left = i * cols + ((j - 1) % cols)
                adjacency[node, left] = 1

                # Down neighbor
                down = ((i + 1) % rows) * cols + j
                adjacency[node, down] = 1

                # Up neighbor
                up = ((i - 1) % rows) * cols + j
                adjacency[node, up] = 1

        self.adjacency = adjacency.tocsr()

        # Compute Laplacian
        degree = np.array(self.adjacency.sum(axis=1)).flatten()
        D = sparse.diags(degree)
        self.laplacian = D - self.adjacency

    def get_geodesic_distances(self, source_node: int) -> np.ndarray:
        """Geodesic distances on torus using graph shortest paths."""
        G = nx.from_scipy_sparse_array(self.adjacency)
        lengths = nx.single_source_shortest_path_length(G, source_node)
        distances = np.full(self.n_nodes, np.inf)
        for node, dist in lengths.items():
            distances[node] = dist
        return distances

    def get_all_geodesic_distances(self) -> np.ndarray:
        """All pairwise geodesic distances on torus."""
        G = nx.from_scipy_sparse_array(self.adjacency)
        path_lengths = dict(nx.all_pairs_shortest_path_length(G))
        distances = np.full((self.n_nodes, self.n_nodes), np.inf)
        for i, lengths in path_lengths.items():
            for j, d in lengths.items():
                distances[i][j] = d
        return distances
