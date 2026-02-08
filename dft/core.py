"""
Core Data Field Theory Implementation
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs
from scipy.optimize import curve_fit
from typing import Dict, Optional, Callable
import warnings


class DFT_Simulator:
    """
    Main DFT simulator implementing Ginzburg-Landau dynamics on manifolds.
    """

    def __init__(self,
                 manifold: 'Manifold',
                 alpha: float = 0.1,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 dt: float = 0.01,
                 noise_std: float = 0.01,
                 n_channels: int = 1):
        """
        Initialize DFT simulator.

        Parameters
        ----------
        manifold : Manifold
            Geometric manifold substrate
        alpha : float
            Symmetry breaking parameter
        beta : float
            Nonlinear saturation parameter
        gamma : float
            Kinetic coefficient
        dt : float
            Time step size
        noise_std : float
            Standard deviation of additive noise
        n_channels : int
            Number of field channels
        """
        self.manifold = manifold
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.dt = dt
        self.noise_std = noise_std
        self.n_channels = n_channels

        # Initialize field
        self.field = self.initialize_field()

        # Store history for analysis
        self.history = {
            'field': [],
            'energy': [],
            'time': []
        }

    def initialize_field(self, mode: str = 'random') -> np.ndarray:
        """
        Initialize the data field.

        Parameters
        ----------
        mode : str
            Initialization mode ('random', 'uniform', 'gaussian')

        Returns
        -------
        np.ndarray
            Initial field configuration
        """
        n_nodes = self.manifold.n_nodes

        if mode == 'random':
            return np.random.randn(n_nodes, self.n_channels) * 0.1
        elif mode == 'uniform':
            return np.ones((n_nodes, self.n_channels)) * 0.01
        elif mode == 'gaussian':
            # Gaussian blob initialization
            field = np.zeros((n_nodes, self.n_channels))
            center = np.random.randint(0, n_nodes)
            distances = self.manifold.get_geodesic_distances(center)
            field[:, 0] = np.exp(-distances**2 / 0.1)
            return field
        else:
            raise ValueError(f"Unknown initialization mode: {mode}")

    def free_energy(self, field: np.ndarray = None) -> float:
        """
        Compute Ginzburg-Landau free energy.

        Parameters
        ----------
        field : np.ndarray, optional
            Field configuration (uses current field if None)

        Returns
        -------
        float
            Total free energy
        """
        if field is None:
            field = self.field

        # Gradient term (Laplacian regularization)
        grad_term = 0.5 * np.sum(field * (self.manifold.laplacian @ field))

        # Potential term
        field_norm_sq = np.sum(field**2, axis=1, keepdims=True)
        potential_term = np.sum(-self.alpha/2 * field_norm_sq +
                                self.beta/4 * field_norm_sq**2)

        return grad_term + potential_term

    def compute_force(self, field: np.ndarray) -> np.ndarray:
        """
        Compute deterministic force: -dF/dphi.

        Parameters
        ----------
        field : np.ndarray
            Current field configuration

        Returns
        -------
        np.ndarray
            Force vector
        """
        # Linear operator term
        linear_term = -self.manifold.laplacian @ field

        # Nonlinear term from potential
        field_norm_sq = np.sum(field**2, axis=1, keepdims=True)
        nonlinear_term = self.alpha * field - self.beta * field_norm_sq * field

        return self.gamma * (linear_term + nonlinear_term)

    def step(self,
             external_source: np.ndarray = None,
             add_noise: bool = True) -> np.ndarray:
        """
        Perform one time step of field evolution.

        Parameters
        ----------
        external_source : np.ndarray, optional
            External source term J(x,t)
        add_noise : bool
            Whether to add stochastic noise

        Returns
        -------
        np.ndarray
            Updated field
        """
        # Compute deterministic force
        force = self.compute_force(self.field)

        # Add external source if provided
        if external_source is not None:
            force += external_source

        # Euler-Maruyama update
        self.field += self.dt * force

        # Add noise
        if add_noise:
            noise = np.random.randn(*self.field.shape) * self.noise_std * np.sqrt(self.dt)
            self.field += noise

        # Store history
        self.history['field'].append(self.field.copy())
        self.history['energy'].append(self.free_energy())

        return self.field

    def evolve(self,
               steps: int = 1000,
               source_func: Optional[Callable] = None,
               add_noise: bool = True,
               progress: bool = True) -> np.ndarray:
        """
        Evolve field for multiple time steps.

        Parameters
        ----------
        steps : int
            Number of time steps
        source_func : callable, optional
            Function f(t) returning external source at time t
        add_noise : bool
            Whether to add stochastic noise at each step
        progress : bool
            Whether to show progress bar

        Returns
        -------
        np.ndarray
            Final field configuration
        """
        from tqdm import tqdm

        iterator = range(steps)
        if progress:
            iterator = tqdm(iterator, desc="DFT Evolution")

        for t in iterator:
            # Compute external source if provided
            source = None
            if source_func is not None:
                source = source_func(t)

            self.step(external_source=source, add_noise=add_noise)

        # Rebuild time axis to cover entire history (stays in sync across multiple evolve calls)
        self.history['time'] = np.arange(len(self.history['energy'])) * self.dt
        return self.field

    def compute_mass_gap(self, field: np.ndarray = None) -> float:
        """
        Compute mass gap (smallest eigenvalue of fluctuation operator).

        Parameters
        ----------
        field : np.ndarray, optional
            Field configuration to linearize around

        Returns
        -------
        float
            Mass gap m
        """
        if field is None:
            field = self.field

        # Hessian of free energy: H = L + V''(phi), where V''(phi) = -alpha + 3*beta*|phi|^2
        field_norm_sq = np.sum(field**2, axis=1)
        diag_terms = -self.alpha + 3 * self.beta * field_norm_sq

        hessian = self.manifold.laplacian.copy().astype(float)
        hessian += sparse.diags(diag_terms)

        # Compute smallest eigenvalue
        try:
            eigenvalues, _ = eigs(hessian, k=1, which='SM')
            mass_gap = np.real(eigenvalues[0])
            return max(mass_gap, 0)
        except Exception as e:
            warnings.warn(f"Sparse eigenvalue computation failed: {e}. Using dense fallback.")
            try:
                dense_hessian = hessian.toarray()
                eigenvalues = np.linalg.eigvalsh(dense_hessian)
                return max(eigenvalues[0], 0)
            except np.linalg.LinAlgError as e2:
                warnings.warn(f"Dense fallback also failed: {e2}")
                return np.abs(self.alpha)

    def compute_correlation_length(self,
                                   field: np.ndarray = None,
                                   max_bins: int = 20) -> Dict:
        """
        Compute correlation length from field correlation function.

        Parameters
        ----------
        field : np.ndarray, optional
            Field configuration
        max_bins : int
            Number of distance bins

        Returns
        -------
        dict
            Dictionary with correlation length and fit statistics
        """
        if field is None:
            field = self.field

        # Use first channel if multiple channels
        if field.ndim > 1:
            phi = field[:, 0]
        else:
            phi = field

        # Center the field
        phi_centered = phi - np.mean(phi)
        variance = np.var(phi)

        if variance < 1e-10:
            return {
                'correlation_length': 0.0,
                'fit_r2': 0.0,
                'fit_model': 'exponential'
            }

        # Get pairwise geodesic distances
        distances = self.manifold.get_all_geodesic_distances()

        # Use upper triangle to avoid double-counting and self-pairs
        upper_tri = np.triu_indices_from(distances, k=1)
        flat_distances = distances[upper_tri]
        flat_correlations = (phi_centered[upper_tri[0]] * phi_centered[upper_tri[1]]) / variance

        # Bin distances and compute mean correlations
        finite_mask = np.isfinite(flat_distances)
        flat_distances = flat_distances[finite_mask]
        flat_correlations = flat_correlations[finite_mask]

        max_dist = np.max(flat_distances)
        bins = np.linspace(0, max_dist, max_bins + 1)

        bin_centers = []
        correlations = []

        for i in range(max_bins):
            mask = (flat_distances >= bins[i]) & (flat_distances < bins[i+1])
            if np.sum(mask) > 10:
                avg_corr = np.mean(flat_correlations[mask])
                bin_centers.append((bins[i] + bins[i+1]) / 2)
                correlations.append(avg_corr)

        bin_centers = np.array(bin_centers)
        correlations = np.array(correlations)

        if len(bin_centers) < 3:
            return {
                'correlation_length': 0.0,
                'fit_r2': 0.0,
                'fit_model': 'exponential'
            }

        # Fit exponential decay: C(r) = A * exp(-r / xi)
        try:
            def exp_decay(r, A, xi):
                return A * np.exp(-r / xi)

            # Only fit where correlation is positive
            pos_mask = correlations > 0
            if np.sum(pos_mask) < 3:
                return {
                    'correlation_length': 0.0,
                    'fit_r2': 0.0,
                    'fit_model': 'exponential'
                }

            popt, pcov = curve_fit(
                exp_decay,
                bin_centers[pos_mask],
                correlations[pos_mask],
                p0=[correlations[pos_mask][0], max_dist / 4],
                bounds=([0, 1e-10], [np.inf, np.inf]),
                maxfev=5000
            )

            xi = popt[1]

            # Compute R^2
            residuals = correlations[pos_mask] - exp_decay(bin_centers[pos_mask], *popt)
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((correlations[pos_mask] - np.mean(correlations[pos_mask]))**2)
            r2 = 1 - ss_res / (ss_tot + 1e-10)

            return {
                'correlation_length': xi,
                'fit_r2': r2,
                'fit_model': 'exponential'
            }
        except (RuntimeError, ValueError, TypeError) as e:
            warnings.warn(f"Correlation length fit failed: {e}")
            return {
                'correlation_length': 0.0,
                'fit_r2': 0.0,
                'fit_model': 'exponential'
            }

    def compute_causal_speed(self,
                            impulse_node: int = 0,
                            response_threshold: float = 0.1) -> float:
        """
        Compute causal propagation speed from impulse response.

        Parameters
        ----------
        impulse_node : int
            Node to apply impulse
        response_threshold : float
            Threshold for significant response

        Returns
        -------
        float
            Estimated causal speed
        """
        # Save full state to restore later
        original_field = self.field.copy()
        original_history = {
            'field': list(self.history['field']),
            'energy': list(self.history['energy']),
            'time': self.history['time'].copy() if isinstance(self.history['time'], np.ndarray) else list(self.history['time'])
        }

        try:
            # Apply impulse
            impulse = np.zeros_like(self.field)
            impulse[impulse_node] = 1.0

            # Track response propagation
            response_distances = []
            response_times = []

            self.field = original_field.copy() + impulse

            for t in range(100):
                self.step(add_noise=False)

                # Find nodes with significant response
                response = np.abs(self.field - original_field)
                significant_nodes = np.where(response[:, 0] > response_threshold)[0]

                if len(significant_nodes) > 0:
                    # Compute maximum distance from impulse
                    distances = self.manifold.get_geodesic_distances(impulse_node)
                    max_distance = np.max(distances[significant_nodes])

                    response_distances.append(max_distance)
                    response_times.append(t * self.dt)

            # Fit linear relationship: distance = c * time
            if len(response_times) > 2:
                slope, _ = np.polyfit(response_times, response_distances, 1)
                return slope
            else:
                return 0.0
        finally:
            # Always restore state
            self.field = original_field
            self.history = original_history

    def compute_observables(self) -> Dict:
        """
        Compute all physical observables.

        Returns
        -------
        dict
            Dictionary of all observables
        """
        return {
            'mass_gap': self.compute_mass_gap(),
            'correlation_length': self.compute_correlation_length(),
            'causal_speed': self.compute_causal_speed(),
            'free_energy': self.free_energy(),
            'order_parameter': np.mean(np.abs(self.field))
        }

    def robustness_analysis(self,
                           n_perturbations: int = 100,
                           perturbation_std: float = 0.1) -> Dict:
        """
        Analyze robustness to perturbations.

        Parameters
        ----------
        n_perturbations : int
            Number of random perturbations
        perturbation_std : float
            Standard deviation of perturbations

        Returns
        -------
        dict
            Robustness statistics
        """
        original_field = self.field.copy()
        original_energy = self.free_energy()

        energy_changes = []
        field_changes = []

        for _ in range(n_perturbations):
            # Apply random perturbation
            perturbation = np.random.randn(*self.field.shape) * perturbation_std
            perturbed_field = self.field + perturbation

            # Compute energy change (guard against zero energy)
            perturbed_energy = self.free_energy(perturbed_field)
            energy_change = np.abs(perturbed_energy - original_energy) / (np.abs(original_energy) + 1e-10)

            # Compute field change
            field_change = np.linalg.norm(perturbed_field - original_field)

            energy_changes.append(energy_change)
            field_changes.append(field_change)

        return {
            'mean_energy_change': np.mean(energy_changes),
            'std_energy_change': np.std(energy_changes),
            'mean_field_change': np.mean(field_changes),
            'std_field_change': np.std(field_changes),
            'robustness_index': 1.0 / (np.mean(energy_changes) + 1e-10)
        }
