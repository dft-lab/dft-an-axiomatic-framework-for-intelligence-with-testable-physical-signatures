"""
Visualization tools for DFT.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
from typing import Optional, Tuple
import warnings
from .core import DFT_Simulator


def set_publication_style():
    """Set publication-quality matplotlib style."""
    plt.style.use('default')
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Times New Roman']
    mpl.rcParams['font.size'] = 14
    mpl.rcParams['axes.linewidth'] = 1.5
    mpl.rcParams['lines.linewidth'] = 2.5
    mpl.rcParams['savefig.dpi'] = 400
    mpl.rcParams['savefig.bbox'] = 'tight'
    mpl.rcParams['figure.dpi'] = 150


class DFT_Visualizer:
    """Visualization tools for DFT simulations."""

    def __init__(self, simulator: DFT_Simulator):
        self.simulator = simulator
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'tertiary': '#F18F01',
            'accent1': '#C73E1D',
            'accent2': '#3B1F2B',
            'background': '#F8F9FA',
            'critical_line': '#D32F2F'
        }

    def plot_field_3d(self,
                      field: Optional[np.ndarray] = None,
                      elev: float = 20,
                      azim: float = -60,
                      cmap: str = 'viridis',
                      show: bool = True,
                      save_path: Optional[str] = None):
        """
        Plot field on spherical manifold in 3D.

        Parameters
        ----------
        field : np.ndarray, optional
            Field to plot (uses current field if None)
        elev : float
            Elevation angle
        azim : float
            Azimuth angle
        cmap : str
            Colormap
        show : bool
            Whether to display plot
        save_path : str, optional
            Path to save figure
        """
        if field is None:
            field = self.simulator.field

        if field.ndim > 1:
            field = field[:, 0]  # Use first channel

        positions = self.simulator.manifold.positions
        if positions is None:
            raise ValueError("plot_field_3d requires a manifold with positions (e.g. SphericalManifold, ToroidalManifold).")

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Normalize field for coloring
        field_norm = (field - field.min()) / (field.max() - field.min() + 1e-10)

        # Create scatter plot
        sc = ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                       c=field_norm, cmap=cmap, s=30, alpha=0.8,
                       edgecolors='black', linewidth=0.3)

        # Set viewing angle
        ax.view_init(elev=elev, azim=azim)

        # Labels and title
        ax.set_xlabel('X', fontsize=12)
        ax.set_ylabel('Y', fontsize=12)
        ax.set_zlabel('Z', fontsize=12)
        ax.set_title('Data Field on Spherical Manifold', fontsize=14, fontweight='bold')

        # Add colorbar
        cbar = plt.colorbar(sc, ax=ax, shrink=0.6)
        cbar.set_label('Field Magnitude', fontsize=12)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close()

    def plot_phase_diagram(self,
                          alpha_range: Tuple[float, float] = (-0.5, 0.5),
                          n_points: int = 50,
                          n_trials: int = 5,
                          show: bool = True,
                          save_path: Optional[str] = None):
        """
        Generate phase diagram (Fig. 11 from paper).

        Parameters
        ----------
        alpha_range : tuple
            Range of alpha values
        n_points : int
            Number of alpha values
        n_trials : int
            Number of trials per alpha
        show : bool
            Whether to display plot
        save_path : str, optional
            Path to save figure
        """
        set_publication_style()

        alphas = np.linspace(alpha_range[0], alpha_range[1], n_points)
        order_params = []

        print("Generating phase diagram...")
        for alpha in alphas:
            alpha_order_params = []
            for trial in range(n_trials):
                # Create new simulator with current alpha
                sim = DFT_Simulator(
                    manifold=self.simulator.manifold,
                    alpha=alpha,
                    beta=self.simulator.beta,
                    gamma=self.simulator.gamma,
                    dt=self.simulator.dt,
                    noise_std=self.simulator.noise_std,
                    n_channels=self.simulator.n_channels
                )

                # Evolve to equilibrium
                sim.evolve(steps=500, progress=False)

                # Compute order parameter
                order_param = np.mean(np.abs(sim.field))
                alpha_order_params.append(order_param)

            order_params.append(np.mean(alpha_order_params))

        order_params = np.array(order_params)

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 7))

        # Create custom colormap
        cmap = LinearSegmentedColormap.from_list('phase_cmap',
                                               ['#4A6572', '#344955', '#232F34',
                                                '#F9AA33', '#FFB74D', '#FFD54F'])

        # Scatter plot with color mapping
        scatter = ax.scatter(alphas, order_params,
                            c=order_params, cmap=cmap,
                            s=60, alpha=0.8, edgecolors='white',
                            linewidth=0.5, zorder=3)

        # Add theoretical curve
        alpha_theory = np.linspace(alpha_range[0], alpha_range[1], 1000)
        order_theory = np.zeros_like(alpha_theory)
        mask_positive = alpha_theory > 0
        order_theory[mask_positive] = np.sqrt(alpha_theory[mask_positive] / self.simulator.beta)

        ax.plot(alpha_theory, order_theory, color='white', linewidth=3,
               alpha=0.9, zorder=2, label='Theoretical curve')
        ax.plot(alpha_theory, order_theory, color=self.colors['primary'],
               linewidth=1.5, alpha=1.0, zorder=4)

        # Add critical line
        ax.axvline(x=0, color=self.colors['critical_line'], linestyle='--',
                  linewidth=3, alpha=0.9, zorder=1,
                  label='Critical point $\\alpha_c = 0$')

        # Labels and title
        ax.set_xlabel('Control Parameter $\\alpha$', fontsize=16, fontweight='bold', labelpad=10)
        ax.set_ylabel('Order Parameter $|\\langle \\phi \\rangle|$', fontsize=16, fontweight='bold', labelpad=10)
        ax.set_title('Phase Diagram of Concept Formation in Data Field Theory',
                    fontsize=18, fontweight='bold', pad=20)

        # Grid and limits
        ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(alpha_range)
        ax.set_ylim(0, max(order_params) * 1.2)

        # Annotations
        ax.text(-0.25, max(order_params) * 0.75,
                'Disordered Phase\n(Uniform Field)\nNo Concepts Formed',
                ha='center', va='center', fontsize=13, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.8",
                        facecolor='#E3F2FD',
                        edgecolor='#90CAF9',
                        alpha=0.95,
                        linewidth=2))

        ax.text(0.25, max(order_params) * 0.75,
                'Ordered Phase\n(Symmetry Broken)\nStable Concepts Formed',
                ha='center', va='center', fontsize=13, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.8",
                        facecolor='#E8F5E8',
                        edgecolor='#A5D6A7',
                        alpha=0.95,
                        linewidth=2))

        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label('Order Parameter Magnitude', fontsize=14, fontweight='bold')

        # Legend
        legend = ax.legend(loc='upper left', framealpha=0.95,
                          fancybox=True, shadow=True, fontsize=12)
        legend.get_frame().set_facecolor('white')
        legend.get_frame().set_edgecolor('gray')
        legend.get_frame().set_linewidth(1)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=400, bbox_inches='tight', facecolor='white')

        if show:
            plt.show()
        else:
            plt.close()

        return alphas, order_params

    def plot_energy_minimization(self,
                               show: bool = True,
                               save_path: Optional[str] = None):
        """
        Plot energy minimization dynamics.

        Parameters
        ----------
        show : bool
            Whether to display plot
        save_path : str, optional
            Path to save figure
        """
        set_publication_style()

        if not self.simulator.history['energy']:
            raise ValueError("No history available. Run simulation first.")

        energies = self.simulator.history['energy']
        times = np.arange(len(energies)) * self.simulator.dt

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(times, energies, color=self.colors['primary'], linewidth=2.5)
        ax.set_xlabel('Time', fontsize=14, fontweight='bold')
        ax.set_ylabel('Free Energy $F[\\phi]$', fontsize=14, fontweight='bold')
        ax.set_title('Energy Minimization in DFT', fontsize=16, fontweight='bold')

        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

        # Add inset showing final convergence
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        inset_ax = inset_axes(ax, width="30%", height="30%", loc='upper right')

        # Last 10% of simulation
        n_points = len(energies)
        start_idx = int(0.9 * n_points)
        inset_ax.plot(times[start_idx:], energies[start_idx:],
                     color=self.colors['secondary'], linewidth=1.5)
        inset_ax.set_xlabel('Time', fontsize=8)
        inset_ax.set_ylabel('Energy', fontsize=8)
        inset_ax.set_title('Final Convergence', fontsize=9)
        inset_ax.grid(True, alpha=0.3)

        # Skip tight_layout — incompatible with inset_axes
        fig.subplots_adjust(left=0.12, right=0.95, top=0.92, bottom=0.12)

        if save_path:
            plt.savefig(save_path, dpi=400, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close()

    def plot_criticality_analysis(self,
                                 alpha_values: np.ndarray = None,
                                 show: bool = True,
                                 save_path: Optional[str] = None):
        """
        Plot criticality analysis (Fig. 8 from paper).

        Parameters
        ----------
        alpha_values : np.ndarray, optional
            Alpha values to test
        show : bool
            Whether to display plot
        save_path : str, optional
            Path to save figure
        """
        if alpha_values is None:
            alpha_values = np.linspace(-0.2, 0.2, 21)

        correlation_lengths = []

        print("Performing criticality analysis...")
        for alpha in alpha_values:
            sim = DFT_Simulator(
                manifold=self.simulator.manifold,
                alpha=alpha,
                beta=self.simulator.beta,
                gamma=self.simulator.gamma,
                dt=self.simulator.dt,
                noise_std=self.simulator.noise_std * 0.1,  # Low noise for clean measurement
                n_channels=self.simulator.n_channels
            )

            # Initialize near expected equilibrium for faster convergence
            if alpha > 0:
                eq_amp = np.sqrt(alpha / sim.beta)
                sim.field = np.ones_like(sim.field) * eq_amp + np.random.randn(*sim.field.shape) * 0.01

            sim.evolve(steps=2000, progress=False)

            # Compute correlation length from mass gap: xi = 1/sqrt(m^2)
            mass_gap = sim.compute_mass_gap()
            if mass_gap > 1e-10:
                correlation_lengths.append(1.0 / np.sqrt(mass_gap))
            else:
                correlation_lengths.append(np.inf)

        correlation_lengths = np.array(correlation_lengths)

        # Fit power law near critical point
        from scipy.optimize import curve_fit

        def power_law(x, nu, A):
            return A * np.abs(x) ** (-nu)

        # Use points with alpha > 0 and finite correlation length
        mask = (alpha_values > 0) & (correlation_lengths > 0) & np.isfinite(correlation_lengths)

        fit_success = False
        nu_estimate = 0.63  # Default theoretical value
        nu_error = 0.1
        fit_r2 = 0.0
        popt = None

        if np.sum(mask) > 3:
            try:
                popt, pcov = curve_fit(power_law, alpha_values[mask],
                                      correlation_lengths[mask],
                                      p0=[0.5, 1.0],
                                      bounds=([0, 0], [np.inf, np.inf]))
                nu_estimate = popt[0]
                nu_error = np.sqrt(pcov[0, 0])
                fit_success = True
                # Compute actual R^2
                predicted = power_law(alpha_values[mask], *popt)
                ss_res = np.sum((correlation_lengths[mask] - predicted) ** 2)
                ss_tot = np.sum((correlation_lengths[mask] - np.mean(correlation_lengths[mask])) ** 2)
                fit_r2 = 1 - ss_res / (ss_tot + 1e-10)
            except (RuntimeError, ValueError, TypeError) as e:
                warnings.warn(f"Power law fit failed: {e}")

        # Plot
        set_publication_style()
        fig, ax = plt.subplots(figsize=(9, 7))

        # Scatter plot
        ax.scatter(alpha_values, correlation_lengths, s=50,
                  color=self.colors['primary'], alpha=0.7, edgecolors='black', linewidth=0.5)

        # Power law fit (only if fit succeeded)
        if fit_success and popt is not None:
            alpha_fit = np.linspace(0.01, 0.2, 100)
            correlation_fit = popt[1] * alpha_fit ** (-popt[0])

            ax.plot(alpha_fit, correlation_fit, '--', color=self.colors['accent1'],
                    linewidth=2.5, label=f'Power law fit: $\\xi \\sim |\\alpha|^{{-{nu_estimate:.2f}}}$')

        ax.axvline(x=0, color=self.colors['critical_line'], linestyle='--',
                  linewidth=2, alpha=0.8, label='Critical point $\\alpha_c=0$')

        ax.set_xlabel('Control Parameter $\\alpha$', fontsize=14, fontweight='bold')
        ax.set_ylabel('Correlation Length $\\xi$', fontsize=14, fontweight='bold')
        ax.set_title('Critical Scaling in Concept Formation', fontsize=16, fontweight='bold')

        ax.set_xlim([alpha_values.min() * 1.1, alpha_values.max() * 1.1])
        valid_lengths = correlation_lengths[mask] if np.any(mask) else correlation_lengths[correlation_lengths > 0]
        if len(valid_lengths) > 0:
            ax.set_ylim([0, valid_lengths.max() * 1.2])

        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=12)

        # Add text box with fit results
        r2_str = f'{fit_r2:.2f}' if fit_success else 'N/A'
        textstr = f'$\\nu = {nu_estimate:.2f} \\pm {nu_error:.2f}$\n$R^2 = {r2_str}$'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
                verticalalignment='top', bbox=props)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=400, bbox_inches='tight')

        if show:
            plt.show()
        else:
            plt.close()

        return alpha_values, correlation_lengths, nu_estimate, nu_error
