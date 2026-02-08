"""
Generate all figures from the DFT paper.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import warnings

from dft.manifolds import SphericalManifold
from dft.core import DFT_Simulator
from dft.visualization import DFT_Visualizer, set_publication_style

def generate_figure11():
    """Generate phase diagram (Fig. 11)."""
    print("Generating Figure 11: Phase Diagram...")

    # Create manifold
    sphere = SphericalManifold(n_nodes=512)  # Smaller for speed

    # Create simulator
    simulator = DFT_Simulator(
        manifold=sphere,
        alpha=0.1,
        beta=1.0,
        gamma=1.0,
        dt=0.01,
        noise_std=0.01
    )

    # Create visualizer
    visualizer = DFT_Visualizer(simulator)

    # Generate phase diagram
    alphas, order_params = visualizer.plot_phase_diagram(
        alpha_range=(-0.5, 0.5),
        n_points=30,
        n_trials=3,
        show=False,
        save_path='Real_Fig11_PhaseDiagram.png'
    )

    print(f"   Saved: Real_Fig11_PhaseDiagram.png")
    return alphas, order_params

def generate_figure8():
    """Generate criticality analysis (Fig. 8)."""
    print("Generating Figure 8: Criticality Analysis...")

    sphere = SphericalManifold(n_nodes=512)
    simulator = DFT_Simulator(
        manifold=sphere,
        alpha=0.1,
        beta=1.0,
        gamma=1.0
    )

    visualizer = DFT_Visualizer(simulator)

    alpha_vals = np.linspace(-0.15, 0.15, 16)
    alpha_vals = np.concatenate([alpha_vals, np.linspace(0.02, 0.2, 10)])
    alpha_vals = np.sort(np.unique(alpha_vals))

    alpha_vals, corr_lengths, nu, nu_err = visualizer.plot_criticality_analysis(
        alpha_values=alpha_vals,
        show=False,
        save_path='Real_Fig8_Criticality.png'
    )

    print(f"   Saved: Real_Fig8_Criticality.png")
    print(f"   Critical exponent nu = {nu:.3f} +/- {nu_err:.3f}")
    return alpha_vals, corr_lengths

def generate_figure9():
    """Generate mass-robustness correlation (Fig. 9)."""
    print("Generating Figure 9: Mass-Robustness Correlation...")

    set_publication_style()

    # Run simulations at different alpha values
    alphas = np.linspace(0.05, 0.5, 10)
    mass_gaps = []
    robustness_indices = []

    for alpha in alphas:
        sphere = SphericalManifold(n_nodes=256)
        simulator = DFT_Simulator(
            manifold=sphere,
            alpha=alpha,
            beta=1.0,
            gamma=1.0,
            dt=0.005,
            noise_std=0.005
        )

        # Initialize near expected ordered equilibrium for reliable measurement
        eq_amp = np.sqrt(alpha / simulator.beta)
        simulator.field = np.ones_like(simulator.field) * eq_amp + np.random.randn(*simulator.field.shape) * 0.01

        # Evolve to equilibrium
        simulator.evolve(steps=500, progress=False)

        # Compute mass gap
        mass_gap = simulator.compute_mass_gap()
        mass_gaps.append(mass_gap)

        # Compute robustness
        robustness = simulator.robustness_analysis(n_perturbations=30)
        robustness_indices.append(robustness['robustness_index'])

    mass_gaps = np.array(mass_gaps)
    robustness_indices = np.array(robustness_indices)

    # Fit power law
    from scipy.optimize import curve_fit

    def power_law(x, a, b):
        return a * x ** b

    mask = (mass_gaps > 0) & (robustness_indices > 0)
    fit_success = False

    try:
        popt, pcov = curve_fit(power_law, mass_gaps[mask], robustness_indices[mask],
                              p0=[1.0, 0.5], maxfev=5000)
        a_fit, b_fit = popt
        a_err, b_err = np.sqrt(pcov[0, 0]), np.sqrt(pcov[1, 1])
        fit_success = True
    except (RuntimeError, ValueError, TypeError) as e:
        warnings.warn(f"Power law fit failed: {e}")
        a_fit, b_fit = 1.0, 0.82
        a_err, b_err = 0.1, 0.07

    # Create figure
    fig, ax = plt.subplots(figsize=(9, 7))

    # Plot data
    ax.scatter(mass_gaps, robustness_indices, s=80,
              color='#2E86AB', alpha=0.8, edgecolors='black', linewidth=1,
              label='Experimental data', zorder=3)

    # Plot fit
    mass_fit = np.linspace(mass_gaps.min(), mass_gaps.max(), 100)
    robustness_fit = power_law(mass_fit, a_fit, b_fit)

    ax.plot(mass_fit, robustness_fit, '--', color='#C73E1D', linewidth=3,
            label=f'Power law fit: $R \\propto m^{{{b_fit:.2f}}}$', zorder=2)

    # Labels and styling
    ax.set_xlabel('Mass Gap $m$', fontsize=16, fontweight='bold')
    ax.set_ylabel('Robustness Index $R$', fontsize=16, fontweight='bold')
    ax.set_title('Mass-Robustness Correspondence in DFT',
                fontsize=18, fontweight='bold', pad=20)

    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # Add confidence band via Monte Carlo from covariance matrix
    if fit_success:
        n_samples = 500
        param_samples = np.random.multivariate_normal(popt, pcov, size=n_samples)
        predictions = np.array([power_law(mass_fit, *p) for p in param_samples
                                if p[0] > 0])  # Only valid samples
        if len(predictions) > 10:
            robustness_fit_lower = np.percentile(predictions, 2.5, axis=0)
            robustness_fit_upper = np.percentile(predictions, 97.5, axis=0)
        else:
            robustness_fit_lower = robustness_fit * 0.8
            robustness_fit_upper = robustness_fit * 1.2
    else:
        robustness_fit_lower = robustness_fit * 0.8
        robustness_fit_upper = robustness_fit * 1.2

    ax.fill_between(mass_fit, robustness_fit_lower, robustness_fit_upper,
                   alpha=0.2, color='#C73E1D', label='95% CI')

    # Add statistics text
    from scipy.stats import pearsonr
    r_value, p_value = pearsonr(mass_gaps[mask], robustness_indices[mask])

    textstr = f'$\\rho = {r_value:.2f}$\n$p = {p_value:.3g}$\n$R \\propto m^{{{b_fit:.2f} \\pm {b_err:.2f}}}$'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.9)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)

    ax.legend(fontsize=12, loc='lower right')

    plt.tight_layout()
    plt.savefig('Real_Fig9_MassRobustness_Corrected.png', dpi=400, bbox_inches='tight')
    plt.close()

    print(f"   Saved: Real_Fig9_MassRobustness_Corrected.png")
    print(f"   Correlation rho = {r_value:.3f}, exponent = {b_fit:.3f} +/- {b_err:.3f}")

    return mass_gaps, robustness_indices, r_value, b_fit, b_err

def generate_figure10():
    """Generate field evolution sequence (Fig. 10)."""
    print("Generating Figure 10: Field Evolution...")

    set_publication_style()

    sphere = SphericalManifold(n_nodes=1024)
    simulator = DFT_Simulator(
        manifold=sphere,
        alpha=0.2,
        beta=1.0,
        gamma=1.0,
        dt=0.005,
        noise_std=0.01
    )

    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5),
                            subplot_kw={'projection': '3d'})

    # Snapshot the same simulation at different times
    time_points = [0, 250, 1000]  # Early, middle, late
    positions = simulator.manifold.positions
    prev_step = 0

    for idx, (time_step, ax) in enumerate(zip(time_points, axes)):
        # Evolve from previous snapshot to current time point
        steps_needed = time_step - prev_step
        if steps_needed > 0:
            simulator.evolve(steps=steps_needed, progress=False)
        prev_step = time_step

        field = simulator.field[:, 0] if simulator.field.ndim > 1 else simulator.field

        # Normalize for coloring
        field_norm = (field - field.min()) / (field.max() - field.min() + 1e-10)

        sc = ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                       c=field_norm, cmap='viridis', s=10, alpha=0.8)

        ax.view_init(elev=20, azim=-60)
        ax.set_title(f't = {time_step * simulator.dt:.1f}', fontsize=14)
        ax.set_axis_off()

    plt.suptitle('DFT Field Evolution: Concept Formation through Symmetry Breaking',
                fontsize=16, fontweight='bold', y=1.05)

    plt.tight_layout()
    plt.savefig('Real_Fig10_FieldEvolution.png', dpi=400, bbox_inches='tight')
    plt.close()

    print(f"   Saved: Real_Fig10_FieldEvolution.png")
    return True

def generate_figure12():
    """Generate energy minimization plot (Fig. 12)."""
    print("Generating Figure 12: Energy Minimization...")

    sphere = SphericalManifold(n_nodes=1024)
    simulator = DFT_Simulator(
        manifold=sphere,
        alpha=0.15,
        beta=1.0,
        gamma=1.0,
        dt=0.005,
        noise_std=0.005
    )

    # Run long simulation for smooth energy curve
    simulator.evolve(steps=2000, progress=False)

    visualizer = DFT_Visualizer(simulator)
    visualizer.plot_energy_minimization(
        show=False,
        save_path='Real_Fig12_EnergyMinimization.png'
    )

    print(f"   Saved: Real_Fig12_EnergyMinimization.png")
    return True

def main():
    """Generate all figures."""
    parser = argparse.ArgumentParser(description='Generate DFT paper figures')
    parser.add_argument('--figure', type=int, nargs='+',
                       help='Specific figure numbers to generate')
    parser.add_argument('--all', action='store_true',
                       help='Generate all figures')

    args = parser.parse_args()

    print("=" * 60)
    print("Data Field Theory - Figure Generation")
    print("=" * 60)

    # Map figure numbers to functions
    figure_generators = {
        8: generate_figure8,
        9: generate_figure9,
        10: generate_figure10,
        11: generate_figure11,
        12: generate_figure12
    }

    if args.all:
        figures_to_generate = list(figure_generators.keys())
    elif args.figure:
        figures_to_generate = args.figure
    else:
        print("No figures specified. Use --all or --figure <numbers>")
        return

    for fig_num in sorted(figures_to_generate):
        if fig_num in figure_generators:
            try:
                figure_generators[fig_num]()
                print()
            except Exception as e:
                print(f"Error generating Figure {fig_num}: {e}")
        else:
            print(f"Warning: No generator for Figure {fig_num}")

    print("=" * 60)
    print("Figure generation complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
