"""
Basic DFT simulation example.
"""

from dft.manifolds import SphericalManifold
from dft.core import DFT_Simulator
from dft.visualization import DFT_Visualizer, set_publication_style

def main():
    """Run basic DFT simulation."""
    print("=" * 60)
    print("Data Field Theory - Basic Simulation")
    print("=" * 60)

    # Create spherical manifold
    print("\n1. Creating spherical manifold S^2...")
    sphere = SphericalManifold(n_nodes=1024)
    print(f"   Created manifold with {sphere.n_nodes} nodes")

    # Initialize DFT simulator
    print("\n2. Initializing DFT simulator...")
    simulator = DFT_Simulator(
        manifold=sphere,
        alpha=0.1,      # Symmetry broken phase
        beta=1.0,       # Saturation parameter
        gamma=1.0,      # Kinetic coefficient
        dt=0.01,        # Time step
        noise_std=0.02, # Noise level
        n_channels=1    # Single channel field
    )
    print(f"   Parameters: alpha={simulator.alpha}, beta={simulator.beta}, gamma={simulator.gamma}")

    # Run simulation
    print("\n3. Running DFT evolution...")
    final_field = simulator.evolve(steps=1000, progress=True)

    # Compute observables
    print("\n4. Computing physical observables...")
    observables = simulator.compute_observables()
    print(f"   Mass gap: {observables['mass_gap']:.4f}")
    print(f"   Free energy: {observables['free_energy']:.4f}")
    print(f"   Order parameter: {observables['order_parameter']:.4f}")

    # Robustness analysis
    print("\n5. Performing robustness analysis...")
    robustness = simulator.robustness_analysis(n_perturbations=50)
    print(f"   Robustness index: {robustness['robustness_index']:.4f}")
    print(f"   Mean energy change: {robustness['mean_energy_change']:.6f}")

    # Create visualizations
    print("\n6. Generating visualizations...")
    set_publication_style()
    visualizer = DFT_Visualizer(simulator)

    # Plot field in 3D
    visualizer.plot_field_3d(
        save_path='dft_field_3d.png',
        show=False
    )
    print("   Saved: dft_field_3d.png")

    # Plot energy minimization
    visualizer.plot_energy_minimization(
        save_path='energy_minimization.png',
        show=False
    )
    print("   Saved: energy_minimization.png")

    print("\n" + "=" * 60)
    print("Simulation complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
