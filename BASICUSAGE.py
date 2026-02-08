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
