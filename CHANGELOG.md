# Changelog - QuantSimLab

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2025-12-28

### Added

#### Core Simulation Engine
- **Geometric Brownian Motion (GBM)**: Analytical solution using Itô's Lemma for drift-diffusion processes
- **Ornstein-Uhlenbeck Process**: Mean-reverting dynamics for pairs trading with configurable reversion speed (θ)
- **Multivariate Portfolio Simulation**: Block-diagonal factor model with sector clustering
- **GPU Acceleration**: CUDA-optimized tensor operations with automatic device selection
- **Memory Management**: VRAM auditing and pre-allocation checks to prevent OOM errors

#### Configuration System
- `SimulationConfig` class with support for multiple frequencies (1min, 5min, 1h, 1d)
- Automatic optimal device detection (`_get_optimal_device()`)
- Configurable time horizons (0.1 to 5.0 years) and Monte Carlo path counts

#### Visualization & UI
- Streamlit dashboard with real-time parameter controls
- Plotly WebGL rendering for high-performance visualization
- Interactive correlation heatmaps for portfolio analysis
- Hardware monitoring (VRAM usage, device information)

#### Mathematical Features
- **Dynamic Equilibrium**: Optional stochastic mean for OU processes
- **Correlation Structures**: User-defined correlation matrices with validation
- **Risk Budgeting**: Log-normal volatility distribution across assets
- **In-Place Operations**: Memory-efficient tensor operations with `torch.no_grad()`

#### Documentation
- Comprehensive theoretical deep dive report (378 lines)
- Milestone 1 technical retrospective
- Architecture diagrams and user guides
- Mathematical derivations and analytical benchmarks

### Engineering

#### Performance Optimizations
- WSL2/Linux optimization with Ext4 filesystem
- CPU-side downsampling for visualization (5k points/line)
- Hybrid GPU detection for multi-GPU systems
- Cholesky decomposition caching for correlation matrices

#### Testing & Quality
- Unit test coverage for core simulation modules
- Functional tests for end-to-end workflows
- Type hints throughout codebase (MyPy compatible)
- Linting with Ruff and formatting with Black

### Known Issues
- Obsidian-style image reference in `docs/GPU-Accelerated Stochastic Environment Generator.md` (line 37)
- Limited to Python 3.12+ due to modern type system usage

### Dependencies
- PyTorch 2.9.0 (CUDA 12.8)
- Streamlit 1.50.0
- Plotly 5.22.0
- Polars 1.36.0
- NumPy 2.0.0+
- SciPy 1.15.2
- PyTorch Geometric 2.7.0

---

## [Unreleased]

### Planned Features
- Hawkes Process for microstructure noise and trade clustering
- Heston stochastic volatility model
- Regime-switching dynamics (Hidden Markov Models)
- Jump-diffusion processes (Merton model)
- VECM (Vector Error Correction Model) for cointegration
- Data export to PyArrow/Parquet format
- Analytical benchmarks for First Passage Times (Ricciardi-Sato)
- Multi-GPU support for portfolio simulations (N > 1000 assets)

### Future Enhancements
- Integration with popular RL frameworks (Stable-Baselines3, Ray RLlib)
- Pre-built GNN architectures for portfolio optimization
- Transaction cost models and market impact simulation
- Real-time streaming mode for live trading research
- Web API for remote simulation execution

---

**Note**: Version 0.1.0 represents Milestone 1 - foundational simulation engine with GPU acceleration. All core mathematical models have passed unit and functional testing.
