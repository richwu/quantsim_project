"""
QuantSimLab: GPU-Accelerated Stochastic Market Environment

A high-fidelity simulation platform for generating synthetic financial data
to train Reinforcement Learning agents and Graph Neural Networks.

Core Modules:
    - config: Simulation configuration and hardware management
    - physics: Stochastic process implementations (GBM, OU, Factor Models)
    - data: Data I/O and export utilities
    - vis: Visualization and interactive dashboard

Example:
    >>> import quantsim  # Package name remains 'quantsim' for Python convention
    >>> from quantsim.config import SimulationConfig
    >>> from quantsim.physics.standard import MultivariateGBM
    >>> 
    >>> cfg = SimulationConfig(t_horizon=1.0, freq='1d', n_sims=1000)
    >>> model = MultivariateGBM(cfg, mu, sigma, corr)
    >>> results = model(s0)
"""

__version__ = "0.1.0"
__author__ = "Richard Wu"
__email__ = "gwu188@gmail.com"
__license__ = "MIT"

# Core configuration
from quantsim.config import SimulationConfig

# Physics engines
from quantsim.physics.standard import MultivariateGBM
from quantsim.physics.mean_reverting import OrnsteinUhlenbeck

__all__ = [
    "__version__",
    "SimulationConfig",
    "MultivariateGBM",
    "OrnsteinUhlenbeck",
]
