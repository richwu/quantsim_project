from abc import ABC, abstractmethod
from typing import Tuple, Dict
import torch
import torch.nn as nn
from ..config import SimulationConfig

class StochasticProcess(nn.Module, ABC):
    """
    Abstract Base Class for all SDEs.
    Inherits from nn.Module to allow future gradient descent on parameters (Calibration).
    """
    def __init__(self, config: SimulationConfig):
        super().__init__()
        self.config = config
        self.dt = torch.tensor(config.dt, device=config.device, dtype=config.dtype)
        self.sqrt_dt = torch.sqrt(self.dt)

    @abstractmethod
    def forward(self, x0: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Generates full paths [n_sims, n_steps, n_assets].
        Args:
            x0: Initial state [n_sims, n_assets]
        Returns:
            Dict containing 'spot', 'vol', etc.
        """
        pass

    def _brownian_motion(self, shape: Tuple[int, ...]) -> torch.Tensor:
        """
        Generates standard Wiener Process increments dW ~ N(0, dt).
        Output shape: [n_sims, n_steps, n_assets]
        """
        # Generate N(0, 1) noise
        z = torch.randn(shape, device=self.config.device, dtype=self.config.dtype)
        # Scale by sqrt(dt)
        return z * self.sqrt_dt