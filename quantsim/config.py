from dataclasses import dataclass
from typing import Literal, Optional
import torch

# Trading hours per day (NYSE standard)
TRADING_HOURS = 6.5 

@dataclass
class SimulationConfig:
    """
    Dynamic configuration that adjusts n_steps based on frequency.
    """
    # Time Settings
    t_horizon: float = 1.0        # Time in years
    freq: Literal['1min', '5min', '15min', '1h', '1d'] = '1d'
    
    # Batch Settings
    n_sims: int = 10_000          # Reduce this for '1min' simulations!
    
    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32

    @property
    def steps_per_year(self) -> int:
        """Calculates discrete steps per year based on frequency."""
        minutes_per_year = 252 * TRADING_HOURS * 60
        
        mapping = {
            '1min':  int(minutes_per_year),             # ~98,280 steps
            '5min':  int(minutes_per_year / 5),         # ~19,656 steps
            '15min': int(minutes_per_year / 15),        # ~6,552 steps
            '1h':    int(minutes_per_year / 60),        # ~1,638 steps
            '1d':    252                                # 252 steps
        }
        return mapping[self.freq]

    @property
    def n_steps(self) -> int:
        """Total steps for the simulation horizon."""
        return int(self.t_horizon * self.steps_per_year)

    @property
    def dt(self) -> float:
        """Time delta in years."""
        return 1.0 / self.steps_per_year

    # def audit_memory(self, n_assets: int = 1) -> float:
    #     """
    #     Estimates VRAM usage in GB. 
    #     Formula: (Sims * Steps * Assets * 4 bytes) / 1024^3
    #     """
    #     total_elements = self.n_sims * self.n_steps * n_assets
    #     gb_usage = (total_elements * 4) / (1024**3)
    #     return gb_usage
    def audit_memory(self, n_assets: int) -> float:
        """
        Estimates Peak VRAM usage in GB.
        Formula: (Sims * Steps * Assets * 4 bytes) * Safety_Factor
        """
        total_elements = self.n_sims * self.n_steps * n_assets
        raw_gb = (total_elements * 4) / (1024**3)
        
        # Safety Factor: 
        # PyTorch needs scratch space for:
        # 1. The Output Tensor
        # 2. The Noise Tensor (dW)
        # 3. Correlation broadcasting overhead
        # We estimate peak usage is ~2.5x the final storage size.
        safety_factor = 2.5 
        
        return raw_gb * safety_factor