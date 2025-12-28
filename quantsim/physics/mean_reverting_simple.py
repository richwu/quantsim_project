import torch
from .engine import StochasticProcess

class OrnsteinUhlenbeck(StochasticProcess):
    """
    Simulates Mean-Reverting Spreads for Pairs Trading.
    SDE: dX = theta * (mu - X) * dt + sigma * dW
    
    This uses the Exact Solution (Gaussian Transition Density) to ensure
    stability even at lower resolutions, though Euler is used here for 
    maximum GPU throughput at 1-min resolution.
    """
    def __init__(self, config, theta: float, mu: float, sigma: float):
        super().__init__(config)
        self.theta = torch.tensor(theta, device=config.device, dtype=config.dtype)
        self.mu = torch.tensor(mu, device=config.device, dtype=config.dtype)
        self.sigma = torch.tensor(sigma, device=config.device, dtype=config.dtype)

    def forward(self, x0: torch.Tensor) -> dict:
        """
        Generates mean-reverting paths.
        x0 shape: [n_sims, 1] (Initial spread value, usually 0.0)
        """
        n_sims, n_steps = self.config.n_sims, self.config.n_steps
        
        # Pre-allocate output tensor
        # X: [n_sims, n_steps]
        X = torch.zeros(n_sims, n_steps + 1, device=self.config.device, dtype=self.config.dtype)
        
        if x0.dim() == 0: x0 = x0.expand(n_sims)
        X[:, 0] = x0

        # Generate Noise: [n_sims, n_steps]
        # We simulate a single asset (the spread itself)
        dW = self._brownian_motion((n_sims, n_steps))

        # Vectorized Exact Solution (Conditional Gaussian)
        # X_{t+1} = X_t * e^(-theta*dt) + mu * (1 - e^(-theta*dt)) + sigma * sqrt((1 - e^(-2*theta*dt)) / 2theta) * N(0,1)
        # However, for 1-min bars, simple Euler-Maruyama is sufficient and faster to compute:
        # X_{t+1} = X_t + theta*(mu - X_t)*dt + sigma*dW
        
        # We use a loop here because X_{t+1} depends on X_t. 
        # For pure vectorization without loops, we would need the exact integral solution 
        # involving cumulative sums of weighted noise, but that consumes massive memory.
        # The loop on GPU is efficient enough for 1D arrays.
        
        dt = self.dt
        
        # Pre-compute constants
        decay = 1.0 - self.theta * dt
        mean_pull = self.theta * self.mu * dt
        vol_shock = self.sigma # dW is already scaled by sqrt(dt)
        
        for t in range(n_steps):
            # X_{t+1} = X_t - theta*X_t*dt + theta*mu*dt + sigma*dW
            # X_{t+1} = X_t * (1 - theta*dt) + (theta*mu*dt) + sigma*dW
            X[:, t+1] = X[:, t] * decay + mean_pull + vol_shock * dW[:, t]

        return {"spread": X.unsqueeze(-1)} # Add feature dim for consistency