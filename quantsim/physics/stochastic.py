import torch
from .engine import StochasticProcess

class HestonProcess(StochasticProcess):
    """
    Heston Stochastic Volatility Model.
    dS = mu*S*dt + sqrt(v)*S*dW_s
    dv = kappa*(theta - v)*dt + xi*sqrt(v)*dW_v
    correlation(dW_s, dW_v) = rho
    """
    def __init__(self, config, mu, kappa, theta, xi, rho):
        super().__init__(config)
        self.mu = mu        # Asset Drift
        self.kappa = kappa  # Mean reversion speed of variance
        self.theta = theta  # Long-run variance
        self.xi = xi        # Volatility of Volatility
        self.rho = rho      # Correlation between asset and variance

    def forward(self, s0: float, v0: float) -> dict:
        n_sims = self.config.n_sims
        n_steps = self.config.n_steps
        
        # Pre-allocate memory on GPU
        S = torch.zeros(n_sims, n_steps + 1, device=self.config.device)
        V = torch.zeros(n_sims, n_steps + 1, device=self.config.device)
        
        S[:, 0] = s0
        V[:, 0] = v0
        
        # Generate correlated Brownian Motions
        # Z1, Z2 are independent N(0, 1)
        Z1 = torch.randn(n_sims, n_steps, device=self.config.device)
        Z2 = torch.randn(n_sims, n_steps, device=self.config.device)
        
        # Construct correlated dW
        # dW_s = Z1
        # dW_v = rho*Z1 + sqrt(1-rho^2)*Z2
        dW_s = Z1 * self.sqrt_dt
        dW_v = (self.rho * Z1 + torch.sqrt(1 - self.rho**2) * Z2) * self.sqrt_dt

        # Euler-Maruyama Time Stepping (Loop is unavoidable for Heston due to state dependency)
        # Note: For pure speed, we could write a custom CUDA kernel, but Torch script is fast enough for now.
        for t in range(n_steps):
            v_t = V[:, t]
            s_t = S[:, t]
            
            # Ensure variance stays positive (Full Truncation Scheme)
            v_t_plus = torch.clamp(v_t, min=0.0)
            root_v = torch.sqrt(v_t_plus)
            
            # Update Variance (Mean Reverting)
            dv = self.kappa * (self.theta - v_t_plus) * self.dt + self.xi * root_v * dW_v[:, t]
            V[:, t+1] = v_t + dv
            
            # Update Price
            ds = self.mu * s_t * self.dt + root_v * s_t * dW_s[:, t]
            S[:, t+1] = s_t + ds

        return {"price": S, "variance": V}