import torch
from .engine import StochasticProcess

class MultivariateGBM(StochasticProcess):
    """
    Simulates N correlated assets.
    SDE: dS = mu*S*dt + sigma*S*dW_correlated
    """
    def __init__(self, config, mu: torch.Tensor, sigma: torch.Tensor, corr_matrix: torch.Tensor):
        super().__init__(config)
        # Parameters should be shape [n_assets]
        self.register_buffer('mu', mu)         # Drift
        self.register_buffer('sigma', sigma)   # Volatility
        
        # Cholesky Decomposition for Correlation: L @ L.T = Correlation
        # We use this to mix the independent random noise
        L = torch.linalg.cholesky(corr_matrix)
        self.register_buffer('L', L)

    def forward(self, s0: torch.Tensor) -> dict:
        """
        s0 shape: [n_sims, n_assets] or [n_assets]
        """
        n_sims = self.config.n_sims
        n_steps = self.config.n_steps
        n_assets = self.mu.shape[0]

        # 1. Generate Independent Brownian Motion: [n_sims, n_steps, n_assets]
        # Memory Alloc 1: The main noise tensor
        dW = self._brownian_motion((n_sims, n_steps, n_assets))

        # 2. Apply Correlation In-Place (reuses dW memory if dimensions allow, 
        # but einsum usually allocates new. We overwrite dW to free old memory immediately)
        #    Correlate the noise: dW_corr = dW_uncorr @ L.T
        dW = torch.einsum('bti,ji->btj', dW, self.L)

        # 3. Exact Solution (Log-Normal): 
        # S_t = S_0 * exp( (mu - 0.5*sigma^2)*t + sigma*W_t )
        
        # 3. Cumulative sum of noise (Brownian Path)
        # Memory Alloc 2: The path tensor (W_t)
        torch.cumsum(dW, dim=1, out=dW) # In-place overwrite of dW to become W_t
        W_t = dW # Rename for clarity
        
        # 4. Construct Time Vector (Tiny memory)
        # Create time ramp [0, dt, 2dt, ... T]
        t = torch.linspace(0, self.config.t_horizon, n_steps, device=self.config.device)
        t = t.view(1, n_steps, 1) # Broadcastable shape

        # Drift Term: (mu - 0.5 * sigma^2) * t
        # drift_term = (self.mu - 0.5 * self.sigma**2) * t
        # 5. Calculate Log Returns In-Place
        # drift = (mu - 0.5*sigma^2)
        drift_coeff = self.mu - 0.5 * self.sigma**2


        # Reuse W_t memory for the final log_ret
        # log_ret = sigma * W_t + drift * t
        # Operation: W_t *= sigma (In-place)
        W_t.mul_(self.sigma) 
        # Operation: W_t += drift * t (In-place)
        W_t.add_(drift_coeff * t)

        # W_t now holds the log returns.
        
        # 6. Exponentiate In-Place
        W_t.exp_()
        
        # 7. Apply Initial Price
        if s0.dim() == 1:
            s0 = s0.reshape(1, 1, n_assets)
        
        # Final Multiplication (Broadcasting s0)
        # We can't do this purely in-place easily due to broadcasting, but this is the final step.
        W_t.mul_(s0)

        return {"price": W_t}

        
        # Diffusion Term: sigma * W_t
        # diffusion_term = self.sigma * W_t

        # # Combine
        # log_ret = drift_term + diffusion_term
        
        # # Add initial price (in log space)
        # # s0 needs to reshape to [n_sims, 1, n_assets]
        # if s0.dim() == 1:
        #     s0 = s0.expand(n_sims, n_assets)
        
        # s_paths = s0.unsqueeze(1) * torch.exp(log_ret)
        
        # return {"price": s_paths}