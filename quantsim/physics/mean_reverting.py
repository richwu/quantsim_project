import torch
from .engine import StochasticProcess

class OrnsteinUhlenbeck(StochasticProcess):
    """
    Simulates Mean-Reverting Spreads with DYNAMIC EQUILIBRIUM.
    
    Physics Model:
    1. Global Equilibrium (The Moving Target):
       dM_t = sigma_mean * dW_global
       
    2. Spread Dynamics (The Rubber Band):
       dX_t = theta * (M_t - X_t) * dt + sigma_spread * dW_idiosyncratic
       
    This forces all paths to revert towards a wandering mean M_t, 
    simulating realistic "Regime Shifts" in the spread.
    """
    def __init__(self, config, theta: float, mu_init: float, sigma_spread: float, sigma_mean: float = 0.0):
        super().__init__(config)
        self.theta = torch.tensor(theta, device=config.device, dtype=config.dtype)
        self.mu_init = torch.tensor(mu_init, device=config.device, dtype=config.dtype)
        self.sigma_spread = torch.tensor(sigma_spread, device=config.device, dtype=config.dtype)
        self.sigma_mean = torch.tensor(sigma_mean, device=config.device, dtype=config.dtype)

    def forward(self, x0: torch.Tensor) -> dict:
        """
        Generates mean-reverting paths tracked against a global moving mean.
        """
        n_sims, n_steps = self.config.n_sims, self.config.n_steps
        dt = self.dt
        sqrt_dt = self.sqrt_dt
        device = self.config.device
        dtype = self.config.dtype

        # 1. Generate the Global Macro Trend (M_t)
        # This is ONE path shared by all simulations (The "Market Regime")
        # Shape: [1, n_steps]
        dW_global = torch.randn((1, n_steps), device=device, dtype=dtype) * sqrt_dt
        
        # M_t starts at mu_init and wanders
        # We use cumsum to build the Random Walk for the Mean
        M_changes = dW_global * self.sigma_mean
        M_t = torch.cumsum(M_changes, dim=1) + self.mu_init
        
        # Pad M_t with initial value for t=0 loop handling
        # M_t_full shape: [1, n_steps + 1]
        M_t_full = torch.cat([self.mu_init.view(1, 1), M_t], dim=1)

        # 2. Generate Idiosyncratic Noise for the Spread (Specific to each path)
        # Shape: [n_sims, n_steps]
        dW_spread = torch.randn((n_sims, n_steps), device=device, dtype=dtype) * sqrt_dt

        # 3. Simulate Spread X_t (Euler-Maruyama)
        X = torch.zeros(n_sims, n_steps + 1, device=device, dtype=dtype)
        
        if x0.dim() == 0: x0 = x0.expand(n_sims)
        X[:, 0] = x0

        # Pre-compute constants
        theta_dt = self.theta * dt
        vol_shock = self.sigma_spread # dW is already scaled

        for t in range(n_steps):
            # Current spread values
            x_curr = X[:, t]
            
            # The Target for THIS time step (Broadcasted from Global Trend)
            m_curr = M_t_full[:, t] 
            
            # dX = theta * (Target - Current) * dt + sigma * dW
            # "Pull" force towards the moving target m_curr
            dx = theta_dt * (m_curr - x_curr) + vol_shock * dW_spread[:, t]
            
            X[:, t+1] = x_curr + dx

        # Return both the individual paths AND the theoretical mean path for visualization
        # We assume the user wants to see the Global Mean Trend that drove this batch
        return {
            "spread": X.unsqueeze(-1),
            "theoretical_mean": M_t_full.expand(n_sims, -1).unsqueeze(-1) 
        }