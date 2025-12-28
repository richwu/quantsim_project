"""
GPU-Accelerated Market Simulation Demo

This script demonstrates the basic usage of the QuantSimLab library for running
high-frequency stochastic market simulations on GPU hardware. It showcases
the setup of a pairs trading scenario with correlated assets.
"""

import torch
import time
from quantsim.config import SimulationConfig
from quantsim.physics.standard import MultivariateGBM

def run_diagnostics():
    print(f"🔥 Hardware Check: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    # 1. Configure High-Res Simulation (1-Minute Bars)
    cfg = SimulationConfig(
        t_horizon=1.0, 
        freq='1min', 
        n_sims=5000, 
        device='cuda'
    )
    
    print(f"📊 Spec: Generating {cfg.n_sims} paths of {cfg.freq} resolution ({cfg.n_steps} steps).")
    
    # Audit Memory
    mem_gb = cfg.audit_memory(n_assets=2)
    print(f"💾 VRAM Required: {mem_gb:.2f} GB")
    
    # 2. Setup Pairs Trading Scenario (Correlated Assets)
    mu = torch.tensor([0.05, 0.05], device=cfg.device)
    sigma = torch.tensor([0.2, 0.2], device=cfg.device)
    corr = torch.tensor([[1.0, 0.8], [0.8, 1.0]], device=cfg.device)
    
    model = MultivariateGBM(cfg, mu, sigma, corr)
    
    # 3. Benchmark Execution
    s0 = torch.tensor([100.0, 100.0], device=cfg.device)
    
    torch.cuda.synchronize()
    t0 = time.time()
    
    with torch.no_grad():
        results = model(s0)
    
    torch.cuda.synchronize()
    t1 = time.time()
    
    print(f"🚀 Completed in {t1-t0:.4f} seconds.")
    print(f"📉 Output Tensor Shape: {results['price'].shape}")

if __name__ == "__main__":
    run_diagnostics()