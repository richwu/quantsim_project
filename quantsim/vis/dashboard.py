# width='stretch'
import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

# Internal Imports
from quantsim.config import SimulationConfig
from quantsim.physics.standard import MultivariateGBM
from quantsim.physics.mean_reverting import OrnsteinUhlenbeck

def generate_random_market_params(n_assets, mu_range, vol_range, corr_strength, device):
    """
    Generates market parameters with a strictly enforced Block-Diagonal Sector structure.
    
    Architecture:
    - Uses a "Risk Budget" approach to split correlation energy between
      Global Market Factors and Local Sector Factors.
    - Result: Distinct square blocks on the heatmap (Sectors) with a background
      haze of global correlation (Market).
    """
    # --- 1. Drift & Volatility (Log-Normal Priors) ---
    mu = (mu_range[1] - mu_range[0]) * torch.rand(n_assets, device=device) + mu_range[0]
    
    # Log-Normal Volatility (Fat Tails)
    # Sample from N(0, 0.5), map to user range
    raw_vol = torch.distributions.LogNormal(0, 0.5).sample((n_assets,)).to(device)
    raw_vol = torch.clamp(raw_vol, 0.2, 3.0) # Clip extreme outliers
    vol_norm = (raw_vol - 0.2) / 2.8         # Normalize 0-1
    sigma = vol_norm * (vol_range[1] - vol_range[0]) + vol_range[0]

    # --- 2. Correlation Structure (Block-Diagonal + Market) ---
    
    # A. Define Sectors
    # We create ~5-10 sectors depending on asset count
    n_sectors = max(2, n_assets // 5) 
    sector_ids = torch.randint(0, n_sectors, (n_assets,), device=device)
    
    # B. Allocate Correlation Budget
    # Total available "systematic" variance = corr_strength (0.0 to 1.0)
    # We split this: 70% to Global Market, 30% to Sector Clusters
    # This ensures sectors are visible "blocks" on top of the market background.
    
    # Global Loading (Beta Market): shape [N, 1]
    # Magnitude ~ sqrt(0.7 * corr_strength)
    target_mkt_var = 0.7 * corr_strength
    beta_mkt = torch.randn(n_assets, 1, device=device) * 0.1 + np.sqrt(target_mkt_var)
    
    # 20% Negative Correlations (Hedges) - Item 5
    # Inverse ETFs or Safe Havens move opposite to the market factor
    is_hedge = torch.rand(n_assets, 1, device=device) < 0.2
    beta_mkt[is_hedge] *= -1.0 

    # Sector Loading (Beta Sector): shape [N, n_sectors]
    # Magnitude ~ sqrt(0.3 * corr_strength)
    target_sec_var = 0.3 * corr_strength
    beta_sector = torch.zeros(n_assets, n_sectors, device=device)
    
    # Generate random sensitivities for the sector factor
    sec_sensitivities = torch.randn(n_assets, device=device) * 0.1 + np.sqrt(target_sec_var)
    
    # Scatter them into the sparse matrix (One-Hot * sensitivity)
    # Only the column corresponding to the asset's sector gets a value
    beta_sector.scatter_(1, sector_ids.unsqueeze(1), sec_sensitivities.unsqueeze(1))
    
    # C. Assemble the Factor Matrix
    # F = [Beta_Market | Beta_Sector_1 | ... | Beta_Sector_K]
    factors = torch.cat([beta_mkt, beta_sector], dim=1)
    
    # D. Compute Systematic Covariance
    # Cov_sys = F * F.T
    # This naturally creates the Block Diagonal structure
    sys_cov = factors @ factors.T
    
    # E. Add Idiosyncratic Noise (The "Self" Energy)
    # Total Correlation Diagonal must be 1.0
    # So Idiosyncratic = 1.0 - Systematic_Diagonal
    sys_diag = torch.diagonal(sys_cov)
    
    # Numerical safety: If we generated betas too high randomly, clamp them
    sys_diag = torch.clamp(sys_diag, 0.0, 0.99)
    
    idio_cov = torch.diag(1.0 - sys_diag)
    
    # F. Final Matrix
    correlation_matrix = sys_cov + idio_cov
    
    # Enforce strictly 1.0 diagonal and [-1, 1] range
    correlation_matrix.fill_diagonal_(1.0)
    correlation_matrix = torch.clamp(correlation_matrix, -1.0, 1.0)
    
    return mu, sigma, correlation_matrix



def generate_random_market_params_0(n_assets, mu_range, vol_range, corr_strength, device):
    """
    Generates realistic market parameters using Multi-Factor Structure.
    
    Upgrades:
    1. Volatility: Log-Normal distribution (Fat tails).
    2. Correlation: Block-Diagonal Structure (Sectors) + Global Market Factor.
    3. Hedges: ~20% of assets have negative beta (Inverse correlation).
    """
    # --- 1. Drift (Mu) ---
    # Keep uniform, but centered around 0 to allow for losers
    mu = (mu_range[1] - mu_range[0]) * torch.rand(n_assets, device=device) + mu_range[0]
    
    # --- 2. Volatility (Sigma) - ITEM 3: Log-Normal ---
    # Real markets have a "Vol Skew": Most stocks are stable (15-30%), some are wild (>80%).
    # We sample from a LogNormal and map it to the user's requested range.
    
    # Generate standard LogNormal(0, 0.5)
    raw_vol_dist = torch.distributions.LogNormal(0, 0.5).sample((n_assets,)).to(device)
    
    # Cap outliers at 3 sigma for numerical stability in the mapping
    raw_vol_dist = torch.clamp(raw_vol_dist, 0.2, 4.0) 
    
    # Min-Max Normalize to [0, 1]
    vol_norm = (raw_vol_dist - 0.2) / (4.0 - 0.2)
    
    # Scale to User Range
    sigma = vol_norm * (vol_range[1] - vol_range[0]) + vol_range[0]

    # --- 3. Correlation (Multi-Factor) - ITEMS 2 & 5 ---
    # Model: R = Beta_Market * F_Market + Beta_Sector * F_Sector + Idiosyncratic
    
    # A. Global Market Factor (Systemic Risk)
    # Magnitude driven by 'corr_strength'
    beta_mkt = torch.rand(n_assets, 1, device=device) * np.sqrt(corr_strength)
    
    # ITEM 5: Negative Correlations (Hedges)
    # Flip signs for ~20% of assets (e.g., Gold, VIX proxies, Inverse ETFs)
    # Bernoulli(0.8) -> 1 (Positive), 0 (Negative). Map 0 -> -1
    signs = torch.bernoulli(torch.full((n_assets, 1), 0.8, device=device)) * 2 - 1
    beta_mkt *= signs 

    # B. Sector Factors (Clustering)
    # We arbitrarily assign assets to 5 distinct sectors
    n_sectors = 5
    sector_ids = torch.randint(0, n_sectors, (n_assets,), device=device)
    
    # Create Sector Loadings (Sparse Matrix)
    # If asset i is in sector k, it has loading ~0.6 to factor k
    beta_sector = torch.zeros(n_assets, n_sectors, device=device)
    sector_sensitivity = torch.rand(n_assets, device=device) * 0.5 + 0.2 # Random sensitivity
    
    # Vectorized One-Hot assignment
    beta_sector.scatter_(1, sector_ids.unsqueeze(1), sector_sensitivity.unsqueeze(1))
    
    # C. Assemble Factor Matrix F [Assets, 1 + Sectors]
    factors = torch.cat([beta_mkt, beta_sector], dim=1)
    
    # D. Compute Raw Covariance from Factors
    # Cov = F @ F.T
    sys_cov = factors @ factors.T
    
    # E. Add Idiosyncratic Noise (Diagonal) to ensure it's full rank
    # We want the diagonal of the final correlation matrix to be 1.0
    # Current diagonal energy is diag(sys_cov)
    # We need to add (1 - diag(sys_cov))
    current_diag = torch.diagonal(sys_cov)
    
    # Ensure we don't have > 1.0 energy (numerical safeguard)
    current_diag = torch.clamp(current_diag, 0.0, 0.99)
    idio_noise = torch.diag(1.0 - current_diag)
    
    # Final Correlation Matrix
    # Since we constructed it such that Diagonal = 1, this is a valid Correlation Matrix
    correlation_matrix = sys_cov + idio_noise
    
    # Safety clamp
    correlation_matrix = torch.clamp(correlation_matrix, -1.0, 1.0)
    correlation_matrix.fill_diagonal_(1.0)
    
    return mu, sigma, correlation_matrix


# --- Page Config ---
st.set_page_config(
    page_title="QuantLab: RTX 5090 Core",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- NO CUSTOM CSS ---
# We rely purely on Streamlit 1.52 native layout engine to prevent rendering glitches.

# --- Session State Management ---
if 'tensor_data' not in st.session_state:
    st.session_state.tensor_data = None

# --- Sidebar: The Control Panel ---
st.sidebar.header("⚡ Hardware & Physics")

# 1. Hardware Monitor
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    # Convert bytes to GB
    mem_reserved = torch.cuda.memory_reserved(0) / 1024**3
    mem_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    st.sidebar.success(f"**GPU Active:** {gpu_name}")
    # Native Streamlit progress bar
    st.sidebar.progress(min(mem_reserved / mem_total, 1.0), text=f"VRAM: {mem_reserved:.2f} / {mem_total:.1f} GB")
else:
    st.sidebar.error("Running on CPU")

# 2. Simulation Parameters
st.sidebar.subheader("Global Settings")
freq_select = st.sidebar.selectbox("Frequency", ["1min", "5min", "15min", "1h", "1d"], index=0)
t_horizon = st.sidebar.slider("Time Horizon (Years)", 0.1, 5.0, 1.0, 0.1)
n_sims = st.sidebar.number_input("Monte Carlo Paths", 100, 50_000, 2000, step=100)

# 3. Mode Selection
# mode = st.sidebar.radio("Simulation Mode", ["Standard Market (GBM)", "Pairs Spread (OU)"])
mode = st.sidebar.radio("Simulation Mode", 
    ["Standard Market (GBM)", "Pairs Spread (OU)", "Simple Pairs Spread (OU)", "GBM Portfolio (Basket)"]
)

sim_params = {}

if mode == "Standard Market (GBM)":
    st.sidebar.subheader("Asset Dynamics")
    col1, col2 = st.sidebar.columns(2)
    mu_1 = col1.number_input("Drift A", -0.5, 0.5, 0.05)
    mu_2 = col2.number_input("Drift B", -0.5, 0.5, 0.05)
    sigma_1 = col1.number_input("Vol A", 0.01, 1.0, 0.20)
    sigma_2 = col2.number_input("Vol B", 0.01, 1.0, 0.20)
    rho = st.sidebar.slider("Correlation", -1.0, 1.0, 0.85)
    
    sim_params = {"type": "GBM", "mu": [mu_1, mu_2], "sigma": [sigma_1, sigma_2], "rho": rho}

elif mode == "Simple Pairs Spread (OU)": # Pairs Spread (OU)
    st.sidebar.subheader("Mean Reversion Physics - Simple OU")
    theta = st.sidebar.slider("Theta (Reversion Speed)", 0.1, 50.0, 5.0, help="Higher = Snaps back faster")
    sigma_spread = st.sidebar.number_input("Spread Volatility", 0.01, 1.0, 0.15)
    mu_spread = st.sidebar.number_input("Long Term Mean", -5.0, 5.0, 0.0)
    
    sim_params = {"type": "OU_Simple", "theta": theta, "sigma": sigma_spread, "mu": mu_spread}

elif mode == "GBM Portfolio (Basket)":
    st.sidebar.subheader("Portfolio Composition")
    n_assets = st.sidebar.number_input("Number of Assets", 5, 500, 50)
    
    # --- 🛡️ BASKET SAFEGUARD (VRAM CALCULATOR) ---
    # 1. Get step count from current settings (lightweight check)
    # We use a dummy config just to access the n_steps property logic
    calc_cfg = SimulationConfig(t_horizon=t_horizon, freq=freq_select, n_sims=1)
    
    # 2. Constants for RTX 5090
    SAFE_VRAM_LIMIT = 22.0  # GB (Leaving 2GB overhead for OS/Display)
    SAFETY_FACTOR = 2.5     # PyTorch allocation overhead buffer
    BYTES_PER_FLOAT = 4     # float32
    
    # 3. Calculate Memory Cost per single Path
    # Formula: Steps * Assets * 4 bytes * Overhead
    mem_per_path_gb = (calc_cfg.n_steps * n_assets * BYTES_PER_FLOAT * SAFETY_FACTOR) / (1024**3)
    
    # 4. Derive Max Capacity
    max_safe_sims = int(SAFE_VRAM_LIMIT / mem_per_path_gb)
    current_est_gb = n_sims * mem_per_path_gb
    
    # 5. Display Dynamic Feedback
    if n_sims > max_safe_sims:
        st.sidebar.error(f"🚨 **OOM Risk: Config too heavy!**")
        st.sidebar.markdown(f"""
        Your settings require **~{current_est_gb:.1f} GB** VRAM.
        
        **Constraint:**
        - At **{freq_select}** resolution with **{n_assets}** assets,
        - Your RTX 5090 can handle max **{max_safe_sims}** paths.
        
        👉 **Action:** Reduce 'Monte Carlo Paths' to **{int(max_safe_sims * 0.9)}** (top of sidebar).
        """)
    else:
        # Show a "VRAM Usage Bar" specific to this task
        usage_pct = min(1.0, current_est_gb / SAFE_VRAM_LIMIT)
        color = "green" if usage_pct < 0.7 else "orange"
        st.sidebar.caption(f"Est. Batch Size: **{current_est_gb:.1f} GB** / {SAFE_VRAM_LIMIT} GB")
        st.sidebar.progress(usage_pct)
    # ---------------------------------------------

    # Range Sliders for randomization
    mu_range = st.sidebar.slider("Annual Return Range (Drift)", -0.20, 0.50, (-0.05, 0.15))
    vol_range = st.sidebar.slider("Volatility Range", 0.05, 1.0, (0.10, 0.40))
    
    st.sidebar.subheader("Market Structure")
    corr_strength = st.sidebar.slider("Market Correlation Factor", 0.0, 0.95, 0.4, 
                                      help="0 = Independent Assets, 0.9 = High Systemic Risk")
    
    sim_params = {
        "type": "PORTFOLIO", 
        "n": n_assets, 
        "mu_rng": mu_range, 
        "vol_rng": vol_range, 
        "corr": corr_strength
    }

else: # Pairs Spread (OU)
    st.sidebar.subheader("Mean Reversion Physics")
    theta = st.sidebar.slider("Theta (Reversion Speed)", 0.1, 50.0, 5.0)
    sigma_spread = st.sidebar.number_input("Spread Volatility (Noise)", 0.01, 1.0, 0.15)
    
    # --- NEW: Equilibrium Dynamics ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("**:red[Dynamic Equilibrium]**")
    mu_spread = st.sidebar.number_input("Initial Mean", -5.0, 5.0, 0.0)
    sigma_mean = st.sidebar.slider("Equilibrium Instability (Mean Vol)", 0.0, 0.5, 0.10, 0.01, 
                                   help="If > 0, the theoretical mean will wander over time (Regime Drift).")
    
    sim_params = {
        "type": "OU", 
        "theta": theta, 
        "sigma": sigma_spread, 
        "mu": mu_spread, 
        "sigma_mean": sigma_mean  # <--- Added to params
    }

# --- The Engine Room ---
def run_simulation():
    """Executes the GPU Compute and stores in Session State"""
    with st.spinner("🚀 Spooling up RTX 5090..."):
        # 1. Determine Active Assets based on Mode
        if sim_params.get("type") == "PORTFOLIO":
            n_active_assets = sim_params["n"]
        elif sim_params.get("type") == "GBM":
            n_active_assets = 2
        else: # OU
            n_active_assets = 1

        # 2. Setup Config
        cfg = SimulationConfig(
            t_horizon=t_horizon,
            freq=freq_select,
            n_sims=n_sims,
            device="cuda"
        )
        
        # 3. Audit Memory (Critical Step)
        mem_req = cfg.audit_memory(n_assets=n_active_assets)
        vram_limit = 22.0 # Cap at 22GB to leave room for OS/Display
        
        if mem_req > vram_limit:
            st.error(f"""
            🛑 **VRAM Saturation Warning**
            
            The requested simulation requires **~{mem_req:.2f} GB** of VRAM, but your RTX 5090 has **24 GB** (Safe Limit: {vram_limit} GB).
            
            **Why?**
            - Resolution: {freq_select} ({cfg.n_steps} steps)
            - Assets: {n_active_assets}
            - Paths: {n_sims}
            
            **Action:**
            1. Reduce 'Monte Carlo Paths' (e.g., try {int(n_sims/2)})
            2. Reduce 'Time Horizon'
            3. Switch to a lower frequency (e.g., 5min or 15min)
            """)
            return # Stop execution immediately

        # 4. Routing Logic (Existing code)
        t0 = time.time()
        
        if sim_params["type"] == "GBM":
            # mu = torch.tensor(sim_params["mu"], device=cfg.device)
            # sigma = torch.tensor(sim_params["sigma"], device=cfg.device)
            # corr = torch.tensor([[1.0, sim_params["rho"]], [sim_params["rho"], 1.0]], device=cfg.device)
            # s0 = torch.tensor([100.0, 100.0], device=cfg.device)
            
            # model = MultivariateGBM(cfg, mu, sigma, corr)
            # with torch.no_grad(): 
            #     results = model(s0)
            
            # st.session_state.tensor_data = {
            #     "type": "GBM",
            #     "data": results['price'],
            #     "time": np.linspace(0, t_horizon, cfg.n_steps),
            #     "rho": sim_params["rho"]
            # }

            mu = torch.tensor(sim_params["mu"], device=cfg.device)
            sigma = torch.tensor(sim_params["sigma"], device=cfg.device)
            corr = torch.tensor([[1.0, sim_params["rho"]], [sim_params["rho"], 1.0]], device=cfg.device)
            
            model = MultivariateGBM(cfg, mu, sigma, corr)
            s0 = torch.tensor([100.0, 100.0], device=cfg.device)
            with torch.no_grad(): results = model(s0)
            
            st.session_state.tensor_data = {
                "type": "GBM", "data": results['price'], 
                "time": np.linspace(0, t_horizon, cfg.n_steps)
            }

        elif sim_params["type"] == "OU_Simple":
            model = OrnsteinUhlenbeck(
                cfg, 
                theta=sim_params["theta"], 
                mu=sim_params["mu"], 
                sigma=sim_params["sigma"]
            )
            x0 = torch.tensor(0.0, device=cfg.device)
            
            with torch.no_grad(): 
                results = model(x0)
            
            st.session_state.tensor_data = {
                "type": "OU",
                "data": results['spread'],
                "time": np.linspace(0, t_horizon, cfg.n_steps),
                "theta": sim_params["theta"]
            }
        elif sim_params["type"] == "OU":
            model = OrnsteinUhlenbeck(
                cfg, 
                theta=sim_params["theta"], 
                mu_init=sim_params["mu"], 
                sigma_spread=sim_params["sigma"],
                sigma_mean=sim_params["sigma_mean"] # <--- Pass the new param
            )
            x0 = torch.tensor(sim_params["mu"], device=cfg.device) # Start at mu
            
            with torch.no_grad(): results = model(x0)
            
            st.session_state.tensor_data = {
                "type": "OU",
                "data": results['spread'],
                "mean_path": results['theoretical_mean'], # <--- Store the moving target
                "time": np.linspace(0, t_horizon, cfg.n_steps)
            }
        elif sim_params["type"] == "PORTFOLIO":
            # 1. Generate Random Parameters on GPU
            # mu, sigma, corr = generate_random_market_params(
            #     sim_params["n"], 
            #     sim_params["mu_rng"], 
            #     sim_params["vol_rng"], 
            #     sim_params["corr"],
            #     cfg.device
            # )
            
            # # 2. Run Multivariate Simulation
            # model = MultivariateGBM(cfg, mu, sigma, corr)
            
            # # Start all assets at 100.0 for comparison
            # s0 = torch.full((sim_params["n"],), 100.0, device=cfg.device)
            
            # with torch.no_grad(): results = model(s0)
            
            # # 3. Save Data (Including the correlation matrix for visualization)
            # st.session_state.tensor_data = {
            #     "type": "PORTFOLIO",
            #     "data": results['price'],
            #     "corr_matrix": corr,  # Save for heatmap
            #     "time": np.linspace(0, t_horizon, cfg.n_steps)
            # }
            mu, sigma, corr = generate_random_market_params(
                sim_params["n"], sim_params["mu_rng"], sim_params["vol_rng"], 
                sim_params["corr"], cfg.device
            )
            model = MultivariateGBM(cfg, mu, sigma, corr)
            s0 = torch.full((sim_params["n"],), 100.0, device=cfg.device)
            
            with torch.no_grad(): results = model(s0)
            
            st.session_state.tensor_data = {
                "type": "PORTFOLIO", "data": results['price'],
                "corr_matrix": corr,
                "time": np.linspace(0, t_horizon, cfg.n_steps)
            }

        torch.cuda.synchronize()
        dt = time.time() - t0
        st.toast(f"Simulation Complete in {dt:.4f}s", icon="✅")

# Button to Trigger Run
st.sidebar.button("Run Simulation", on_click=run_simulation, type="primary")

# --- Visualization Logic ---
if st.session_state.tensor_data is not None:
    payload = st.session_state.tensor_data
    sim_type = payload.get("type", "GBM")
    data_gpu = payload["data"]
    time_axis = payload["time"]
    
    step_skip = max(1, len(time_axis) // 2000)
    t_plot = time_axis[::step_skip]

    # MODE A: Ornstein-Uhlenbeck
    if sim_type == "OU_Sinmple":
        st.subheader(f"🧲 Mean Reversion Analysis (Theta={payload.get('theta')})")
        
        spread_tensor = data_gpu[:, :, 0] 
        mean_path = torch.mean(spread_tensor, dim=0).cpu().numpy()[::step_skip]
        std_path = torch.std(spread_tensor, dim=0).cpu().numpy()[::step_skip]
        
        upper_band = mean_path + 2 * std_path
        lower_band = mean_path - 2 * std_path

        random_indices = np.random.choice(data_gpu.shape[0], min(10, data_gpu.shape[0]), replace=False)
        random_paths = spread_tensor[random_indices, :].cpu().numpy()[:, ::step_skip]

        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=t_plot, y=upper_band, mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'))
        fig.add_trace(go.Scattergl(x=t_plot, y=lower_band, mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(0, 255, 100, 0.1)', name='2σ Statistical Bound'))
        fig.add_trace(go.Scattergl(x=t_plot, y=mean_path, mode='lines', line=dict(color='white', width=2, dash='dash'), name='Theoretical Mean'))

        for i, path in enumerate(random_paths):
            fig.add_trace(go.Scattergl(x=t_plot, y=path, mode='lines', line=dict(width=1), opacity=0.3, name=f'Path {random_indices[i]}'))

        fig.update_layout(title="Spread Dynamics", height=600, hovermode="x unified")
        st.plotly_chart(fig, width='stretch')
        
        st.info("💡 **Physics Insight:** Bounded variance confirms cointegration.")

    elif sim_type == "OU":
        st.subheader("🧲 Mean Reversion with Dynamic Equilibrium")
        
        spread_tensor = data_gpu[:, :, 0]
        # Get the global mean path (it's the same for all sims, so take index 0)
        # shape: [n_sims, n_steps, 1] -> [n_steps]
        global_mean_trend = payload["mean_path"][0, :, 0].cpu().numpy()[::step_skip]

        # 1. Calculate Stats
        # Note: Standard deviation is now around the MOVING mean, not the absolute mean
        # But for visualization, simple std works to show the "envelope"
        paths_numpy = spread_tensor.cpu().numpy()[:, ::step_skip]
        
        # We calculate the empirical mean of the paths (should track the global_mean_trend)
        empirical_mean = np.mean(paths_numpy, axis=0)
        empirical_std = np.std(paths_numpy, axis=0)
        
        upper_band = empirical_mean + 2 * empirical_std
        lower_band = empirical_mean - 2 * empirical_std

        # 2. Plotting
        fig = go.Figure()

        # The Statistical Envelope (2 Sigma)
        fig.add_trace(go.Scattergl(
            x=t_plot, y=upper_band, mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'
        ))
        fig.add_trace(go.Scattergl(
            x=t_plot, y=lower_band, mode='lines', line=dict(width=0), 
            fill='tonexty', fillcolor='rgba(0, 255, 100, 0.1)', name='2σ Bound'
        ))

        # --- The New Fluctuating Mean ---
        fig.add_trace(go.Scattergl(
            x=t_plot, y=global_mean_trend, 
            mode='lines', 
            line=dict(color='yellow', width=3), # Make it yellow and thick
            name='Dynamic Equilibrium (Moving Target)'
        ))

        # Random Paths
        random_indices = np.random.choice(data_gpu.shape[0], min(10, data_gpu.shape[0]), replace=False)
        for i in random_indices:
            fig.add_trace(go.Scattergl(
                x=t_plot, y=paths_numpy[i],
                mode='lines', line=dict(width=1), opacity=0.3, name=f'Path {i}'
            ))

        fig.update_layout(
            title="Spread Dynamics vs Regime Drift",
            xaxis_title="Time (Years)",
            yaxis_title="Spread Value ($X_t$)",
            height=600,
            hovermode="x unified"
        )
        st.plotly_chart(fig, width='stretch')
        
        st.info(f"""
        **Regime Analysis:** 
        The yellow line represents the **Hidden Equilibrium** ($M_t$). 
        The paths (blue) are elastically pulled towards this yellow line by $\\theta$.
        
        - **If Mean Vol = 0**: The yellow line is flat (Traditional Pairs Trading).
        - **If Mean Vol > 0**: The yellow line wanders. Your RL agent must learn to distinguish between 
          "Noise" (Spread diverging from Mean) and "Regime Shift" (Mean itself moving away).
        """)
    
    
    # ==========================================
    # MODE C: GBM Portfolio (Basket Analysis)
    # ==========================================
    elif sim_type == "PORTFOLIO":
        # data_gpu shape: [Sims, Steps, Assets]
        # We calculate the MEAN path across simulations for every asset to show expected drift
        # Shape: [Steps, Assets]
        asset_paths_mean = torch.mean(data_gpu, dim=0).cpu().numpy()[::step_skip]
        
        # Construct an "Equal Weight Index" path for reference
        # Shape: [Steps]
        market_index = np.mean(asset_paths_mean, axis=1)
        
        tab1, tab2 = st.tabs(["📊 Portfolio Performance", "🔥 Correlation Structure"])
        
        with tab1:
            st.subheader(f"Generated {data_gpu.shape[2]} Assets (Rebased to 100)")
            
            fig = go.Figure()
            
            # 1. Plot Individual Assets (Lightly)
            # Limit to 50 lines max to prevent browser lag if user chose 500 assets
            limit_plot = min(50, asset_paths_mean.shape[1])
            
            for i in range(limit_plot):
                fig.add_trace(go.Scattergl(
                    x=t_plot, y=asset_paths_mean[:, i],
                    mode='lines', line=dict(width=1), opacity=0.3, 
                    name=f'Asset {i}', showlegend=False
                ))
                
            # 2. Plot Market Index (Thick)
            fig.add_trace(go.Scattergl(
                x=t_plot, y=market_index,
                mode='lines', line=dict(color='white', width=3), name='Equal Weighted Index'
            ))
            
            fig.update_layout(
                title="Expected Trajectories (Mean of Monte Carlo Paths)",
                xaxis_title="Time (Years)",
                yaxis_title="Asset Price",
                height=600,
                hovermode="x unified"
            )
            st.plotly_chart(fig, width='stretch')
            
            # Metrics Section
            final_returns = (asset_paths_mean[-1, :] - 100) / 100
            col1, col2, col3 = st.columns(3)
            col1.metric("Best Performer", f"+{np.max(final_returns):.1%}")
            col2.metric("Worst Performer", f"{np.min(final_returns):.1%}")
            col3.metric("Index Return", f"{(market_index[-1]-100)/100:.1%}")

        with tab2:
            st.subheader("Underlying Correlation Matrix")
            
            # Fetch matrix from session state
            corr_matrix_cpu = payload["corr_matrix"].cpu().numpy()
            
            fig_heat = go.Figure(data=go.Heatmap(
                z=corr_matrix_cpu,
                x=[f"A{i}" for i in range(corr_matrix_cpu.shape[0])],
                y=[f"A{i}" for i in range(corr_matrix_cpu.shape[0])],
                colorscale='Viridis',
                zmin=-1, zmax=1
            ))
            
            fig_heat.update_layout(
                title="Cholesky Source Matrix",
                height=600,
                width=600
            )
            st.plotly_chart(fig_heat, width='stretch')
            
            st.info("This matrix defines the system dependency structure. High 'Market Correlation Factor' turns this yellow (high correlation). Low factor turns it purple (independent).")
    
    # MODE B: Multivariate GBM
    else: 
        # NATIVE TABS - No styling arguments
        tab1, tab2, tab3 = st.tabs([
            "📈 Market Dynamics", 
            "⚖️ Pairs Trading", 
            "🔬 Distribution"
        ])
        
        with tab1:
            st.markdown(f"#### Market Dynamics ({freq_select})")
            
            mean_path = torch.mean(data_gpu, dim=0).cpu().numpy()[::step_skip]
            q05_path = torch.quantile(data_gpu, 0.05, dim=0).cpu().numpy()[::step_skip]
            q95_path = torch.quantile(data_gpu, 0.95, dim=0).cpu().numpy()[::step_skip]
            
            random_indices = np.random.choice(data_gpu.shape[0], 5, replace=False)
            random_paths = data_gpu[random_indices, :, :].cpu().numpy()[:, ::step_skip, :]
            
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Asset A", "Asset B"))
            
            for asset_idx, col in enumerate([1, 2]):
                fig.add_trace(go.Scattergl(x=t_plot, y=q95_path[:, asset_idx], mode='lines', line=dict(width=0), showlegend=False), row=1, col=col)
                fig.add_trace(go.Scattergl(x=t_plot, y=q05_path[:, asset_idx], mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(0,100,255,0.1)', name='90% CI'), row=1, col=col)
                fig.add_trace(go.Scattergl(x=t_plot, y=mean_path[:, asset_idx], mode='lines', line=dict(color='white', width=2, dash='dash'), name='Mean'), row=1, col=col)
                
                for i in range(5):
                    fig.add_trace(go.Scattergl(
                        x=t_plot, y=random_paths[i, :, asset_idx],
                        mode='lines', line=dict(width=1), opacity=0.5, name=f'Sim {random_indices[i]}'
                    ), row=1, col=col)

            fig.update_layout(height=500, margin=dict(l=20, r=20, t=40, b=20), hovermode="x unified")
            st.plotly_chart(fig, width='stretch')

        with tab2:
            st.markdown("#### Pairs Trading: Divergence Analysis")
            
            asset_a = data_gpu[:, :, 0]
            asset_b = data_gpu[:, :, 1]
            spread_ratio = asset_a / asset_b
            
            spread_mean = torch.mean(spread_ratio, dim=0).cpu().numpy()[::step_skip]
            spread_std = torch.std(spread_ratio, dim=0).cpu().numpy()[::step_skip]
            
            fig_spread = go.Figure()
            fig_spread.add_trace(go.Scattergl(x=t_plot, y=spread_mean, mode='lines', name='Mean Ratio (A/B)'))
            fig_spread.add_trace(go.Scattergl(x=t_plot, y=spread_mean + 2*spread_std, mode='lines', line=dict(width=0), showlegend=False))
            fig_spread.add_trace(go.Scattergl(x=t_plot, y=spread_mean - 2*spread_std, mode='lines', fill='tonexty', fillcolor='rgba(255, 165, 0, 0.1)', name='Variance Cone (2σ)'))

            fig_spread.update_layout(title=f"Correlation Stability (ρ={payload.get('rho', 'N/A')})", yaxis_title="Price Ratio (A/B)")
            st.plotly_chart(fig_spread, width='stretch')
            
            st.warning("⚠️ **Physics Note:** In GBM, the Variance Cone expands forever.")

        with tab3:
            st.markdown("#### Statistical Validation")
            final_prices = data_gpu[:, -1, :].cpu().numpy()
            
            fig_dist = make_subplots(rows=1, cols=2)
            fig_dist.add_trace(go.Histogram(x=final_prices[:, 0], name='Asset A', nbinsx=50, opacity=0.7), row=1, col=1)
            fig_dist.add_trace(go.Histogram(x=final_prices[:, 1], name='Asset B', nbinsx=50, opacity=0.7), row=1, col=2)
            
            st.plotly_chart(fig_dist, width='stretch')

else:
    st.info("👈 Configure parameters in the sidebar and click 'Run Simulation' to start the Alpha Factory.")