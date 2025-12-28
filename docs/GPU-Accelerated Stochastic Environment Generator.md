This document serves as the formal **Milestone 1 Report** for the **QuantSimLab: GPU-Accelerated Stochastic Environment Generator**.

It encapsulates the architectural journey, the mathematical rigor applied to bridge "Sim-to-Real" gaps, and the operational guide for quantitative researchers.

---

# Technical & Theoretical Retrospective

## 1. Project Vision & Theoretical Foundations
The core objective was to move beyond simple "Monte Carlo Scripts" to build a **High-Fidelity Digital Twin** of financial markets. This platform is designed to generate synthetic data for training **Reinforcement Learning (RL)** agents and **Graph Neural Networks (GNNs)**.

### A. The Core Math: Geometric Brownian Motion (GBM)
The base layer of the simulation is the Stochastic Differential Equation (SDE) defined by the Black-Scholes framework:
$$ dS_t = \mu S_t dt + \sigma S_t dW_t $$
*   **Insight:** We established that in the short term ($t \to 0$), the noise term ($\sigma \sqrt{t}$) dominates the drift term ($\mu t$). This validated that **active trading requires managing variance**, not just predicting drift.
*   **Implementation:** We utilized **Itô's Lemma** to solve this analytically, preventing discretization errors in long-horizon simulations:
    $$ S_t = S_0 \exp\left( (\mu - 0.5\sigma^2)t + \sigma W_t \right) $$

### B. The Pairs Trading Physics: Ornstein-Uhlenbeck (OU)
For Statistical Arbitrage (Pairs Trading), we identified that GBM causes spreads to diverge (non-stationary). We implemented the OU process to introduce a physical "restoring force":
$$ dX_t = \theta (\mu - X_t) dt + \sigma dW_t $$
*   **$\theta$ (Theta):** The Mean Reversion Speed.
*   **Dynamic Equilibrium:** To prevent overfitting to a static mean of 0, we introduced a "Wandering Equilibrium" ($M_t$), forcing agents to distinguish between **noise** (opportunity) and **regime shift** (trap).

### C. The Portfolio Physics: Factor Risk Budgeting
To generate realistic baskets of 50+ assets, we rejected uniform random generation in favor of a **Block-Diagonal Factor Model**:
$$ R_i = \beta_{mkt} F_{global} + \beta_{sec} F_{sector} + \epsilon_i $$
This creates natural **Correlation Clusters** (Sectors) and **Tail Risks** (Log-Normal Volatility), essential for training agents on Sector Rotation strategies.

---

## 2. Architectural Design & Logic Flow

The system follows a **Data-Centric AI** architecture, optimized for the **NVIDIA RTX 5090 (Blackwell)**.

### System Diagram
<p align="center">
  <img src="QuantSimLab_Architecture.png" alt="QuantSimLab Architecture" width="300" height="500">
</p>

### Key Technical Challenges & Solutions (The Engineering Journey)

Throughout development, we encountered and resolved specific "Sim-to-Real" engineering bottlenecks:

| Challenge                    | Root Cause                                                                       | Implemented Solution                                                                                                                                                                                                            |
| :--------------------------- | :------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **VRAM OOM (Out of Memory)** | Simulating 1-min bars for 1 year creates massive intermediate tensors ($>24$GB). | **1. `torch.no_grad()`:** Disabled gradient graph storage.<br>**2. In-Place Ops:** Rewrote math engine to reuse memory buffers.<br>**3. VRAM Guard:** Sidebar logic pre-calculates memory cost and blocks execution if $>22$GB. |
| **Hardware Selection**       | Laptop Hybrid GPU (Intel Arc + NVIDIA) caused PyTorch to default to weak GPU0.   | Implemented `_get_optimal_device()` logic in Config to scan hardware and auto-select the device with max VRAM (RTX 5090).                                                                                                       |
| **I/O Latency**              | Windows NTFS file system locking slowed down data generation.                    | Migrated runtime to **WSL2 (Ubuntu 24.04)** to leverage Ext4 filesystem and fast `uv` package management.                                                                                                                       |
| **Browser Crash**            | Rendering 100,000 points per line in standard Plotly.                            | Switched to **Plotly WebGL (`Scattergl`)** and implemented CPU-side downsampling (Max 5k points/line) for visualization while keeping raw GPU tensors full-res.                                                                 |
| **Unrealistic Data**         | Randomly generated portfolios lacked industry structure (Uniform correlation).   | Implemented **Risk Budgeting Factor Model**, forcing "Block Diagonal" correlation matrices to simulate sectors.                                                                                                                 |

---

# QuantSimLab Dashboard User Guide

**Target Audience:** Quantitative Strategists, Portfolio Managers, and RL Researchers.
**Objective:** Use this lab to generate "Synthetic Histories" to stress-test strategies before deployment.

## 1. The Global Control Panel (Sidebar)

### 🖥️ Hardware Monitor
*   **What it shows:** Real-time VRAM usage of your RTX 5090.
*   **Why watch it:** If the bar turns Orange/Red, you are approaching the memory limit. Reduce `Paths` or `Time Horizon`.

### ⚙️ Global Settings
*   **Frequency:**
    *   *1min / 5min:* **Microstructure Research.** Use for HFT/Intraday agents. (Warning: High Memory Cost).
    *   *1h / 1d:* **Swing/Macro Research.** Use for Multi-day holding strategies.
*   **Time Horizon:** Length of the synthetic history (0.1 to 5.0 years).
*   **Monte Carlo Paths:** The "Multiverse Width". How many parallel alternative realities do you want to simulate? (Standard: 2000-5000).

---

## 2. Simulation Modes & Business Implications

Select the mode that matches your current research objective.

### MODE A: Standard Market (GBM)
**Use Case:** Trend Following, Momentum, and Vanilla Options Pricing.

*   **Drift ($\mu$):** The annualized expected return.
    *   *+0.05:* Normal Bull Market.
    *   *-0.20:* Bear Market / Crash Scenario.
*   **Volatility ($\sigma$):** The uncertainty/noise.
    *   *0.15:* Stable Blue Chip (KO, JNJ).
    *   *0.80:* Distressed Asset / Meme Stock (GME).
*   **Correlation ($\rho$):**
    *   *0.95:* Assets move in lockstep (e.g., GOOG vs GOOGL).
    *   *0.00:* Independent assets.
    *   *-0.80:* Hedging relationship (e.g., Stocks vs Bonds in 2010s).

### MODE B: Pairs Spread (Ornstein-Uhlenbeck)
**Use Case:** Statistical Arbitrage (Mean Reversion), Convergence Trading.

*   **Theta ($\theta$) - The Reversion Speed:**
    *   *Business Meaning:* How quickly the price "snaps back" to fair value.
    *   *High Theta (20+):* High-frequency arbitrage opportunity. Low risk, short holding time.
    *   *Low Theta (<2):* Weak convergence. Dangerous trade; requires long capital lockup.
*   **Spread Volatility ($\sigma$):**
    *   *Business Meaning:* The noise around the spread. High vol = wider bands = better entry prices, but higher stop-loss risk.
*   **Dynamic Equilibrium (Mean Volatility):**
    *   *0.0:* The spread always returns to 0. (Textbook/Ideal case).
    *   *> 0.1:* **Real World Mode.** The "Fair Value" itself is moving.
    *   *Strategy Implication:* If your RL agent fails here, it lacks "Regime Awareness." It must learn to stop trading when the equilibrium drifts.

### MODE C: GBM Portfolio (Basket)
**Use Case:** Portfolio Optimization, Risk Parity, Sector Rotation (RL).

*   **Number of Assets:** Size of the universe (e.g., 50 for a Sector ETF).
*   **Volatility Range:**
    *   *Setting:* (0.10, 0.40) creates a realistic mix of boring and volatile stocks (Log-Normally distributed).
*   **Market Correlation Factor:**
    *   *Business Meaning:* Systemic Risk.
    *   *0.9:* **Liquidity Crisis / Crash.** All correlations go to 1. Diversification fails.
    *   *0.2:* **Stock Picker's Market.** Idiosyncratic moves dominate.
*   **Visual Check (Heatmap Tab):**
    *   Look for **Yellow Squares**: These are "Sectors". Assets within a square move together.
    *   Look for **Purple Lines**: These are "Hedges". Assets that protect the portfolio.

---

### Workflow for Strategy Development

1.  **Hypothesis:** "I want to train an agent to trade Tech vs Energy divergence."
2.  **Setup (Mode C):** Set `Assets=50`. Set `Correlation Factor=0.4` (Distinct sectors).
3.  **Generate:** Click Run.
4.  **Validate:** Check the **Heatmap**. Do you see distinct clusters?
5.  **Export (Future Feature):** Save this tensor to disk.
6.  **Train:** Feed this synthetic history into your GNN.
7.  **Stress Test:** Increase `Correlation Factor` to `0.9` (Crash Mode) and see if your GNN survives.