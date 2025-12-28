<div align="center">
  <img src="../images/QuantSimLab_logo.ico" alt="QuantSimLab Logo" width="128"/>
</div>

# QuantSimLab Documentation

This directory contains technical documentation for the QuantSimLab project.

## Documents

### [GPU-Accelerated Stochastic Environment Generator](GPU-Accelerated%20Stochastic%20Environment%20Generator.md)
**Project Introduction** - Operational guide and technical retrospective covering:
- Project vision and theoretical foundations (GBM, OU processes, factor models)
- Architectural design and system logic flow
- Engineering challenges and solutions (VRAM management, hardware selection, I/O optimization)
- Dashboard user guide with detailed parameter explanations
- Workflow for strategy development

**Recommended for**: New users, practitioners implementing simulations, engineers understanding system architecture

### [QuantSimLab Mathematical Frameworks](QuantSimLab%20Mathematical%20Frameworks.md)
**Theoretical Deep Dive** - Comprehensive mathematical analysis covering:
- Signal-to-Noise paradox in stochastic differential equations
- Stationarity and mean reversion physics (OU processes, first passage times)
- Multivariate dependency and Graph Neural Network considerations
- Regime switching and equilibrium drift modeling
- Architectural recommendations for bridging the Sim-to-Real gap

**Recommended for**: Researchers, PhD students, quantitative strategists seeking mathematical rigor

## Reading Roadmap

### For Practitioners
1. Start with the **Milestone 1 Report** to understand system capabilities
2. Review the **User Guide** section for dashboard usage
3. Reference the **Engineering Challenges** table for troubleshooting

### For Researchers
1. Begin with the **Theoretical Deep Dive** for mathematical foundations
2. Study the **Signal-to-Noise Analysis** (Section 2) to understand simulation validity
3. Review **Regime Switching** (Section 5) for advanced modeling techniques

### For Developers
1. Consult the **Architectural Design** in Milestone 1 Report
2. Review **Implementation Strategy** (Section 6.2) in the Deep Dive
3. Study the **Engineering Challenges** table for performance optimization insights

## Mathematical Notation

Both documents use standard mathematical notation:
- $\mu$: Drift coefficient (expected return)
- $\sigma$: Volatility (diffusion coefficient)
- $\theta$: Mean reversion speed
- $\rho$: Correlation coefficient
- $W_t$: Wiener process (Brownian motion)
- $S_t$: Asset price at time $t$
- $X_t$: Spread or state variable

## Citation

If referencing these documents in academic work, please cite the main project (see main [README.md](../README.md)).

## Contributing

Found an error or have suggestions for documentation improvements? Please open an issue or submit a pull request following our [Contributing Guidelines](../CONTRIBUTING.md).
