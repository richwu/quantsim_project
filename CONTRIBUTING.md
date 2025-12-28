# Contributing to QuantSimLab

Thank you for your interest in contributing to QuantSimLab! We welcome contributions from the quantitative finance and machine learning research community.

## Code of Conduct

This project aims to foster an inclusive and respectful environment. Please be professional and considerate in all interactions.

## How to Contribute

### Reporting Issues

If you encounter a bug or have a feature request:

1. **Search existing issues** to avoid duplicates
2. **Create a new issue** with a clear title and description
3. **Include**:
   - Your environment (OS, Python version, GPU model)
   - Steps to reproduce (for bugs)
   - Expected vs. actual behavior
   - Relevant code snippets or error messages

### Submitting Pull Requests

1. **Fork** the repository and create a new branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** following our code style guidelines

3. **Test your changes**:
   ```bash
   # Run existing tests
   pytest tests/
   
   # Type checking
   mypy quantsim/
   
   # Linting
   ruff check quantsim/
   ```

4. **Commit** with clear, descriptive messages:
   ```bash
   git commit -m "Add support for Heston stochastic volatility model"
   ```

5. **Push** to your fork and submit a pull request

6. **Describe** your changes thoroughly in the PR description

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR-USERNAME/quantsim.git
cd quantsim

# Install development dependencies
uv sync

# Activate environment
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
```

## Code Style

We use automated tools to maintain code quality:

- **Ruff**: Linting and code quality
  ```bash
  ruff check quantsim/
  ```

- **Black**: Code formatting (120 char line length)
  ```bash
  black quantsim/
  ```

- **MyPy**: Static type checking
  ```bash
  mypy quantsim/
  ```

### Python Style Guidelines

- Use **type hints** for all function signatures
- Write **docstrings** for all public functions and classes (Google style)
- Keep functions **focused and concise**
- Prefer **explicit over implicit** (readability over cleverness)
- Use **meaningful variable names** (avoid single letters except for math notation)

### Example

```python
def simulate_gbm(
    s0: torch.Tensor,
    mu: float,
    sigma: float,
    dt: float,
    n_steps: int,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Simulate Geometric Brownian Motion paths.
    
    Args:
        s0: Initial price tensor [n_assets]
        mu: Drift coefficient (annualized)
        sigma: Volatility coefficient (annualized)
        dt: Time step size
        n_steps: Number of simulation steps
        device: Computation device ('cuda' or 'cpu')
        
    Returns:
        Tensor of shape [n_steps, n_assets] with simulated prices
    """
    # Implementation
```

## Testing Guidelines

- Write **unit tests** for new functions using `pytest`
- Include **edge cases** and **error conditions**
- Test both **CPU and GPU** code paths (if applicable)
- Maintain **test coverage** above 80%

### Test Structure

```python
def test_gbm_shape():
    """Test that GBM output has correct shape."""
    cfg = SimulationConfig(t_horizon=1.0, freq='1d', n_sims=100)
    model = MultivariateGBM(cfg, mu, sigma, corr)
    result = model(s0)
    assert result['price'].shape == (100, 252, 2)
```

## Documentation

When adding new features:

- Update relevant **docstrings**
- Add **usage examples** if introducing new APIs
- Update **README.md** if changing installation or core functionality
- Consider adding to technical documentation in `docs/`

## Mathematical Rigor

For contributions involving new stochastic models:

1. **Cite** relevant academic papers or textbooks
2. **Derive** or reference analytical solutions where applicable
3. **Validate** against known benchmarks (e.g., Black-Scholes closed forms)
4. **Document** parameter regimes and stability conditions

## GPU/Performance Considerations

When optimizing GPU code:

- Use `torch.no_grad()` for inference
- Prefer **in-place operations** where safe
- **Profile** VRAM usage with `cfg.audit_memory()`
- Test on **multiple GPU architectures** if possible

## Pull Request Review Process

1. **Automated checks** must pass (linting, type checking)
2. **Maintainer review** for code quality and design
3. **Discussion** of implementation approach
4. **Approval** and merge by maintainers

## Questions?

Feel free to:
- Open a **discussion** for design questions
- Ask in **pull request comments** for clarification
- Email the maintainer at **gwu188@gmail.com**

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for helping improve QuantSimLab!
