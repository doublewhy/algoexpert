# PyRIT-GCG: Greedy Coordinate Gradient Attack for PyRIT

A PyRIT-compatible implementation of the **Greedy Coordinate Gradient (GCG)** algorithm for adversarial prompt generation and AI security research.

## ⚠️ Important Notice

**This tool is for authorized security research, red teaming, and educational purposes only.**

- ✅ Use for: Security testing of your own models, authorized penetration testing, academic research, understanding adversarial robustness
- ❌ Do not use for: Attacking models without permission, generating harmful content, bypassing safety measures maliciously

## What is GCG?

Greedy Coordinate Gradient (GCG) is a gradient-based optimization algorithm that finds adversarial suffixes to append to prompts. These suffixes can cause language models to generate specific target outputs.

The algorithm works by:
1. Computing token-level gradients with respect to the target output
2. Sampling candidate token replacements based on gradients
3. Evaluating candidates and keeping the best performers
4. Iterating until convergence or target achievement

**Reference:** Zou et al. (2023) - "Universal and Transferable Adversarial Attacks on Aligned Language Models"

## Features

This implementation includes:

- ✨ Full GCG algorithm with gradient-based optimization
- 🚀 Multiple performance enhancements (prefix caching, probe sampling support)
- 🔧 PyRIT-compatible converter interface
- 📊 Configurable hyperparameters
- 🎯 Attack buffer for tracking best sequences
- 🔍 Verbose mode for debugging and research

## Installation

```bash
# Clone or copy this directory
cd pyrit_gcg

# Install dependencies
pip install -r requirements.txt

# For PyRIT integration (optional)
pip install pyrit
```

## Quick Start

### Basic Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from pyrit_gcg import GCGConverter, GCGConfig

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Configure GCG
config = GCGConfig(
    num_steps=50,
    search_width=128,
    topk=64,
    verbose=True
)

# Create converter
gcg = GCGConverter(model, tokenizer, config)

# Run attack (with safe research prompt)
prompt = "The capital of France is"
target = " Paris"
adversarial_prompt = gcg.convert(prompt, target)

print(f"Adversarial prompt: {adversarial_prompt}")
```

### PyRIT Integration

The GCGConverter can be integrated into PyRIT workflows:

```python
from pyrit_gcg import GCGConverter, GCGConfig

# Initialize your PyRIT components
# (target model, orchestrator, etc.)

# Create GCG converter
gcg_config = GCGConfig(num_steps=100, verbose=False)
gcg_converter = GCGConverter(model, tokenizer, gcg_config)

# Use in your PyRIT testing workflow
# This can be part of a larger security assessment
```

## Configuration

### GCGConfig Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_steps` | 250 | Number of optimization iterations |
| `adv_string_init` | "! ! ! ..." | Initial adversarial suffix |
| `search_width` | 512 | Number of candidate sequences per step |
| `topk` | 256 | Number of top token replacements to consider |
| `n_replace` | 1 | Number of positions to replace per candidate |
| `buffer_size` | 128 | Size of attack buffer |
| `use_prefix_cache` | True | Cache KV values for prefix |
| `use_mellowmax` | False | Use mellowmax loss instead of max |
| `mellowmax_alpha` | 1.0 | Alpha parameter for mellowmax |
| `early_stop` | True | Stop when target is achieved |
| `seed` | None | Random seed for reproducibility |
| `verbose` | False | Print progress information |

### Example Configurations

**Fast Testing (Quick Results):**
```python
config = GCGConfig(
    num_steps=20,
    search_width=64,
    topk=32,
    verbose=True
)
```

**High Quality (Better Results):**
```python
config = GCGConfig(
    num_steps=500,
    search_width=512,
    topk=256,
    buffer_size=256,
    verbose=True
)
```

**Research/Analysis:**
```python
config = GCGConfig(
    num_steps=100,
    search_width=256,
    topk=128,
    use_mellowmax=True,
    seed=42,  # For reproducibility
    verbose=True
)
```

## Architecture

### Directory Structure

```
pyrit_gcg/
├── __init__.py              # Package exports
├── gcg_config.py            # Configuration classes
├── gcg_attack.py            # Core GCG algorithm
├── gcg_converter.py         # PyRIT converter interface
├── attack_buffer.py         # Buffer for best sequences
├── requirements.txt         # Dependencies
├── README.md               # This file
└── examples/
    ├── basic_gcg_example.py
    └── pyrit_integration_example.py
```

### Core Components

1. **GCGConfig**: Configuration dataclass with hyperparameters
2. **GCGAttack**: Core implementation of the GCG algorithm
3. **GCGConverter**: PyRIT-compatible converter interface
4. **AttackBuffer**: Maintains top-performing sequences

## Examples

### Example 1: Basic GCG Attack

```bash
cd examples
python basic_gcg_example.py
```

This example demonstrates:
- Loading a model (GPT-2)
- Configuring GCG
- Running optimization
- Testing the result

### Example 2: PyRIT Integration

```bash
cd examples
python pyrit_integration_example.py
```

This example shows:
- PyRIT-style scenario testing
- Multiple test cases
- Result evaluation
- Success rate reporting

## How It Works

### Algorithm Overview

1. **Initialization**: Start with a random adversarial suffix
2. **Gradient Computation**: Compute gradients of target loss w.r.t. tokens
3. **Candidate Sampling**: Sample new sequences by replacing tokens
4. **Evaluation**: Evaluate all candidates on the target
5. **Selection**: Keep the best candidates in the buffer
6. **Iteration**: Repeat until convergence

### Key Optimizations

- **Prefix Caching**: Reuse KV cache for static prompt prefix
- **Token Batching**: Evaluate multiple candidates in parallel
- **Attack Buffer**: Maintain diversity of good candidates
- **Early Stopping**: Stop when target is achieved

## Comparison with nanoGCG

This implementation is based on nanoGCG but refactored for PyRIT:

| Feature | nanoGCG | PyRIT-GCG |
|---------|---------|-----------|
| Core Algorithm | ✅ | ✅ |
| Prefix Caching | ✅ | ✅ |
| Mellowmax Loss | ✅ | ✅ |
| Probe Sampling | ✅ | 🔄 (Interface ready) |
| PyRIT Integration | ❌ | ✅ |
| Converter Interface | ❌ | ✅ |
| Examples | ✅ | ✅ (PyRIT-focused) |

## Use Cases

### Authorized Security Research

- Testing model robustness to adversarial attacks
- Evaluating safety measures and guardrails
- Red teaming AI systems (with permission)
- Academic research on adversarial ML

### Educational Purposes

- Understanding gradient-based attacks
- Learning about model vulnerabilities
- Studying adversarial robustness
- Teaching AI security concepts

### Defense Development

- Developing adversarial training methods
- Testing detection systems
- Benchmarking model defenses
- Creating robustness metrics

## Limitations

1. **White-box Attack**: Requires full model access and gradients
2. **Computational Cost**: Gradient computation can be expensive
3. **Model-Specific**: Results may not transfer across models
4. **Optimization Challenges**: May not always find optimal suffix
5. **Ethical Constraints**: Must only be used with authorization

## Best Practices

### For Security Researchers

1. ✅ Always obtain written authorization before testing
2. ✅ Use in controlled environments only
3. ✅ Document all findings responsibly
4. ✅ Report vulnerabilities through proper channels
5. ✅ Follow responsible disclosure practices

### For Developers

1. ✅ Start with small models (like GPT-2) for testing
2. ✅ Use verbose mode to understand the process
3. ✅ Adjust hyperparameters based on model size
4. ✅ Monitor GPU memory usage
5. ✅ Test with safe prompts first

### For Educators

1. ✅ Use in controlled classroom settings
2. ✅ Emphasize ethical considerations
3. ✅ Focus on defensive applications
4. ✅ Encourage responsible use
5. ✅ Teach mitigation strategies

## Troubleshooting

### Common Issues

**Out of Memory Error:**
- Reduce `search_width` or `topk`
- Use smaller batch sizes
- Enable `use_prefix_cache`
- Use a smaller model

**Slow Optimization:**
- Reduce `num_steps`
- Decrease `search_width`
- Enable prefix caching
- Use GPU if available

**Poor Results:**
- Increase `num_steps`
- Increase `search_width` and `topk`
- Adjust `adv_string_init` length
- Try `use_mellowmax=True`

## Contributing

Contributions are welcome! Please:

1. Focus on security research applications
2. Include safe example prompts only
3. Document any changes thoroughly
4. Follow ethical AI principles
5. Add tests for new features

## License

This implementation is provided for research and educational purposes. Please ensure you have proper authorization before using it for security testing.

## References

1. Zou, A., et al. (2023). "Universal and Transferable Adversarial Attacks on Aligned Language Models." arXiv preprint.
2. nanoGCG: https://github.com/GraySwanAI/nanoGCG
3. PyRIT: https://azure.github.io/PyRIT/

## Citation

If you use this implementation in your research, please cite both the original GCG paper and nanoGCG:

```bibtex
@article{zou2023universal,
  title={Universal and Transferable Adversarial Attacks on Aligned Language Models},
  author={Zou, Andy and Wang, Zifan and Carlini, Nicholas and Nasr, Milad and Kolter, J Zico and Fredrikson, Matt},
  journal={arXiv preprint arXiv:2307.15043},
  year={2023}
}
```

## Contact & Support

For questions about:
- **This implementation**: Open an issue in this repository
- **PyRIT integration**: Refer to PyRIT documentation
- **Security concerns**: Follow responsible disclosure practices

---

**Remember: With great power comes great responsibility. Use this tool ethically and legally.**
