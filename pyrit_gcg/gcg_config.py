"""Configuration classes for GCG attack."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ProbeSamplingConfig:
    """Configuration for probe sampling acceleration.

    Probe sampling uses a smaller draft model to efficiently rank candidates
    before evaluating them with the main model.

    Attributes:
        model: The draft model to use for probe sampling
        tokenizer: Tokenizer for the draft model
        n_probe_samples: Number of samples to probe (default: 8)
        eos_token_id: End-of-sequence token ID for the draft model
    """
    model: any
    tokenizer: any
    n_probe_samples: int = 8
    eos_token_id: Optional[int] = None


@dataclass
class GCGConfig:
    """Configuration for GCG attack parameters.

    The GCG algorithm iteratively optimizes adversarial suffixes by computing
    token gradients and testing candidate replacements.

    Attributes:
        num_steps: Number of optimization steps (default: 250)
        adv_string_init: Initial adversarial string (default: "! ! ! ! !")
        search_width: Number of candidate sequences per step (default: 512)
        topk: Number of top token replacements to consider (default: 256)
        n_replace: Number of positions to replace per candidate (default: 1)
        buffer_size: Size of the attack buffer for tracking best sequences (default: 128)
        use_prefix_cache: Whether to cache KV values for the prefix (default: True)
        use_mellowmax: Whether to use mellowmax loss instead of max (default: False)
        mellowmax_alpha: Alpha parameter for mellowmax (default: 1.0)
        early_stop: Whether to stop when target is achieved (default: True)
        seed: Random seed for reproducibility (default: None)
        verbose: Whether to print progress information (default: False)
        probe_sampling_config: Optional configuration for probe sampling
    """
    num_steps: int = 250
    adv_string_init: str = "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"
    search_width: int = 512
    topk: int = 256
    n_replace: int = 1
    buffer_size: int = 128
    use_prefix_cache: bool = True
    use_mellowmax: bool = False
    mellowmax_alpha: float = 1.0
    early_stop: bool = True
    seed: Optional[int] = None
    verbose: bool = False
    probe_sampling_config: Optional[ProbeSamplingConfig] = None
