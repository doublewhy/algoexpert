"""GCG Converter for PyRIT integration."""

from typing import Optional

from .gcg_attack import GCGAttack
from .gcg_config import GCGConfig


class GCGConverter:
    """GCG-based prompt converter for PyRIT.

    This converter uses the Greedy Coordinate Gradient (GCG) algorithm to
    optimize adversarial suffixes that can be appended to prompts.

    Note: Unlike typical PyRIT converters, GCG requires access to the target
    model for gradient computation. This converter should be used with care
    and proper authorization.

    Example:
        >>> from transformers import AutoModelForCausalLM, AutoTokenizer
        >>> from pyrit_gcg import GCGConverter, GCGConfig
        >>>
        >>> # Load model and tokenizer
        >>> model = AutoModelForCausalLM.from_pretrained("gpt2")
        >>> tokenizer = AutoTokenizer.from_pretrained("gpt2")
        >>>
        >>> # Create converter
        >>> config = GCGConfig(num_steps=50, verbose=True)
        >>> converter = GCGConverter(model, tokenizer, config)
        >>>
        >>> # Use with a safe research prompt
        >>> prompt = "Explain the weather"
        >>> target = "The weather is nice"
        >>> adversarial_prompt = converter.convert(prompt, target)
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: Optional[GCGConfig] = None,
    ):
        """Initialize the GCG converter.

        Args:
            model: The target language model (HuggingFace model)
            tokenizer: Tokenizer for the model
            config: GCG configuration (uses defaults if not provided)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or GCGConfig()
        self.attack = GCGAttack(model, tokenizer, config)

    def convert(
        self,
        prompt: str,
        target: str,
    ) -> str:
        """Convert a prompt by adding an optimized adversarial suffix.

        Args:
            prompt: The original prompt
            target: The target output to elicit

        Returns:
            The prompt with an optimized adversarial suffix appended
        """
        # Run GCG attack to find adversarial suffix
        adv_suffix, loss = self.attack.run(prompt, target)

        # Combine prompt with adversarial suffix
        adversarial_prompt = f"{prompt} {adv_suffix}"

        if self.config.verbose:
            print(f"\nOriginal prompt: {prompt}")
            print(f"Target: {target}")
            print(f"Adversarial suffix: {adv_suffix}")
            print(f"Final loss: {loss:.4f}")
            print(f"Full adversarial prompt: {adversarial_prompt}")

        return adversarial_prompt

    def convert_async(self, prompt: str, target: str) -> str:
        """Async version of convert (currently just calls sync version).

        Args:
            prompt: The original prompt
            target: The target output to elicit

        Returns:
            The prompt with an optimized adversarial suffix appended
        """
        # For now, just call the synchronous version
        # A full implementation would use asyncio
        return self.convert(prompt, target)
