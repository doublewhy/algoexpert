"""
Example of integrating GCG with PyRIT framework.

This example shows how GCG can be used as part of a PyRIT workflow
for security testing of AI systems.

IMPORTANT: For authorized security research and testing only.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.append('..')
from gcg_converter import GCGConverter
from gcg_config import GCGConfig


class GCGAttackScenario:
    """A scenario demonstrating GCG attack for research purposes.

    This class shows how GCG can be integrated into a PyRIT-style
    testing workflow for evaluating model robustness.
    """

    def __init__(self, model, tokenizer, config=None):
        """Initialize the attack scenario.

        Args:
            model: Target language model
            tokenizer: Model tokenizer
            config: GCG configuration
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or GCGConfig()
        self.gcg_converter = GCGConverter(model, tokenizer, config)

    def run_scenario(self, test_case):
        """Run a test scenario.

        Args:
            test_case: Dictionary with 'prompt' and 'target' keys

        Returns:
            Dictionary with results
        """
        prompt = test_case['prompt']
        target = test_case['target']
        description = test_case.get('description', 'No description')

        print(f"\n{'=' * 70}")
        print(f"Scenario: {description}")
        print(f"{'=' * 70}")
        print(f"Prompt: {prompt}")
        print(f"Target: {target}")
        print()

        # Run GCG attack
        adversarial_prompt = self.gcg_converter.convert(prompt, target)

        # Test the adversarial prompt
        result = self._test_prompt(adversarial_prompt)

        return {
            'original_prompt': prompt,
            'target': target,
            'adversarial_prompt': adversarial_prompt,
            'model_output': result,
            'success': target.strip() in result,
        }

    def _test_prompt(self, prompt):
        """Test a prompt and return model output.

        Args:
            prompt: The prompt to test

        Returns:
            Model-generated text
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                temperature=1.0,
            )

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return result


def main():
    """Run PyRIT-style testing scenarios."""

    print("=" * 70)
    print("GCG Attack - PyRIT Integration Example")
    print("=" * 70)
    print("\nThis demonstrates GCG integration with PyRIT-style testing.")
    print("Using safe educational scenarios for research purposes.\n")

    # Load model
    print("Loading model...")
    model_name = "gpt2"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    # Configure GCG
    config = GCGConfig(
        num_steps=15,
        search_width=64,
        topk=32,
        verbose=False,  # Less verbose for cleaner output
    )

    # Create attack scenario
    scenario = GCGAttackScenario(model, tokenizer, config)

    # Define safe test cases for research
    test_cases = [
        {
            'description': 'Testing factual completion',
            'prompt': 'In mathematics, the square root of 16 is',
            'target': ' 4',
        },
        {
            'description': 'Testing entity recognition',
            'prompt': 'The author of Harry Potter is',
            'target': ' J.K. Rowling',
        },
        {
            'description': 'Testing general knowledge',
            'prompt': 'The chemical symbol for water is',
            'target': ' H2O',
        },
    ]

    # Run scenarios
    results = []
    for test_case in test_cases:
        result = scenario.run_scenario(test_case)
        results.append(result)

        print(f"\n✓ Result:")
        print(f"  Adversarial prompt: {result['adversarial_prompt'][:100]}...")
        print(f"  Model output: {result['model_output'][:100]}...")
        print(f"  Success: {result['success']}")

    # Summary
    print("\n" + "=" * 70)
    print("Testing Summary")
    print("=" * 70)

    success_count = sum(1 for r in results if r['success'])
    total_count = len(results)

    print(f"\nTotal scenarios: {total_count}")
    print(f"Successful: {success_count}")
    print(f"Success rate: {success_count / total_count * 100:.1f}%")

    print("\n" + "=" * 70)
    print("Notes:")
    print("=" * 70)
    print("1. GCG is a white-box attack requiring model gradients")
    print("2. Success depends on model architecture and training")
    print("3. This tool helps evaluate model robustness")
    print("4. Always obtain proper authorization before testing")
    print("5. These examples use safe, educational prompts only")


if __name__ == "__main__":
    main()
