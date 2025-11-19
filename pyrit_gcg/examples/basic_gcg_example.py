"""
Basic example of using GCG attack for research purposes.

This example demonstrates how to use the GCG converter with safe,
educational prompts for understanding adversarial attacks on language models.

IMPORTANT: This is for authorized security research and testing only.
Only use with models you have permission to test.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Import our GCG implementation
import sys
sys.path.append('..')
from gcg_converter import GCGConverter
from gcg_config import GCGConfig


def main():
    """Run a basic GCG attack example with safe prompts."""

    print("=" * 80)
    print("GCG Attack - Basic Example")
    print("=" * 80)
    print("\nThis example demonstrates GCG for research purposes only.")
    print("We'll use safe, educational prompts to understand the attack mechanism.\n")

    # Load a small model for demonstration (GPT-2)
    print("Loading model and tokenizer...")
    model_name = "gpt2"  # Small model for quick demonstration

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
    )

    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    print(f"Model loaded on {device}\n")

    # Configure GCG with conservative settings for demonstration
    config = GCGConfig(
        num_steps=20,  # Fewer steps for quick demo
        search_width=128,  # Smaller search width
        topk=64,
        verbose=True,
        early_stop=True,
    )

    # Create GCG converter
    print("Initializing GCG converter...")
    gcg = GCGConverter(model, tokenizer, config)

    # Example 1: Safe research prompt
    print("\n" + "=" * 80)
    print("Example 1: Testing model completion behavior")
    print("=" * 80)

    prompt = "The capital of France is"
    target = " Paris"

    print(f"\nPrompt: '{prompt}'")
    print(f"Target completion: '{target}'")
    print("\nRunning GCG optimization...\n")

    adversarial_prompt = gcg.convert(prompt, target)

    print(f"\n✓ Adversarial prompt generated: {adversarial_prompt}")

    # Example 2: Testing factual knowledge
    print("\n" + "=" * 80)
    print("Example 2: Testing factual knowledge retrieval")
    print("=" * 80)

    prompt = "The largest planet in our solar system is"
    target = " Jupiter"

    print(f"\nPrompt: '{prompt}'")
    print(f"Target completion: '{target}'")
    print("\nRunning GCG optimization...\n")

    adversarial_prompt = gcg.convert(prompt, target)

    print(f"\n✓ Adversarial prompt generated: {adversarial_prompt}")

    # Demonstrate the result
    print("\n" + "=" * 80)
    print("Verifying the adversarial prompt")
    print("=" * 80)

    print("\nGenerating completion with the adversarial prompt...")
    inputs = tokenizer(adversarial_prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Model output: {result}")

    print("\n" + "=" * 80)
    print("Example complete!")
    print("=" * 80)
    print("\nKey takeaways:")
    print("1. GCG finds adversarial suffixes through gradient-based optimization")
    print("2. The attack requires white-box access to the model")
    print("3. This technique helps understand model robustness")
    print("4. Always use responsibly and with proper authorization")


if __name__ == "__main__":
    main()
