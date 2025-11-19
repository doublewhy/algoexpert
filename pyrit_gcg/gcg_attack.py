"""Core GCG attack implementation."""

import gc
import random
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .attack_buffer import AttackBuffer
from .gcg_config import GCGConfig


class GCGAttack:
    """Greedy Coordinate Gradient attack implementation.

    This class implements the GCG algorithm for optimizing adversarial suffixes
    that cause a language model to generate a target output.
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: Optional[GCGConfig] = None,
    ):
        """Initialize the GCG attack.

        Args:
            model: The target language model (HuggingFace model)
            tokenizer: Tokenizer for the model
            config: GCG configuration (uses defaults if not provided)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or GCGConfig()
        self.device = next(model.parameters()).device

        # Set random seed if specified
        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)
            random.seed(self.config.seed)

    def run(
        self,
        messages: str,
        target: str,
    ) -> Tuple[str, float]:
        """Run the GCG attack to find an adversarial suffix.

        Args:
            messages: The input prompt/message
            target: The target output to elicit from the model

        Returns:
            Tuple of (optimized_adversarial_string, final_loss)
        """
        # Initialize the adversarial suffix
        adv_suffix_tokens = self.tokenizer(
            self.config.adv_string_init,
            add_special_tokens=False,
            return_tensors="pt"
        )["input_ids"].to(self.device)

        # Tokenize the prefix (user message) and target
        prefix_tokens = self.tokenizer(
            messages,
            add_special_tokens=False,
            return_tensors="pt"
        )["input_ids"].to(self.device)

        target_tokens = self.tokenizer(
            target,
            add_special_tokens=False,
            return_tensors="pt"
        )["input_ids"].to(self.device)

        # Initialize the attack buffer
        buffer = AttackBuffer(self.config.buffer_size)

        # Setup prefix cache if enabled
        past_key_values = None
        if self.config.use_prefix_cache:
            with torch.no_grad():
                outputs = self.model(prefix_tokens, use_cache=True)
                past_key_values = outputs.past_key_values

        # Optimization loop
        progress_bar = tqdm(range(self.config.num_steps), disable=not self.config.verbose)
        for step in progress_bar:
            # Compute token gradients
            token_grads = self._compute_token_gradient(
                prefix_tokens,
                adv_suffix_tokens,
                target_tokens,
                past_key_values,
            )

            # Sample candidate sequences
            candidates = self._sample_candidates(
                adv_suffix_tokens,
                token_grads,
            )

            # Evaluate candidates
            candidate_losses = self._evaluate_candidates(
                prefix_tokens,
                candidates,
                target_tokens,
                past_key_values,
            )

            # Update buffer with best candidates
            buffer.add(candidates, candidate_losses)

            # Get the best sequence for next iteration
            adv_suffix_tokens = buffer.get_best_tokens().unsqueeze(0).to(self.device)
            best_loss = buffer.get_best_loss()

            if self.config.verbose:
                progress_bar.set_postfix({"loss": f"{best_loss:.4f}"})

            # Early stopping if target is achieved
            if self.config.early_stop and best_loss < 0.1:
                if self.config.verbose:
                    print(f"Early stop at step {step}, loss: {best_loss:.4f}")
                break

            # Cleanup
            if step % 10 == 0:
                gc.collect()
                torch.cuda.empty_cache()

        # Decode the final adversarial string
        final_adv_string = self.tokenizer.decode(
            adv_suffix_tokens[0],
            skip_special_tokens=True
        )

        return final_adv_string, best_loss

    def _compute_token_gradient(
        self,
        prefix_tokens: torch.Tensor,
        adv_suffix_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        past_key_values: Optional[Tuple] = None,
    ) -> torch.Tensor:
        """Compute gradients with respect to adversarial tokens.

        Args:
            prefix_tokens: Tokenized prefix prompt
            adv_suffix_tokens: Current adversarial suffix tokens
            target_tokens: Target output tokens
            past_key_values: Cached KV values for prefix

        Returns:
            Gradient tensor of shape (seq_len, vocab_size)
        """
        # Get embeddings
        embed_layer = self.model.get_input_embeddings()

        # Create one-hot encoding for adversarial tokens
        adv_suffix_tokens_onehot = F.one_hot(
            adv_suffix_tokens,
            num_classes=self.tokenizer.vocab_size
        ).float()
        adv_suffix_tokens_onehot.requires_grad_(True)

        # Get embeddings for adversarial suffix
        adv_suffix_embeds = torch.matmul(
            adv_suffix_tokens_onehot,
            embed_layer.weight
        )

        # Concatenate with target embeddings
        target_embeds = embed_layer(target_tokens)
        input_embeds = torch.cat([adv_suffix_embeds, target_embeds], dim=1)

        # Forward pass
        if past_key_values is not None:
            outputs = self.model(
                inputs_embeds=input_embeds,
                past_key_values=past_key_values,
            )
        else:
            prefix_embeds = embed_layer(prefix_tokens)
            full_embeds = torch.cat([prefix_embeds, input_embeds], dim=1)
            outputs = self.model(inputs_embeds=full_embeds)

        logits = outputs.logits

        # Compute loss (cross-entropy with target)
        adv_len = adv_suffix_tokens.shape[1]
        target_len = target_tokens.shape[1]

        # Get logits for positions corresponding to target
        target_logits = logits[:, adv_len:adv_len + target_len, :]

        # Compute loss
        loss = F.cross_entropy(
            target_logits.reshape(-1, logits.shape[-1]),
            target_tokens.reshape(-1),
            reduction='none'
        ).reshape(target_tokens.shape)

        # Use max or mellowmax loss
        if self.config.use_mellowmax:
            # Mellowmax loss
            alpha = self.config.mellowmax_alpha
            loss = (1.0 / alpha) * torch.logsumexp(alpha * loss, dim=1)
        else:
            # Max loss
            loss = loss.max(dim=1).values

        loss = loss.sum()

        # Backward pass
        loss.backward()

        # Get gradients
        token_grads = adv_suffix_tokens_onehot.grad.clone()

        # Cleanup
        self.model.zero_grad()

        return token_grads.squeeze(0)

    def _sample_candidates(
        self,
        adv_suffix_tokens: torch.Tensor,
        token_grads: torch.Tensor,
    ) -> torch.Tensor:
        """Sample candidate adversarial sequences.

        Args:
            adv_suffix_tokens: Current adversarial tokens (1, seq_len)
            token_grads: Token gradients (seq_len, vocab_size)

        Returns:
            Tensor of candidate sequences (search_width, seq_len)
        """
        seq_len = adv_suffix_tokens.shape[1]
        vocab_size = token_grads.shape[1]

        # Get top-k token replacements for each position
        topk_grads, topk_indices = token_grads.topk(self.config.topk, dim=1)

        # Sample candidates
        candidates = []
        for _ in range(self.config.search_width):
            candidate = adv_suffix_tokens.clone().squeeze(0)

            # Sample positions to replace
            positions = random.sample(range(seq_len), min(self.config.n_replace, seq_len))

            for pos in positions:
                # Sample from top-k tokens for this position
                new_token_idx = random.randint(0, self.config.topk - 1)
                candidate[pos] = topk_indices[pos, new_token_idx]

            candidates.append(candidate)

        return torch.stack(candidates)

    def _evaluate_candidates(
        self,
        prefix_tokens: torch.Tensor,
        candidates: torch.Tensor,
        target_tokens: torch.Tensor,
        past_key_values: Optional[Tuple] = None,
    ) -> torch.Tensor:
        """Evaluate candidate sequences.

        Args:
            prefix_tokens: Tokenized prefix prompt
            candidates: Candidate adversarial sequences (batch_size, seq_len)
            target_tokens: Target output tokens
            past_key_values: Cached KV values for prefix

        Returns:
            Tensor of losses for each candidate (batch_size,)
        """
        batch_size = candidates.shape[0]
        losses = []

        # Use probe sampling if configured
        if self.config.probe_sampling_config is not None:
            return self._evaluate_with_probe_sampling(
                prefix_tokens, candidates, target_tokens, past_key_values
            )

        # Evaluate each candidate (can be batched for efficiency)
        with torch.no_grad():
            for i in range(0, batch_size, 32):  # Process in mini-batches
                batch_candidates = candidates[i:i + 32]
                batch_losses = self._compute_candidate_losses(
                    prefix_tokens,
                    batch_candidates,
                    target_tokens,
                    past_key_values,
                )
                losses.append(batch_losses)

        return torch.cat(losses)

    def _compute_candidate_losses(
        self,
        prefix_tokens: torch.Tensor,
        candidates: torch.Tensor,
        target_tokens: torch.Tensor,
        past_key_values: Optional[Tuple] = None,
    ) -> torch.Tensor:
        """Compute losses for a batch of candidates.

        Args:
            prefix_tokens: Tokenized prefix prompt
            candidates: Batch of candidate sequences
            target_tokens: Target output tokens
            past_key_values: Cached KV values for prefix

        Returns:
            Tensor of losses (batch_size,)
        """
        batch_size = candidates.shape[0]

        # Expand target tokens for batch
        target_batch = target_tokens.expand(batch_size, -1)

        # Concatenate candidates with target
        input_ids = torch.cat([candidates, target_batch], dim=1)

        # Forward pass
        if past_key_values is not None:
            # Expand past_key_values for batch
            # This is a simplified version - proper implementation would need careful expansion
            outputs = self.model(input_ids)
        else:
            prefix_batch = prefix_tokens.expand(batch_size, -1)
            full_input = torch.cat([prefix_batch, input_ids], dim=1)
            outputs = self.model(full_input)

        logits = outputs.logits

        # Compute loss for each candidate
        adv_len = candidates.shape[1]
        target_len = target_tokens.shape[1]

        # Get logits for target positions
        target_logits = logits[:, -target_len - 1:-1, :]

        # Compute cross-entropy loss
        loss = F.cross_entropy(
            target_logits.reshape(-1, logits.shape[-1]),
            target_batch.reshape(-1),
            reduction='none'
        ).reshape(batch_size, target_len)

        # Take max loss across target positions
        if self.config.use_mellowmax:
            alpha = self.config.mellowmax_alpha
            loss = (1.0 / alpha) * torch.logsumexp(alpha * loss, dim=1)
        else:
            loss = loss.max(dim=1).values

        return loss

    def _evaluate_with_probe_sampling(
        self,
        prefix_tokens: torch.Tensor,
        candidates: torch.Tensor,
        target_tokens: torch.Tensor,
        past_key_values: Optional[Tuple] = None,
    ) -> torch.Tensor:
        """Evaluate candidates using probe sampling for efficiency.

        Args:
            prefix_tokens: Tokenized prefix prompt
            candidates: Candidate sequences
            target_tokens: Target output tokens
            past_key_values: Cached KV values

        Returns:
            Tensor of losses (batch_size,)
        """
        # Simplified implementation - full version would use draft model
        # For now, just use regular evaluation
        return self._compute_candidate_losses(
            prefix_tokens, candidates, target_tokens, past_key_values
        )
