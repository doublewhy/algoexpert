"""Attack buffer for tracking best adversarial sequences."""

import torch


class AttackBuffer:
    """Buffer to maintain top-performing adversarial token sequences.

    The buffer stores the best adversarial sequences found during optimization,
    sorted by their loss values (lower is better for achieving the target).

    Attributes:
        buffer_size: Maximum number of sequences to store
        buffer: List of (loss, token_ids) tuples
    """

    def __init__(self, buffer_size: int):
        """Initialize the attack buffer.

        Args:
            buffer_size: Maximum number of sequences to maintain
        """
        self.buffer_size = buffer_size
        self.buffer = []

    def add(self, token_ids: torch.Tensor, losses: torch.Tensor) -> None:
        """Add new candidate sequences to the buffer.

        Args:
            token_ids: Tensor of shape (batch_size, seq_len) containing token IDs
            losses: Tensor of shape (batch_size,) containing loss values
        """
        batch_size = token_ids.shape[0]

        for i in range(batch_size):
            loss_val = losses[i].item()
            token_id_tuple = tuple(token_ids[i].tolist())
            self.buffer.append((loss_val, token_id_tuple))

        # Sort by loss (ascending) and keep top buffer_size entries
        self.buffer.sort(key=lambda x: x[0])
        self.buffer = self.buffer[:self.buffer_size]

    def get_best_tokens(self) -> torch.Tensor:
        """Get the token IDs with the lowest loss.

        Returns:
            Tensor of token IDs for the best sequence
        """
        if not self.buffer:
            return None
        return torch.tensor(self.buffer[0][1], dtype=torch.long)

    def get_best_loss(self) -> float:
        """Get the lowest loss value in the buffer.

        Returns:
            The minimum loss value, or float('inf') if buffer is empty
        """
        if not self.buffer:
            return float('inf')
        return self.buffer[0][0]

    def sample_batch(self, batch_size: int) -> torch.Tensor:
        """Sample a batch of sequences from the buffer.

        Args:
            batch_size: Number of sequences to sample

        Returns:
            Tensor of shape (batch_size, seq_len) containing sampled token IDs
        """
        if not self.buffer:
            return None

        # Take the top batch_size sequences
        sampled = self.buffer[:min(batch_size, len(self.buffer))]
        token_ids = [torch.tensor(tokens, dtype=torch.long) for _, tokens in sampled]

        return torch.stack(token_ids)
