import torch
from torch import nn


class FeedForward(nn.Module):

    def __init__(self, embedding_dim):
        super(FeedForward, self).__init__()

        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.layers(input_tensor)