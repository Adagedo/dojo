import torch
from torch import nn


class LayerNormalization(nn.Module):
    def __init__(self, embedding_dim):
        super(LayerNormalization, self).__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(embedding_dim))
        self.shift = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:

        mean = input_tensor.mean(-1, keepdim=True)
        variance = input_tensor.var(-1, keepdim=True, unbiased=False)
        normalized_tensor = (input_tensor - mean) / torch.sqrt(variance + self.eps)
        return normalized_tensor * self.scale + self.shift