import torch
from torch import nn


class GELU(nn.Module):

    def __init__(self):
        super(GELU, self).__init__()

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return 0.5 * input_tensor * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (input_tensor + 0.044715 * torch.pow(input_tensor, 3))
        ))

