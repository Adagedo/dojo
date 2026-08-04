import torch
from torch import nn

from src.model.attention import MultiHeadAttention
from src.model.feed_forward import FeedForward
from src.model.normalization import LayerNormalization


class Transformer(nn.Module):

    def __init__(self, config):
        super(Transformer, self).__init__()

        self.attention = MultiHeadAttention(
            input_dim= config["embedding_dimension"],
            output_dim= config["embedding_dimension"],
            context_length=config["context_length"],
            num_heads=config["num_heads"],
            dropout=config["dropout_rate"],
            qkv_bias=config["qkv_bias"] if config["qkv_bias"] == "False" else False,
            window_size=config["kv_window_size"] if "kv_window_size" in config else config["context_length"]
        )

        self.feed_forward = FeedForward(
            embedding_dim=config["embedding_dimension"],
        )

        self.normalization_layer1 = LayerNormalization(config["embedding_dimension"])
        self.normalization_layer2 = LayerNormalization(config["embedding_dimension"])
        self.dropout = nn.Dropout(config["dropout_rate"])


    def forward(self, input_tensor: torch.Tensor, use_cache=False) -> torch.Tensor:

        short_cut = input_tensor
        input_tensor = self.normalization_layer1(input_tensor)

        input_tensor = self.attention(input_tensor, use_cache=use_cache)
        input_tensor = self.dropout(input_tensor)
        input_tensor = input_tensor + short_cut

        short_cut = input_tensor
        input_tensor = self.normalization_layer2(input_tensor)
        input_tensor = self.feed_forward(input_tensor)
        input_tensor = self.dropout(input_tensor)
        input_tensor = input_tensor + short_cut

        return input_tensor