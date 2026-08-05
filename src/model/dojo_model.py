import torch
from torch import nn

from src.model.normalization import LayerNormalization
from src.model.transformer import Transformer


class Dojo(nn.Module):
    def __init__(self, config):
        super(Dojo, self).__init__()
        self.token_embedding = nn.Embedding(config["vocab_size"], config["embedding_dimension"])
        self.position_embedding = nn.Embedding(config["context_length"], config["embedding_dimension"])
        self.drop_embedding = nn.Dropout(config["drop_rate"])
        self.layer_norm = LayerNormalization(config["embedding_dimension"])

        self.transformer = nn.ModuleList(
            [Transformer(config) for _ in range(config["transformer_layers"])]
        )
        self.current_pointer_position = 0

        self.final_normalization = LayerNormalization(config["embedding_dimension"])
        self.output_head = nn.Linear(config["embedding_dimension"], config["vocab_size"], bias=False)
        self.kv_window = config["kv_window_size"] if "kv_window_size" in config else config["context_length"]


    def forward(self, input_tensor, use_cache=False):

        batch_size, sequence_len = input_tensor.shape
        token_embedding = self.token_embedding(input_tensor)

        if use_cache:
            context_length = self.position_embedding.num_embeddings

            assert self.current_pointer_position + sequence_len <= context_length, (
                f"there is a positional embedding overflow. Context length os exceeded, current pointer position: "
                f"{self.current_pointer_position}, context length: {context_length}, and context_length is {context_length}"
            )
            position_ids = torch.arange(self.current_pointer_position, self.current_pointer_position + sequence_len,  device="cpu", dtype=torch.long)
            self.current_pointer_position += sequence_len
        else:
            position_ids = torch.arange(0, sequence_len, device="cpu", dtype=torch.long)

        position_embedding = self.position_embedding(position_ids).unsqueeze(0)

        input_tensor = token_embedding + position_embedding
        input_tensor = self.drop_embedding(input_tensor)

        for block in self.transformer:
            input_tensor = block(input_tensor, use_cache=use_cache)

        input_tensor = self.final_normalization(input_tensor)
        logits = self.output_head(input_tensor)

        return logits

    def reset_kv_cache(self):
        for block in self.transformer:
            block.attention.reset_cache()
        self.current_pointer_position = 0

