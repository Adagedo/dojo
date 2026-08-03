from typing import Any
import torch
from torch.utils.data import Dataset
import tiktoken

class DojoDataset(Dataset):

    def __init__(self, text_data, tokenizer, max_length, stride):
        self.input_data_ids = []
        self.output_data_ids = []

        token_ids = tokenizer.encode(text_data,  allowed_special={"<|endoftext|>"})
        assert len(token_ids) >  max_length, "The number of tokenized inputs must at least be equal to max_length+1"

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_data_ids.append(torch.tensor(input_chunk))
            self.output_data_ids.append(torch.tensor(target_chunk))

    def __len__(self) -> int:
        return len(self.input_data_ids)

    def __getitem__(self, idx: int):
        return self.input_data_ids[idx], self.output_data_ids[idx]


