import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, output_dim, context_length, dropout, num_heads, qkv_bias=False, max_seq_len=None, window_size=None):
        super(MultiHeadAttention, self).__init__()
        self.current_pointer = None
        self.output_dim = output_dim
        self.head_dim = output_dim // num_heads
        self.num_heads = num_heads

        self.weight_query = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.weight_key = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.weight_value = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.out_projection = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

        self.context_length = context_length
        self.max_seq_len = max_seq_len or context_length
        self.window_size = window_size
        self.register_buffer('cache_k', None, persistent=False)
        self.register_buffer('cache_v', None, persistent=False)


    def forward(self, input_tensor: torch.Tensor, use_cache=False) -> torch.Tensor:

        batch, num_tokens, input_dim = input_tensor.shape

        if use_cache:
            assert num_tokens < self.window_size, (
                f"KV caches window size is exceeded, input size ({num_tokens}), window size ({self.window_size})"
            )

        new_keys = self.weight_key(input_tensor)
        new_values = self.weight_value(input_tensor)
        queries = self.weight_query(input_tensor)

        new_keys = new_keys.view(batch, num_tokens, self.num_heads, self.head_dim)
        new_values = new_values.view(batch, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(batch, num_tokens, self.num_heads, self.window_size)

        new_keys = new_keys.transpose(1, 2)
        new_values = new_values.transpose(1, 2)
        queries = queries.transpose(1, 2)

        if use_cache:
            if self.cache_k is None or self.cache_k.size(0) != batch:
                self.cache_k = torch.zeros(batch, self.num_heads, self.window_size, self.head_dim, device="cpu")
                self.cache_v = torch.zeros(self.cache_k)
                self.current_pointer = 0

            if self.current_pointer + num_tokens > self.window_size:
                overflow = self.current_pointer + num_tokens - self.window_size

                self.cache_k[:,:,:-overflow,:] = self.cache_k[:,:,:overflow,:].clone()
                self.cache_v[:,:,:-overflow,:] = self.cache_v[:,:,:overflow,:].clone()
                self.current_pointer -= overflow

            self.cache_k[:, :, self.current_pointer: self.current_pointer + num_tokens, :] = new_keys
            self.cache_v[:, :, self.current_pointer: self.current_pointer + num_tokens, :] = new_values
            self.current_pointer += num_tokens

            keys = self.cache_k[:, :, :self.current_pointer, :]
            values = self.cache_v[:, :, :self.current_pointer, :]
        else:
            keys, values = new_keys, new_values
            self.current_pointer = 0

        attention_scores = queries @ keys.transpose(2, 3)
        k = attention_scores.size(-1)

        if num_tokens == k:
            causal_mask = torch.triu(torch.ones(num_tokens, k, device= "cpu", dtype=torch.bool), diagonal=1)
        else:
            offset = k -num_tokens
            row_idx = torch.arange(num_tokens, device="cpu").unsqueeze(1)
            col_idx = torch.arange(k, device="cpu").unsqueeze(0)
            causal_mask = row_idx + offset < col_idx

        attention_scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -torch.inf)

        attention_weights = torch.softmax(attention_scores / keys.shape[-1]**0.5, dim=-1)
        attention_weights = self.dropout(attention_weights)

        context_vector = torch.matmul(attention_weights, values).transpose(1, 2)
        context_vector = context_vector.contiguous().view(batch, num_tokens, self.output_dim)
        context_vector = self.out_projection(context_vector)

        return context_vector

    def reset_cache(self):
        self.cache_k, self.cache_v = None, None
