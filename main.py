from src.model.dojo_model import Dojo


config = {
    "vocab_size": 50257,
    "context_length": 2048,
    "embedding_dimension": 1024,
    "num_heads": 16,
    "transformer_layers": 24,
    "drop_rate": 0.1,
    "qkv_bias": "False",
    "kv_window_size": 2048
}
model = Dojo(config)

total_params = sum(p.numel() for p in model.parameters())

params = total_params - sum(p.numel() for p in model.output_head.parameters())

print(params)