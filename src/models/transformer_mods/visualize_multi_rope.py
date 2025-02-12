import matplotlib.pyplot as plt
import torch
from transformers import LlamaConfig

from src.models.transformer_mods.llama_multi_rope import LlamaRotaryEmbedding
from src.models.transformer_mods.visualize_rope import plot_rotations


def create_test_vectors(seq_len, dim):
    """Create test vectors with alternating [0,1,0,1,...] pattern"""
    vectors = torch.zeros(seq_len, dim)
    vectors[:, ::2] = 1  # Alternate 1s and 0s
    return vectors.unsqueeze(0)  # Add batch dimension


# Configuration
seq_len = 16
dim = 32  # Should match hidden_size in config
num_heads = 4
head_dim = dim // num_heads

# Create test inputs
test_vectors = create_test_vectors(seq_len, dim)
position_ids = torch.stack(
    [
        torch.arange(seq_len),
        torch.arange(seq_len) % 4,  # Second position IDs reset every 3 positions
    ],
    dim=-1,
).unsqueeze(0)

# Initialize rotary embeddings
config = LlamaConfig(
    hidden_size=dim,
    num_attention_heads=num_heads,
    rope_scaling={"type": "dynamic", "factor": 1.0},
    max_position_embeddings=seq_len * 2,
    rope_theta=1000.0,
)
rotary_emb = LlamaRotaryEmbedding(config)

# Get rotation matrices
cos1, sin1, cos2, sin2 = rotary_emb(test_vectors, position_ids)
# cos1.shape = sin1.shape = cos2.shape = sin2.shape = (bs, seq_len, kv_dim)
# Split queries into two groups for each rope
queries = test_vectors.view(1, seq_len, num_heads, head_dim).transpose(1, 2)
split_size = num_heads // 2
q1, q2 = torch.split(queries, split_size, dim=1)

# Apply rotations to each group
def apply_rope(q, cos, sin):
    q_rot = q * cos + rotate_half(q) * sin
    return q_rot


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Apply both sets of rotations
q1_rot = apply_rope(q1, cos1, sin1)
q2_rot = apply_rope(q2, cos2, sin2)


# Get position labels
positions = position_ids[0].tolist()

# Plot results
plot_rotations(
    queries,
    q1_rot,
    positions,
    "Multi-RoPE Rotations (First 2 Dimensions)\nRed=Original, Blue=Rotated",
    head_ix=0,
)

plot_rotations(
    queries,
    q2_rot,
    positions,
    "Multi-RoPE Rotations (First 2 Dimensions)\nRed=Original, Blue=Rotated",
    head_ix=-1,
)
