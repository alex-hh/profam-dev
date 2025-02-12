import matplotlib.pyplot as plt
import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, rotate_half


def apply_rope(q, cos, sin):
    q_rot = q * cos + rotate_half(q) * sin
    return q_rot


def create_test_vectors(seq_len, dim):
    """Create test vectors with alternating [0,1,0,1,...] pattern"""
    vectors = torch.zeros(seq_len, dim)
    vectors[:, ::2] = 1  # Alternate 1s and 0s
    return vectors.unsqueeze(0)  # Add batch dimension


def plot_rotations(original, rotated, positions, title, head_ix=0):
    plt.figure(figsize=(12, 6))
    frequency_colors = ["lightskyblue", "steelblue", "darkblue"]
    for i in range(min(8, len(positions))):  # Plot first 8 positions
        plt.subplot(2, 4, i + 1)
        start_y = original.shape[-1] // 2

        for f, color in enumerate(frequency_colors):
            rot_x = rotated[0, head_ix, i, f].item()
            rot_y = rotated[0, head_ix, i, f + start_y].item()
            # Plot rotated vector
            plt.arrow(
                0,
                0,
                rot_x,
                rot_y,
                head_width=0.1,
                color=color,
                label=f"Rotated (f={f})",
            )

        orig_x = original[0, head_ix, i, 0].item()  # [batch, head, seq, dim]
        orig_y = original[0, head_ix, i, start_y].item()

        # Plot original vector
        plt.arrow(0, 0, orig_x, orig_y, head_width=0.1, color="black", label="Original")

        plt.title(f"Pos {positions[i]}")
        plt.xlim(-1.5, 1.5)
        plt.ylim(-1.5, 1.5)
        plt.grid()
        if i == 0:
            plt.legend()
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(f"../multi_rope_rotations_{head_ix}.png")
    plt.show()


if __name__ == "__main__":
    # Configuration
    seq_len = 16
    dim = 32  # Should match hidden_size in config
    num_heads = 4
    head_dim = dim // num_heads

    # Create test inputs
    test_vectors = create_test_vectors(seq_len, dim)
    position_ids = torch.arange(seq_len).unsqueeze(0)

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
    cos1, sin1 = rotary_emb(test_vectors, position_ids)
    # cos1.shape = sin1.shape = cos2.shape = sin2.shape = (bs, seq_len, kv_dim)
    queries = test_vectors.view(1, seq_len, num_heads, head_dim).transpose(1, 2)

    # Apply both sets of rotations
    q1_rot = apply_rope(queries, cos1, sin1)

    # queries.shape =         (bs, num_heads, seq_len, kv_dim)

    # Extract first two dimensions for visualization
    original_2d = queries  # Shape: [1, num_heads, seq_len, dim]
    rotated_2d = q1_rot

    # Plot results (positions should be position_ids[0])
    plot_rotations(
        queries,
        q1_rot,
        position_ids[0].tolist(),
        "RoPE Rotations (First 2 Dimensions)\nRed=Original, Blue=Rotated",
        head_ix=0,
    )
