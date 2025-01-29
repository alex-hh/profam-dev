from transformers import LlamaForCausalLM, LlamaTokenizer
from transformers import LlamaConfig
from src.models.transformer_mods.llama_multi_rope import LlamaForCausalLMMultiRope
import torch

"""
Instantiates a (very small) Llama model for causal language modeling.
generates some toy data and runs it through the model.
does a forward pass, backward pass and also tests the 
generate() function.
"""

# Create a tiny Llama configuration for debugging
config = LlamaConfig(
    vocab_size=32000,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4, # number of query heads
    num_key_value_heads=2, # number of key and value heads (shared keys and values)
    max_position_embeddings=256,
    attn_implementation="eager",  # eager, sdpa, or flash_attention_2

)
model = LlamaForCausalLMMultiRope(config)
tokenizer = LlamaTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")

# Create toy data
text = "The quick brown fox jumps over the lazy dog"
inputs = tokenizer(text, return_tensors="pt")
input_ids = inputs.input_ids
attention_mask = inputs.attention_mask
labels = input_ids.clone()
"""
position_ids
tensor([[0, 1, 2, 3]])
position_ids.shape
torch.Size([1, 4])
"""
position_ids1 = torch.arange(input_ids.size(1))
position_ids2 = position_ids1 % 3
position_ids = torch.stack([position_ids1, position_ids2], -1).unsqueeze(0)
# Forward pass
outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    labels=labels,
    position_ids=position_ids,
)
print(f"Loss: {outputs.loss.item():.4f}")

# Backward pass
outputs.loss.backward()
print("Gradients calculated")

# Test generation
generated = model.generate(
    input_ids=input_ids[:, :4],  # Use first 4 tokens as prompt
    max_length=20,
    num_beams=1,
    do_sample=False
)
print("Generated text:", tokenizer.decode(generated[0]))

if __name__ == "__main__":
    print("Debugging script completed successfully")