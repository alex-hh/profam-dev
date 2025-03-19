from transformers import LlamaConfig, LlamaForCausalLM
import torch.nn as nn
import torch


class DrugableModel(nn.Module):
    def __init__(self, tokenizer):
        super(DrugableModel, self).__init__()

        config = LlamaConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=256,
            num_hidden_layers=8,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=512,
            use_cache=False,  # 训练时禁用缓存
        )
        self.model = LlamaForCausalLM(config)
        self.model.config.pad_token_id = tokenizer.pad_token_id
        self.model.resize_token_embeddings(len(tokenizer))

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels  # CLM 任务
        )
        return outputs