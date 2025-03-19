from torch.utils.data import Dataset, DataLoader
import torch

class LLamaDataset(Dataset):
    def __init__(self, seq_list, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.seq_list = seq_list

    def __len__(self):
        return len(self.seq_list)

    def __getitem__(self, idx):
        
        tokenized_inputs = self.tokenizer(
            [self.seq_list[idx]],
            padding=False,
            truncation=False,
            return_tensors="pt"
        )
        input_ids = tokenized_inputs["input_ids"]  # shape: (1, seq_len)
        attention_mask = tokenized_inputs["attention_mask"]
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100  # 忽略 pad token

        # squeeze 去掉 batch 维度
        return {
            "input_ids": input_ids.squeeze(0),        # shape: (seq_len,)
            "attention_mask": attention_mask.squeeze(0),
            "labels": labels.squeeze(0)
        }

