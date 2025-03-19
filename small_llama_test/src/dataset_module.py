#/$$
# $ @Author       : Weining Lin
# $ @Date         : 2024-04-14 19:54
# $ @LastEditTime : 2024-04-30 22:27
# $ @Description  : 请填写简介
#$/

from torch.utils.data import DataLoader
import pytorch_lightning as pl
import pandas as pd
import os
from datasets import Dataset as HFDataset
from transformers import DataCollatorForLanguageModeling

class DataModule(pl.LightningDataModule):
    def __init__(self, tokenizer, batch_size):
        super().__init__()
        parquet_file_dir = "/SAN/orengolab/cath_plm/ProFam/data/afdb_s50_single/train_val_test_split"
        dataset_paths = {
            "train": "train_shuffled",
            "test": "test_shuffled",
            "val": "val_shuffled"
        }
        self.data_splits = {}
        for split_name, sub_dir in dataset_paths.items():
            split_dir = os.path.join(parquet_file_dir, sub_dir)
            parquet_files = [f for f in os.listdir(split_dir) if f.endswith('.parquet')]
            sequences_list = []
            for file in parquet_files:
                file_path = os.path.join(split_dir, file)
                df = pd.read_parquet(file_path)
                sequences = [seq[0] for seq in df["sequences"]]
                sequences_list.extend(sequences)
            self.data_splits[split_name] = sequences_list
        
        print("Data all loaded !!!!")
        self.tokenizer = tokenizer
        self.batch_size = batch_size

        self.data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    def tokenize_function(self, examples):
        
        return self.tokenizer(
            examples["text"],
            truncation=True,
            max_length=320,
            padding=False,
        )

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            
            train_texts = self.data_splits['train']
            val_texts = self.data_splits['val']
            
            self.train_dataset = HFDataset.from_dict({"text": train_texts})
            self.val_dataset = HFDataset.from_dict({"text": val_texts})
            
            self.train_dataset = self.train_dataset.map(self.tokenize_function, batched=True)
            self.val_dataset = self.val_dataset.map(self.tokenize_function, batched=True)
            
            self.train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])
            self.val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])
        
        if stage == "test" or stage is None:
            test_texts = self.data_splits['test']
            self.test_dataset = HFDataset.from_dict({"text": test_texts})
            self.test_dataset = self.test_dataset.map(self.tokenize_function, batched=True)
            self.test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
            num_workers=8,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.data_collator,
            num_workers=8,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.data_collator,
            num_workers=8,
        )