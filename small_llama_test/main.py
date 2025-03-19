import os
import torch
import logging
import pandas as pd
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from src.model import *
from src.model_module import TrainingModule
from src.dataset_module import DataModule

from transformers import (
    PreTrainedTokenizerFast
)

import wandb
import argparse

class ModelTrainer(object):
    def __init__(self, truncation, batch_size):

        self.trunc_status = "trunc" if truncation else "no_trunc"
        self.model_save_path = "./results/model"
        self.model_save_filename = f"small_llama_{self.trunc_status}"
        self.model_checkpoint = os.path.join(self.model_save_path, f"{self.model_save_filename}.ckpt")

        if not truncation:
            
            self.batch_size = 1
            self.gradient_accumulation_steps = 64
        else:
            self.gradient_accumulation_steps = max(1, 64 // batch_size)
            self.batch_size = batch_size

        self.define_logging()
        self.load_device()

        self.load_data()
        self.load_model()
        self.define_trainer()
    
    def define_logging(self):
        log_file_dir = "./results"
        os.makedirs(log_file_dir, exist_ok=True)

        logging.basicConfig(
            level=logging.DEBUG,
            format='[%(asctime)s] [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %A %H:%M:%S',
            filename="./results/logging.log",
            filemode='w'
        )

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s')
        console_handler.setFormatter(formatter)
        logging.getLogger().addHandler(console_handler)
    
    
    def load_wandb(self):
        wandb_run_id = wandb.util.generate_id()
        self.wandb_logger = WandbLogger(
            project="small_llama_profam",
            name=f"small_llama_profam_{self.trunc_status}_test",
            id=wandb_run_id,
            resume="allow"
        )
    

    def load_device(self):
        if torch.cuda.is_available():
            self.device = torch.device(f'cuda:0')
            logging.info(
                f'There are {torch.cuda.device_count()} GPU(s) available.')
            logging.info(f'Device name: {torch.cuda.get_device_name(0)}')
        else:
            logging.info("////////////////////////////////////////////////")
            logging.info("///// NO GPU DETECTED! Falling back to CPU /////")
            logging.info("////////////////////////////////////////////////")

    def load_model(self):

        logging.info("Loading model...")

        self.model_object = DrugableModel(self.tokenizer)
        self.model = TrainingModule(self.model_object, self.batch_size)
    
    def load_data(self):
        
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file="tokenizer/small_llama_tokenizer.json",
            unk_token="[UNK]",
            pad_token="[PAD]",
            mask_token="[MASK]"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        
        self.data_module = DataModule(self.tokenizer, self.batch_size)
    

    def define_trainer(self):
        # ModelCheckpoint 
        checkpoint_callback = ModelCheckpoint(
            monitor='val_loss',
            dirpath=self.model_save_path,
            filename=self.model_save_filename,
            save_top_k=1,
            mode='min',
            save_last=False,
        )

        # EarlyStopping 
        early_stop_callback = EarlyStopping(
            monitor='val_loss',
            patience=25,
            verbose=True,
            mode='min'
        )

        self.load_wandb()

        self.trainer = pl.Trainer(
            logger=self.wandb_logger,
            callbacks=[checkpoint_callback, early_stop_callback],
            max_epochs=1000,
            accelerator='gpu',
            devices="auto", 
            accumulate_grad_batches=self.gradient_accumulation_steps,
            precision="16-mixed",  # 16 or 32,
            check_val_every_n_epoch=1
        )

    def train(self):

        if os.path.exists(self.model_checkpoint):
            logging.info(f"Checkpoint Found, Loading from: {self.model_checkpoint}...")
            model_checkpoint = self.model_checkpoint
        else:
            model_checkpoint = None

        # 🔥 Train the model!
        self.trainer.fit(self.model, datamodule=self.data_module, ckpt_path=model_checkpoint)

        torch.cuda.empty_cache()  

        wandb.finish()

    def test(self):
        # 🧐 Test the model's performance with the test set
        best_model = TrainingModule.load_from_checkpoint(checkpoint_path=self.model_checkpoint, model=self.model_object, cfg=self.cfg.model)
        self.trainer.test(model=best_model, datamodule=self.data_module)
        
        pred = best_model.test_result["test_preds"]
        label = best_model.test_result["test_labels"]

def main(truncation, batch_size):
    pl.seed_everything(2025)

    model_trainer = ModelTrainer(truncation, batch_size)

    model_trainer.define_trainer()
    model_trainer.train()

    # model_trainer.test()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="truncate the sequence or not")
    parser.add_argument(
        "--truncate",
        type=lambda s: s.lower() == "true",
        default=False,
    )
    args = parser.parse_args()

    batch_size = 32

    main(truncation=args.truncate, batch_size = batch_size)
