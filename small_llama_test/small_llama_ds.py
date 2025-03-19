import os
import math
import numpy as np
import pandas as pd
import torch
import torch.cuda.amp
import wandb
import argparse

from datasets import Dataset
from functools import partial
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    TrainerCallback,
    PreTrainedTokenizerFast
)


# ✅ 加载 Tokenizer
tokenizer = PreTrainedTokenizerFast(
    tokenizer_file="tokenizer/small_llama_tokenizer.json",
    unk_token="[UNK]",
    pad_token="[PAD]",
    mask_token="[MASK]"
)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})


# ✅ Tokenization 函数
def tokenize_function(examples, do_truncate, max_length=320):
    return tokenizer(examples["text"], truncation=do_truncate, max_length=max_length)


# ✅ 计算 batch-wise metrics
def compute_metrics(eval_pred):
    breakpoint()
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    mask = labels != -100
    recovery_rate = (predictions[mask] == labels[mask]).mean()

    loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
    logits_tensor = torch.tensor(logits)
    labels_tensor = torch.tensor(labels)
    loss = loss_fct(logits_tensor.view(-1, logits_tensor.size(-1)), labels_tensor.view(-1))
    perplexity = torch.exp(loss).item()

    return {
        "eval_loss": loss.item(),  # ✅ 这样 `Trainer` 识别 `eval_loss_epoch`
        "eval_perplexity": perplexity,
        "eval_recovery_rate": recovery_rate
    }


# ✅ 训练 & 评估指标累积，并在 epoch 结束时记录
class EpochMetricsCallback(TrainerCallback):
    def __init__(self):
        self.train_epoch_metrics = []  # 存储训练 batch-wise loss
        self.eval_epoch_metrics = []   # 存储评估 batch-wise loss

    def on_train_begin(self, args, state, control, **kwargs):
        """在训练开始时初始化指标列表"""
        self.train_epoch_metrics = []
        self.eval_epoch_metrics = []

    def on_train_batch_end(self, args, state, control, logs=None, **kwargs):
        """每个 batch 结束时，累积训练 loss"""
        if logs and "loss" in logs:
            loss = logs["loss"]
            perplexity = math.exp(loss) if loss < 100 else float("inf")
            self.train_epoch_metrics.append((loss, perplexity, 0.0))  # recovery rate 在 compute_loss 里更新

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        """每个 epoch 结束时，累积评估 loss"""
        if "eval_loss" in metrics:
            loss = metrics["eval_loss"]
            perplexity = math.exp(loss) if loss < 100 else float("inf")
            recovery_rate = metrics.get("eval_recovery_rate", 0.0)
            self.eval_epoch_metrics.append((loss, perplexity, recovery_rate))

    def on_epoch_end(self, args, state, control, **kwargs):
        """每个 epoch 结束时，计算 train_loss_epoch 和 eval_loss_epoch，并 log 到 wandb"""
        if self.train_epoch_metrics:
            avg_train_loss, avg_train_perplexity, avg_train_recovery_rate = np.mean(self.train_epoch_metrics, axis=0)
            wandb.log({
                "train_loss_epoch": avg_train_loss,
                "train_perplexity_epoch": avg_train_perplexity,
                "train_recovery_rate_epoch": avg_train_recovery_rate,
                "epoch": state.epoch
            })
            self.train_epoch_metrics.clear()  # 清空数据


# ✅ EarlyStoppingCallback: eval_loss 连续 25 次无下降才停止
class CustomEarlyStoppingCallback(TrainerCallback):
    def __init__(self, patience=25, metric="eval_loss", mode="min"):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.best_metric = None
        self.num_bad_epochs = 0

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        """使用 `eval_loss` 进行 Early Stopping"""
        current_metric = metrics.get(self.metric)
        if current_metric is None:
            return control

        improvement = False
        if self.best_metric is None or (self.mode == "min" and current_metric < self.best_metric):
            improvement = True

        if improvement:
            self.best_metric = current_metric
            self.num_bad_epochs = 0
            control.should_save = True  # ✅ 只有 `eval_loss` 下降时保存模型
        else:
            self.num_bad_epochs += 1
            control.should_save = False

        if self.num_bad_epochs >= self.patience:
            control.should_training_stop = True

        return control


# ✅ 训练主逻辑
def main(train_sequences, test_sequences, val_sequences, batch_size, truncation=False):
    gradient_accumulation_steps = 64 // batch_size if truncation else 64

    train_dataset = Dataset.from_dict({"text": train_sequences}).map(partial(tokenize_function, do_truncate=truncation), batched=True, remove_columns=["text"])
    test_dataset = Dataset.from_dict({"text": test_sequences}).map(partial(tokenize_function, do_truncate=truncation), batched=True, remove_columns=["text"])
    eval_dataset = Dataset.from_dict({"text": val_sequences}).map(partial(tokenize_function, do_truncate=truncation), batched=True, remove_columns=["text"])

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    model = LlamaForCausalLM(LlamaConfig(vocab_size=tokenizer.vocab_size, hidden_size=256, num_hidden_layers=8, num_attention_heads=4, intermediate_size=512))
    model.resize_token_embeddings(len(tokenizer))

    wandb.init(project="small_llama_profam", name=f"small_llama_profam_{'trunc' if truncation else 'no_trunc'}")

    training_args = TrainingArguments(
        output_dir="./best_model",
        num_train_epochs=1000,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        evaluation_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=2e-3,
        # load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        report_to=["wandb"]
    )

    # 创建 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EpochMetricsCallback(), CustomEarlyStoppingCallback()]
    )


    trainer.train()
    print("Final evaluation:", trainer.evaluate(test_dataset))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="控制是否截断序列")
    parser.add_argument(
        "--truncate",
        type=lambda s: s.lower() == "true",
        default=False,
        help="传入 True 表示截断，传入 False 表示不截断"
    )
    args = parser.parse_args()
    
    # 数据加载部分（请根据实际环境调整路径）
    parquet_file_dir = "/SAN/orengolab/cath_plm/ProFam/data/afdb_s50_single/train_val_test_split"
    dataset_paths = {
        "train": "train_shuffled",
        "test": "test_shuffled",
        "val": "val_shuffled"
    }
    data_splits = {}
    for split_name, sub_dir in dataset_paths.items():
        split_dir = os.path.join(parquet_file_dir, sub_dir)
        parquet_files = [f for f in os.listdir(split_dir) if f.endswith('.parquet')][:2]
        sequences_list = []
        for file in parquet_files:
            file_path = os.path.join(split_dir, file)
            df = pd.read_parquet(file_path)
            # 假设 df["sequences"] 中每个元素为列表，取第一个作为序列
            sequences = [seq[0] for seq in df["sequences"]]
            sequences_list.extend(sequences)
        data_splits[split_name] = sequences_list

    # 为测试，取前 100 条序列
    train_sequences = data_splits["train"][:100]
    test_sequences = data_splits["test"][:100]
    val_sequences = data_splits["val"][:100]

    batch_size = 64
    main(train_sequences, test_sequences, val_sequences, batch_size, truncation=args.truncate)