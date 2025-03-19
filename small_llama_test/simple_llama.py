import os
import math
import pandas as pd
import numpy as np
import torch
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
import wandb
import argparse

# 初始化 Tokenizer
tokenizer = PreTrainedTokenizerFast(
    tokenizer_file="tokenizer/small_llama_tokenizer.json",
    unk_token="[UNK]",
    pad_token="[PAD]",
    mask_token="[MASK]"
)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})

def tokenize_function(examples, do_truncate, max_length=320):
    return tokenizer(examples["text"], truncation=do_truncate, max_length=max_length)

# 回调：每个 epoch 结束时，计算训练 batch 的平均指标并记录到 wandb
class EpochMetricsCallback(TrainerCallback):
    def on_epoch_end(self, args, state, control, **kwargs):
        trainer = kwargs.get("trainer", None)
        if trainer is not None and hasattr(trainer, "epoch_metrics") and trainer.epoch_metrics:
            losses = [m["loss"] for m in trainer.epoch_metrics]
            perplexities = [m["perplexity"] for m in trainer.epoch_metrics]
            recovery_rates = [m["recovery_rate"] for m in trainer.epoch_metrics]
            avg_loss = np.mean(losses)
            avg_perplexity = np.mean(perplexities)
            avg_recovery_rate = np.mean(recovery_rates)
            logs = {
                "epoch": state.epoch,
                "avg_train_loss": avg_loss,
                "avg_train_perplexity": avg_perplexity,
                "avg_train_recovery_rate": avg_recovery_rate,
            }
            wandb.log(logs)
            print(f"Epoch {state.epoch} training metrics: {logs}")
            trainer.epoch_metrics = []  # 清空当前 epoch 的累积数据
        return control

# 回调：实现 Early Stopping 与仅在 eval_loss 改善时保存 checkpoint
class EarlyStoppingAndCheckpointCallback(TrainerCallback):
    def __init__(self, patience=25, metric="eval_loss", mode="min", delta=1e-4):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.delta = delta
        self.best_metric = None
        self.bad_epochs = 0

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        current_metric = metrics.get(self.metric)
        if current_metric is None:
            return control

        improved = False
        if self.best_metric is None:
            improved = True
        else:
            if self.mode == "min" and (self.best_metric - current_metric) > self.delta:
                improved = True
            elif self.mode == "max" and (current_metric - self.best_metric) > self.delta:
                improved = True

        if improved:
            self.best_metric = current_metric
            self.bad_epochs = 0
            trainer = kwargs.get("trainer", None)
            if trainer is not None:
                # 指标改善时保存 checkpoint（只保存最佳模型）
                trainer.save_model(args.output_dir)
            print(f"Evaluation improved: {self.metric}: {current_metric:.6f}")
        else:
            self.bad_epochs += 1
            print(f"No improvement in {self.metric}: current {current_metric:.6f}, best {self.best_metric:.6f} (bad epochs: {self.bad_epochs})")
            if self.bad_epochs >= self.patience:
                print("Early stopping triggered.")
                control.should_training_stop = True
        return control

# 自定义 Trainer：在 compute_loss 中累积每个 batch 指标，
# evaluate 时按 batch 计算指标、直接调用 wandb.log 记录 eval 指标
class CustomTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.epoch_metrics = []  # 存储训练过程中每个 batch 的指标

    def compute_loss(self, model, inputs, return_outputs=False):
        # 使用 fp16 自动混合精度上下文
        with self.autocast_smart_context_manager():
            outputs = model(**inputs)
        loss = outputs.loss
        if self.args.n_gpu > 1:
            loss = loss.mean()
        loss_val = loss.item()

        # 计算当前 batch 的其它指标
        logits = outputs.logits.detach()
        labels = inputs["labels"]
        predictions = torch.argmax(logits, dim=-1)
        mask = labels != -100
        if mask.sum().item() > 0:
            recovery_rate = (predictions[mask] == labels[mask]).float().mean().item()
        else:
            recovery_rate = 0.0
        try:
            perplexity = math.exp(loss_val)
        except OverflowError:
            perplexity = float("inf")
        
        # 累积当前 batch 的指标（仅保存到内存，不记录每个 step 到 wandb）
        self.epoch_metrics.append({
            "loss": loss_val,
            "perplexity": perplexity,
            "recovery_rate": recovery_rate
        })
        if return_outputs:
            return (loss, outputs)
        return loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        self.model.eval()
        all_metrics = []
        for inputs in eval_dataloader:
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                outputs = self.model(**inputs)
            if outputs.loss is not None:
                loss_val = outputs.loss.detach().cpu().item()
            else:
                logits = outputs.logits.detach().cpu()
                labels = inputs["labels"].detach().cpu()
                loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
                loss_val = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1)).item()
            logits_np = outputs.logits.detach().cpu().numpy()
            labels_np = inputs["labels"].detach().cpu().numpy()
            predictions = np.argmax(logits_np, axis=-1)
            mask = labels_np != -100
            if mask.sum() > 0:
                recovery_rate = float((predictions[mask] == labels_np[mask]).mean())
            else:
                recovery_rate = 0.0
            try:
                perplexity = math.exp(loss_val)
            except OverflowError:
                perplexity = float("inf")
            batch_metric = {
                "loss": loss_val,
                "perplexity": perplexity,
                "recovery_rate": recovery_rate
            }
            all_metrics.append(batch_metric)
        avg_loss = np.mean([m["loss"] for m in all_metrics])
        avg_perplexity = np.mean([m["perplexity"] for m in all_metrics])
        avg_recovery_rate = np.mean([m["recovery_rate"] for m in all_metrics])
        eval_metrics = {
            "eval_loss": avg_loss,
            "eval_perplexity": avg_perplexity,
            "eval_recovery_rate": avg_recovery_rate
        }
        # 直接调用 wandb.log 记录评估指标
        try:
            current_epoch = self.state.epoch
        except AttributeError:
            current_epoch = 0
        wandb.log({**eval_metrics, "eval_epoch": current_epoch})
        print(f"Evaluation metrics logged: {eval_metrics}")
        return eval_metrics

def main(train_sequences, test_sequences, val_sequences, batch_size, truncation=False):
    if not truncation:
        # 不截断时为防止内存不足，使用较小 batch size
        batch_size = 1
        gradient_accumulation_steps = 64
    else:
        gradient_accumulation_steps = max(1, 64 // batch_size)
    
    # 构造数据集
    train_dataset = Dataset.from_dict({"text": train_sequences})
    test_dataset = Dataset.from_dict({"text": test_sequences})
    eval_dataset = Dataset.from_dict({"text": val_sequences})

    tokenize_fn = partial(tokenize_function, do_truncate=truncation)
    train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    test_dataset = test_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    eval_dataset = eval_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # 模型配置与构造（此处为小型 Llama 模型示例）
    config = LlamaConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=256,
        num_hidden_layers=8,
        num_attention_heads=4,
        intermediate_size=512,
        max_position_embeddings=512,
        use_cache=True,
    )
    model = LlamaForCausalLM(config)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.resize_token_embeddings(len(tokenizer))

    trunc_status = "trunc" if truncation else "no_trunc"
    wandb.init(project="small_llama_profam", name=f"small_llama_profam_{trunc_status}_test")

    training_args = TrainingArguments(
        output_dir=f"./llama_amino_model_{trunc_status}",
        num_train_epochs=1000,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=2e-3,
        report_to=["wandb"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
    )

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=[
            EpochMetricsCallback(),
            EarlyStoppingAndCheckpointCallback(patience=25, metric="eval_loss", mode="min")
        ]
    )

    trainer.train()

    eval_results = trainer.evaluate()
    print("Validation set results:", eval_results)
    test_results = trainer.evaluate(test_dataset)
    print("Test set results:", test_results)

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