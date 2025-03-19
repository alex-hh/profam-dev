import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

class TrainingModule(pl.LightningModule):
    def __init__(self, model, batch_size):
        super(TrainingModule, self).__init__()
        self.model = model
        self.batch_size = batch_size

        self.val_step_rr_results = []
        self.val_step_pl_results = []
        self.test_step_output = {'pred': [], "label": []}

    def training_step(self, batch, batch_idx):
        outputs = self.model(**batch)
        loss = outputs.loss

        metrics = self.calculate_metrics(outputs.logits, batch["labels"])
        record_dict = {"loss":loss.item(), **metrics}
        self._logger(record_dict, "train")

        return loss
    
    def validation_step(self, batch, batch_idx):
        outputs = self.model(**batch)
        loss = outputs.loss

        metrics = self.calculate_metrics(outputs.logits, batch["labels"])
        record_dict = {"loss":loss.item(), **metrics}
        self._logger(record_dict, "val")
        # self.val_step_rr_results.append(metrics["rr"])
        # self.val_step_pl_results.append(metrics["pl"])
        return loss
    
    # def on_validation_epoch_end(self):
        
    #     val_epoch_avg_rr_result =  sum(self.val_step_rr_results)/len(self.val_step_rr_results)
    #     val_epoch_avg_pl_result =  sum(self.val_step_pl_results)/len(self.val_step_pl_results)
    #     self.log("val_rr_epoch", val_epoch_avg_rr_result)
    #     self.log("val_pl_epoch", val_epoch_avg_pl_result)
    #     self.val_step_rr_results.clear()
    #     self.val_step_pl_results.clear()
    
    def test_step(self, batch, batch_idx):
        outputs = self.model(**batch)

        pred = outputs.logits.detach().cpu().numpy()
        labels = batch["labels"].detach().cpu().numpy()

        self.test_step_output['pred'].append(pred)
        self.test_step_output['label'].append(labels)
        # return {"pred": pred, "label": label}
        
    def on_test_epoch_end(self):
        self.test_step_output['pred'] = [torch.tensor(pred) for pred in self.test_step_output['pred']]
        self.test_step_output['label'] = [torch.tensor(label) for label in self.test_step_output['label']]

        test_preds = torch.cat(self.test_step_output['pred'], dim=0)
        test_labels = torch.cat(self.test_step_output['label'], dim=0)

        self.test_step_output.clear()

        self.test_result =  {'test_preds': test_preds, 'test_labels': test_labels}
    
    def _logger(self, record_dict, dclass):
        for k,v in record_dict.items():
            name = f"{dclass}_{k}"
            self.log(name, v, 
            on_step = False,
            on_epoch= True,
            prog_bar = True,
            batch_size = self.batch_size
            )
    
    def configure_optimizers(self):
        
        optimizer_dict = {
                "adam": torch.optim.Adam,
                "adamw": torch.optim.AdamW
        }

        schedule_dict = {
                "reduce": torch.optim.lr_scheduler.ReduceLROnPlateau,
                "cosine": torch.optim.lr_scheduler.CosineAnnealingLR,
                "steplr": torch.optim.lr_scheduler.StepLR,

        }

        optimizer = optimizer_dict["adamw"](self.model.parameters
        (), lr=2e-3)

        lrs = "cosine"
        
        if lrs:
            schedule_params = {}
            if lrs == "reduce":
                schedule_params = {"mode": "min", "factor": 0.1, "patience": 10}
            elif lrs == "cosine":
                schedule_params = {"T_max": 50, "eta_min": 0}
            elif lrs == "steplr":
                schedule_params = {"step_size": 30, "gamma": 0.1}
            
            scheduler = schedule_dict[lrs](optimizer, **schedule_params)

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        
        return {"optimizer": optimizer}

    def calculate_metrics(self, logits, labels):
        
        predictions = torch.argmax(logits, dim=-1)

        mask = labels != -100  # ignore pad part
        correct_predictions = (predictions[mask] == labels[mask]).float()
        recovery_rate = correct_predictions.mean()

        loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction="mean")
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))

        perplexity = torch.exp(loss).item()

        return {
            "pl": perplexity,
            "rr": recovery_rate.item()
        }