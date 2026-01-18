import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup, AutoModelForSequenceClassification
from tqdm.auto import tqdm
import evaluate
import os
from lora.wrapper import LoRAModelWrapper
from collections import Counter

class LoRATrainer:
    def __init__(self, config, train_dataloader, eval_dataloader, device="cpu"):
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.device = torch.device(device)
        
        # Load base model for sequence classification
        # Banking77 has 77 classes
        self.base_model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name, 
            num_labels=77
        )
        
        # Wrap with LoRA
        self.model = LoRAModelWrapper(self.base_model, config)
        self.model.to(self.device)
        
        # Optimizer - only optimize trainable parameters (LoRA weights + possibly biases/head)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = AdamW(
            trainable_params, 
            lr=config.learning_rate, 
            weight_decay=config.weight_decay
        )
        
        num_training_steps = config.num_epochs * len(train_dataloader)
        self.lr_scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=num_training_steps
        )
        
        self.metric = evaluate.load("accuracy")

    def train(self, evaluate=True, save_checkpoints=True):
        self.model.train()

        if self.config.num_epochs == 0:
            eval_results = self.evaluate()
            print(f"Evaluation: {eval_results}")
            return
        
        for epoch in range(self.config.num_epochs):
            total_loss = 0
            progress_bar = tqdm(
                self.train_dataloader, 
                desc=f"Epoch {epoch+1}/{self.config.num_epochs}"
            )
            
            for batch in progress_bar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                outputs = self.model(**batch)
                loss = outputs.loss
                
                loss.backward()
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()
                
                total_loss += loss.item()
                progress_bar.set_postfix({"loss": loss.item()})
            
            avg_loss = total_loss / len(self.train_dataloader)
            print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")
            
            # Evaluation
            if evaluate:
                eval_results = self.evaluate()
                print(f"Epoch {epoch+1} Evaluation: {eval_results}")
            
            # Save checkpoint
            if save_checkpoints:
                self.save_checkpoint(epoch)

    def evaluate(self):
        self.model.eval()
        all_predictions = []
        for batch in tqdm(self.eval_dataloader, desc="Evaluating"):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = self.model(**batch)
            
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)
            all_predictions.extend(predictions.cpu().tolist())
            self.metric.add_batch(predictions=predictions, references=batch["labels"])
        
        # Debugging: check prediction distribution
        # counts = Counter(all_predictions)
        # print(f"Prediction distribution (top 5): {counts.most_common(5)}")
        # print(f"Number of unique classes predicted: {len(counts)}")
        
        return self.metric.compute()

    def save_checkpoint(self, epoch):
        os.makedirs(self.config.output_dir, exist_ok=True)
        checkpoint_path = os.path.join(
            self.config.output_dir, 
            f"checkpoint-epoch-{epoch+1}.pt"
        )
        self.model.save_model(checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")
