import os
import sys

import evaluate
import torch
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from lora.wrapper import LoRAModelWrapper


class LoRATrainer:
    def __init__(
        self,
        config,
        train_dataloader,
        eval_dataloader,
        device="cpu",
        label_names=None,
        use_lora=True,
    ):
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.device = torch.device(device)
        self.label_names = label_names
        self.use_lora = use_lora

        # Load base model for causal LM
        self.base_model = AutoModelForCausalLM.from_pretrained(config.model_name)
        self.base_model.loss_type = config.loss_type

        # Ensure pad token exists for generation
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.base_model.config.pad_token_id = self.base_model.config.eos_token_id

        # Wrap with LoRA if requested
        if self.use_lora:
            self.model = LoRAModelWrapper(self.base_model, config)
        else:
            self.model = self.base_model
            # Ensure all gradients are enabled for full fine-tuning
            for param in self.model.parameters():
                param.requires_grad = True

        self.model.to(self.device)

        # Optimizer - only optimize trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = AdamW(
            trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay
        )

        num_training_steps = config.num_epochs * len(train_dataloader)
        self.lr_scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=num_training_steps,
        )

        self.metric_accuracy = evaluate.load("accuracy")
        self.metric_precision = evaluate.load("precision")
        self.metric_recall = evaluate.load("recall")
        self.metric_f1 = evaluate.load("f1")

        # TensorBoard logging
        from datetime import datetime

        run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
        suffix = "lora" if use_lora else "full_ft"
        self.writer = SummaryWriter(
            log_dir=os.path.join(config.output_dir, "runs", f"{run_name}_{suffix}")
        )


    def _get_memory_usage(self):
        """Returns memory usage in MB"""
        if self.device.type == "cuda":
            return torch.cuda.memory_allocated(self.device) / 1024 / 1024
        elif self.device.type == "mps":
            return torch.mps.current_allocated_memory() / 1024 / 1024
        else:
            return 0.0

    def train(self, evaluate=True):
        # Baseline evaluation
        if evaluate:
            eval_results = self.evaluate()
            print(f"Baseline Evaluation: {eval_results}", flush=True)

        memory_history = []  # Track memory usage during training

        for epoch in range(self.config.num_epochs):
            self.model.train()

            total_loss = 0

            # Use context manager for proper closing
            with tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch + 1}/{self.config.num_epochs}",
            ) as progress_bar:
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

                    # Log training loss
                    global_step = epoch * len(self.train_dataloader) + progress_bar.n
                    self.writer.add_scalar("Train/Loss", loss.item(), global_step)
                    
                    # Track memory usage
                    mem_usage = self._get_memory_usage()
                    memory_history.append({
                        "step": global_step,
                        "memory_mb": mem_usage
                    })

            avg_loss = total_loss / len(self.train_dataloader)
            print(f"Epoch {epoch + 1} Average Loss: {avg_loss:.4f}", flush=True)

            # Evaluation
            if evaluate:
                eval_results = self.evaluate()
                print(f"Epoch {epoch + 1} Evaluation: {eval_results}", flush=True)

                # Log metrics
                for key, value in eval_results.items():
                    self.writer.add_scalar(f"Eval/{key.capitalize()}", value, epoch + 1)
            self.writer.flush()

        # Save checkpoint
        self.save_checkpoint(epoch)
        
        # Return memory history for visualization
        return memory_history

    def evaluate(self):
        self.model.eval()
        all_predictions = []
        all_references = []

        # Access the underlying HF model for generation
        if self.use_lora:
            generation_model = self.model.model
        else:
            generation_model = self.model

        with tqdm(self.eval_dataloader, desc="Evaluating") as pbar:
            for batch in pbar:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"]

                # Find where the prompt ends and labels start
                for i in range(input_ids.shape[0]):
                    # Find the first non -100 token in labels for this sequence
                    label_indices = (labels[i] != -100).nonzero()
                    if len(label_indices) == 0:
                        continue

                    prompt_end_idx = label_indices[0].item()
                    prompt_ids = input_ids[i : i + 1, :prompt_end_idx]
                    prompt_mask = attention_mask[i : i + 1, :prompt_end_idx]

                    with torch.no_grad():
                        generated_ids = generation_model.generate(
                            input_ids=prompt_ids,
                            attention_mask=prompt_mask,
                            max_new_tokens=24,  # Banking77 labels are mostly short
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.tokenizer.eos_token_id,
                            do_sample=False,
                        )

                    # Decode only the NEW tokens
                    generated_text = self.tokenizer.decode(
                        generated_ids[0][prompt_ids.shape[1] :],
                        skip_special_tokens=True,
                    ).strip()

                    # Cleanup: take the text before our custom delimiter
                    if " ###" in generated_text:
                        generated_text = generated_text.split(" ###")[0].strip()
                    else:
                        # Fallback for when the model hasn't learned the delimiter yet
                        generated_text = (
                            generated_text.split("\n")[0]
                            .split("Query:")[0]
                            .split("Intent:")[0]
                            .strip()
                        )

                    # Decode the reference label
                    ref_label_ids = labels[i][labels[i] != -100]
                    ref_text = self.tokenizer.decode(
                        ref_label_ids, skip_special_tokens=True
                    ).strip()
                    if " ###" in ref_text:
                        ref_text = ref_text.split(" ###")[0].strip()

                    all_predictions.append(generated_text)
                    all_references.append(ref_text)

        # Calculate metrics
        unique_labels = sorted(list(set(all_predictions + all_references)))
        label2id = {label: i for i, label in enumerate(unique_labels)}

        pred_ids = [label2id[p] for p in all_predictions]
        ref_ids = [label2id[r] for r in all_references]

        accuracy = self.metric_accuracy.compute(
            predictions=pred_ids, references=ref_ids
        )["accuracy"]
        precision = self.metric_precision.compute(
            predictions=pred_ids,
            references=ref_ids,
            average="weighted",
            zero_division=0,
        )["precision"]
        recall = self.metric_recall.compute(
            predictions=pred_ids,
            references=ref_ids,
            average="weighted",
            zero_division=0,
        )["recall"]
        f1 = self.metric_f1.compute(
            predictions=pred_ids, references=ref_ids, average="weighted"
        )["f1"]

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def save_checkpoint(self, epoch):
        os.makedirs(self.config.output_dir, exist_ok=True)
        checkpoint_path = os.path.join(
            self.config.output_dir, f"checkpoint-epoch-{epoch + 1}.pt"
        )

        if self.use_lora:
            self.model.save_model(checkpoint_path)
            print(f"Saved LoRA weights to {checkpoint_path}")
        else:
            # For full fine-tuning, save like LoRA for fair size comparison
            torch.save(self.model.state_dict(), checkpoint_path)
            print(f"Saved Full Model weights to {checkpoint_path}")

        sys.stdout.flush()
