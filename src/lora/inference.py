import time
import sys
import torch
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from transformers import AutoModelForCausalLM, AutoTokenizer
from lora.wrapper import LoRAModelWrapper
from lora.config import LoRAConfig

console = Console()

class LoRAInference:
    def __init__(self, checkpoint_path, config_path=None, device=None):
        if device is None:
            self.device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        else:
            self.device = torch.device(device)

        if config_path:
            self.config = LoRAConfig.from_yaml(config_path)
        else:
            # Try to find config in the same directory as checkpoint or use default
            self.config = LoRAConfig()

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(self.config.model_name)
        self.model = LoRAModelWrapper(base_model, self.config)
        self.model.load_model(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()

    def generate_streaming(self, prompt, max_new_tokens=32):
        """Generates text in a streaming fashion."""
        # Simple prompt format consistent with training
        full_prompt = f"Query: {prompt}\nIntent:"
        input_ids = self.tokenizer.encode(full_prompt, return_tensors="pt").to(self.device)
        
        # Sanity check: verify if weights are actually loaded (not all zeros)
        # We check one of the LoRA layers
        has_lora_weights = False
        for m in self.model.modules():
            if hasattr(m, "lora_B"):
                if torch.any(m.lora_B != 0):
                    has_lora_weights = True
                    break
        
        if not has_lora_weights:
            console.print("[yellow]Warning: LoRA weights appear to be all zeros. Inference might be incorrect.[/yellow]")

        generated_ids = input_ids
        
        console.print(f"[bold cyan]Query:[/bold cyan] {prompt}")
        console.print(f"[bold green]Predicted Intent:[/bold green] ", end="")
        
        current_text = ""
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                outputs = self.model(input_ids=generated_ids)
                next_token_logits = outputs.logits[:, -1, :]
                
                # Temperature/Top-K could be added here, but demo uses beam search/greedy
                next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
                
                generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)
                
                new_token = self.tokenizer.decode(next_token_id[0], skip_special_tokens=False)
                
                # Check for stop sequence or end of line
                if "###" in new_token or self.tokenizer.eos_token_id == next_token_id.item():
                    break
                
                # If we encounter a newline and already have content, stop
                if "\n" in new_token and current_text.strip():
                     break
                    
                print(new_token, end="", flush=True)
                time.sleep(0.02) # Add a small delay for "streaming" effect
                current_text += new_token
                
        print("\n")
        return current_text.strip()

    def run_demo(self, test_dataloader, num_samples=5):
        """Runs a demo comparing predictions with labels on random samples."""
        console.print(Panel("[bold yellow]LoRA Inference Demo[/bold yellow]", subtitle="Streaming mode"))
        
        # Collect all samples from the dataloader for random selection
        all_samples = []
        for batch in test_dataloader:
            input_ids = batch["input_ids"]
            labels = batch["labels"]
            for i in range(input_ids.shape[0]):
                all_samples.append({
                    "input_ids": input_ids[i],
                    "labels": labels[i]
                })

        import random
        selected_samples = random.sample(all_samples, min(num_samples, len(all_samples)))
        
        for sample in selected_samples:
            input_ids = sample["input_ids"]
            labels = sample["labels"]
            
            # Extract original prompt and label
            label_indices = (labels != -100).nonzero()
            if len(label_indices) == 0:
                continue

            prompt_end_idx = label_indices[0].item()
            prompt_ids = input_ids[:prompt_end_idx]
            prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
            
            # Clean up prompt text (remove "Query: " prefix if present)
            if "Query: " in prompt_text:
                prompt_text = prompt_text.split("Query: ")[-1].split("\n")[0].strip()
            
            ref_label_ids = labels[labels != -100]
            ref_text = self.tokenizer.decode(ref_label_ids, skip_special_tokens=True).strip()
            if " ###" in ref_text:
                ref_text = ref_text.split(" ###")[0].strip()

            # Generate
            predicted = self.generate_streaming(prompt_text)
            
            # Compare
            is_correct = predicted.lower() == ref_text.lower()
            status = "[bold green]MATCH[/bold green]" if is_correct else "[bold red]MISMATCH[/bold red]"
            
            console.print(f"[bold blue]Expected Intent:[/bold blue] {ref_text}")
            console.print(f"Result: {status}")
            console.print("-" * 40)
            
            time.sleep(1)
