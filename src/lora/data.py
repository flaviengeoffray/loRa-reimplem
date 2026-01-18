from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch


def get_banking77_dataloaders(config, tokenizer=None):
    """
    Load Banking77 dataset and return DataLoaders.
    """
    dataset = load_dataset("banking77")
    
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        # Ensure pad token exists
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=config.max_length
        )

    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    
    # Remove text column and rename label to labels to match HF expectations
    tokenized_datasets = tokenized_datasets.remove_columns(["text"])
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch")

    train_dataloader = DataLoader(
        tokenized_datasets["train"], 
        shuffle=True, 
        batch_size=config.batch_size
    )
    test_dataloader = DataLoader(
        tokenized_datasets["test"], 
        batch_size=config.batch_size
    )

    return train_dataloader, test_dataloader, tokenizer
