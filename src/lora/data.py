import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


def get_banking77_dataloaders(config, tokenizer=None):
    """
    Load Banking77 dataset and return DataLoaders for generative fine-tuning.
    """
    dataset = load_dataset("banking77")

    # Get class names
    label_names = dataset["train"].features["label"].names

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    # GPT-2 needs a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        texts = examples["text"]
        labels = [label_names[lbl] for lbl in examples["label"]]

        # Create prompts and full sequences
        # Format: "Query: {text}\nIntent: {label}"
        # We remove the trailing space in prompts for better GPT-2 tokenization prefix consistency
        prompts = [f"Query: {t}\nIntent:" for t in texts]
        full_texts = [
            f"Query: {t}\nIntent: {lbl} ###{tokenizer.eos_token}"
            for t, lbl in zip(texts, labels)
        ]

        # Tokenize full sequences
        tokenized = tokenizer(
            full_texts,
            padding="max_length",
            truncation=True,
            max_length=config.max_length,
            return_tensors="pt",
        )

        # Create labels for Causal LM (masking prompt tokens)
        batch_labels = []
        for i in range(len(full_texts)):
            # Tokenize only the prompt (without trailing space) to know its length
            prompt_tokens = tokenizer(prompts[i], add_special_tokens=False)
            prompt_len = len(prompt_tokens["input_ids"])

            # The full sequence labels
            labels_ids = tokenized["input_ids"][i].clone()

            # Mask the prompt tokens and the padding tokens
            # We mask up to prompt_len. Since prompts[i] ends at ':',
            # the next token is likely ' label' (with a leading space)
            labels_ids[:prompt_len] = -100

            # Mask padding tokens (where input_id == pad_token_id)
            labels_ids[tokenized["input_ids"][i] == tokenizer.pad_token_id] = -100

            batch_labels.append(labels_ids)

        tokenized["labels"] = torch.stack(batch_labels)
        return tokenized

    # We need to use .map with remove_columns because we are adding new columns and changing format
    tokenized_datasets = dataset.map(
        tokenize_function, batched=True, remove_columns=dataset["train"].column_names
    )

    tokenized_datasets.set_format("torch")

    train_dataloader = DataLoader(
        tokenized_datasets["train"], shuffle=True, batch_size=config.batch_size
    )
    test_dataloader = DataLoader(
        tokenized_datasets["test"], batch_size=config.batch_size
    )

    return train_dataloader, test_dataloader, tokenizer, label_names
