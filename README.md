
A practical reimplementation of the **Low-Rank Adaptation (LoRA)** paper for efficient fine-tuning of Large Language Models. This project focuses on fine-tuning `distilgpt2` on the **Banking77** dataset.

## 🚀 Getting Started

### Prerequisites

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repository
git clone <repository-url>
cd lora-reimplementation

# Create environment and install dependencies
uv sync
```

### Main Run Command

To start the training process with the default configuration:

```bash
uv run -m lora.main train -c configs/banking77_lora.yaml
```

## 🛠️ Configuration

Training parameters are managed via YAML files in the `configs/` directory. You can override the number of epochs directly from the CLI:

```bash
uv run -m lora.main train -c configs/banking77_lora.yaml --epochs 5
```

## 🎮 Inference and Demo

You can run inference on a single prompt or run a demo comparing predictions with labels.

### Single Inference
```bash
uv run -m lora.main inference -p outputs/banking77/checkpoint-epoch-5.pt -q "How do I change my PIN?"
```

### Demo Mode
```bash
uv run -m lora.main demo -p outputs/banking77/checkpoint-epoch-5.pt -n 5
```

## 📂 Project Structure

- `src/lora/`: Core source code.
  - `layers.py`: LoRA layer implementations (Linear, Embedding, etc.).
  - `wrapper.py`: Model wrapper for LoRA injection.
  - `inference.py`: Streaming inference and demo logic.
  - `trainer.py`: Custom training loop and evaluation.
  - `data.py`: Dataset preparation for Banking77.
  - `config.py`: Configuration management.
- `configs/`: YAML configuration files.
- `notebook/`: Exploratory Jupyter notebooks.
- `outputs/`: Saved checkpoints and training logs.

## 📊 Dataset

We use **Banking77**, which contains 13,083 customer service queries across 77 intent categories. It is particularly challenging due to many fine-grained, overlapping classes.
