from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from lora.config import LoRAConfig
from lora.data import get_banking77_dataloaders
from lora.trainer import LoRATrainer

app = typer.Typer(help="LoRA Re-implementation CLI", rich_markup_mode="rich")
console = Console()


@app.command()
def train(
    config_path: Path = typer.Option(
        "configs/banking77_lora.yaml",
        "--config",
        "-c",
        help="Path to the YAML configuration file",
    ),
    epochs: Optional[int] = typer.Option(
        None, help="Number of training epochs (overrides config)"
    ),
):
    """
    [bold green]Train[/bold green] a model using LoRA with the specified configuration.
    """
    if not config_path.exists():
        console.print(
            f"[bold red]Error:[/bold red] Configuration file {config_path} not found."
        )
        raise typer.Exit(code=1)

    try:
        config = LoRAConfig.from_yaml(config_path)
    except Exception as e:
        console.print(f"[bold red]Error loading config:[/bold red] {e}")
        raise typer.Exit(code=1)

    # Display configuration
    table = Table(
        title="LoRA Configuration", show_header=True, header_style="bold magenta"
    )
    table.add_column("Parameter", style="dim")
    table.add_column("Value")

    for key, value in asdict(config).items():
        table.add_row(key, str(value))

    console.print(
        Panel(table, title="[bold blue]Training Setup[/bold blue]", expand=False)
    )

    if epochs is not None:
        config.num_epochs = epochs

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    console.print(
        f"\n[bold yellow]Starting training on {device} for {config.num_epochs} epochs...[/bold yellow]"
    )

    # Load data
    console.print("[blue]Loading Banking77 dataset...[/blue]")
    train_dl, test_dl, tokenizer, label_names = get_banking77_dataloaders(config)

    # Initialize trainer
    trainer = LoRATrainer(
        config=config,
        train_dataloader=train_dl,
        eval_dataloader=test_dl,
        device=device,
        label_names=label_names,
    )

    # Start training
    trainer.train()

    console.print("[bold green]Training complete![/bold green]")


@app.command()
def inference(
    checkpoint: Path = typer.Option(
        ..., "--checkpoint", "-p", help="Path to the LoRA checkpoint"
    ),
    config_path: Path = typer.Option(
        "configs/banking77_lora.yaml", "--config", "-c", help="Path to the config file"
    ),
    prompt: str = typer.Option(..., "--prompt", "-q", help="The prompt for inference"),
):
    """
    [bold green]Run inference[/bold green] on a single prompt.
    """
    from lora.inference import LoRAInference

    infer = LoRAInference(checkpoint, config_path)
    infer.generate_streaming(prompt)


@app.command()
def demo(
    checkpoint: Path = typer.Option(
        ..., "--checkpoint", "-p", help="Path to the LoRA checkpoint"
    ),
    config_path: Path = typer.Option(
        "configs/banking77_lora.yaml", "--config", "-c", help="Path to the config file"
    ),
    num_samples: int = typer.Option(5, "--num-samples", "-n", help="Number of samples"),
):
    """
    [bold yellow]Run demo[/bold yellow] comparing model predictions with labels.
    """
    from lora.config import LoRAConfig
    from lora.data import get_banking77_dataloaders
    from lora.inference import LoRAInference

    config = LoRAConfig.from_yaml(config_path)
    _, test_dl, _, _ = get_banking77_dataloaders(config)

    infer = LoRAInference(checkpoint, config_path)
    infer.run_demo(test_dl, num_samples)


if __name__ == "__main__":
    app()
