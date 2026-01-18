import typer
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from pathlib import Path
from lora.config import LoRAConfig
from lora.data import get_banking77_dataloaders
from lora.trainer import LoRATrainer
from dataclasses import asdict
import torch

app = typer.Typer(
    help="LoRA Re-implementation CLI",
    rich_markup_mode="rich"
)
console = Console()

@app.command()
def train(
    config_path: Path = typer.Option(
        ..., "--config", "-c", help="Path to the YAML configuration file"
    ),
    epochs: Optional[int] = typer.Option(None, help="Number of training epochs (overrides config)"),
    device: str = typer.Option("mps", help="Device to use for training (cuda, mps, cpu)")
):
    """
    [bold green]Train[/bold green] a model using LoRA with the specified configuration.
    """
    if not config_path.exists():
        console.print(f"[bold red]Error:[/bold red] Configuration file {config_path} not found.")
        raise typer.Exit(code=1)

    try:
        config = LoRAConfig.from_yaml(config_path)
    except Exception as e:
        console.print(f"[bold red]Error loading config:[/bold red] {e}")
        raise typer.Exit(code=1)

    # Display configuration
    table = Table(title="LoRA Configuration", show_header=True, header_style="bold magenta")
    table.add_column("Parameter", style="dim")
    table.add_column("Value")

    for key, value in asdict(config).items():
        table.add_row(key, str(value))

    console.print(Panel(table, title="[bold blue]Training Setup[/bold blue]", expand=False))
    
    if epochs is not None:
        config.num_epochs = epochs
    
    console.print(f"\n[bold yellow]Starting training on {device} for {config.num_epochs} epochs...[/bold yellow]")
     
    # Load data
    console.print("[blue]Loading Banking77 dataset...[/blue]")
    train_dl, test_dl, tokenizer = get_banking77_dataloaders(config)
    
    # Initialize trainer
    trainer = LoRATrainer(
        config=config,
        train_dataloader=train_dl,
        eval_dataloader=test_dl,
        device=device
    )
    
    # Start training
    trainer.train()
    
    console.print("[bold green]Training complete![/bold green]")

@app.command()
def validate_config(
    config_path: Path = typer.Argument(..., help="Path to the YAML configuration file")
):
    """
    [bold yellow]Validate[/bold yellow] a LoRA YAML configuration file.
    """
    if not config_path.exists():
        console.print(f"[bold red]Error:[/bold red] Configuration file {config_path} not found.")
        raise typer.Exit(code=1)

    try:
        config = LoRAConfig.from_yaml(config_path)
        console.print(f"[bold green]Success:[/bold green] Configuration file {config_path} is valid.")
        
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("Parameter")
        table.add_column("Value")
        for key, value in asdict(config).items():
            table.add_row(key, str(value))
        console.print(table)
        
    except Exception as e:
        console.print(f"[bold red]Invalid config:[/bold red] {e}")
        raise typer.Exit(code=1)

if __name__ == "__main__":
    app()
