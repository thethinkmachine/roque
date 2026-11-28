import typer
from rich import print

from .config import load_backbones, load_config
from .evaluate import evaluate as run_evaluation
from .train import train as run_training

app = typer.Typer(no_args_is_help=True, help="ROQUE model-routing research CLI")


@app.command("validate")
def validate(config: str = "configs/default.yaml"):
    cfg = load_config(config)
    print(f"[green]Valid configuration[/green]: {len(cfg.routing.candidates)} candidates")


@app.command("backbones")
def backbones(path: str = "configs/backbones.yaml"):
    """List candidate encoders to benchmark. This is a shortlist, not a ranking."""
    for item in load_backbones(path):
        print(f"{item.id}: {item.role}")


@app.command("train")
def train_cmd(
    config: str = "configs/default.yaml",
    data: str = typer.Option(...),
    output: str = "artifacts/run",
):
    report = run_training(load_config(config), data, output)
    print(report)


@app.command("evaluate")
def evaluate_cmd(
    checkpoint: str = typer.Option(...),
    data: str = typer.Option(...),
    output: str = "artifacts/evaluation.json",
):
    print(run_evaluation(checkpoint, data, output))


@app.command("serve")
def serve_cmd(host: str = "0.0.0.0", port: int = 8000, checkpoint: str = "artifacts/best.pt"):
    import os

    import uvicorn

    os.environ["ROQUE_CHECKPOINT"] = checkpoint
    uvicorn.run("roque.api:app", host=host, port=port)
