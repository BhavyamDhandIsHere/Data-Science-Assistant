"""Interactive Rich + Typer CLI runner for the Autonomous Data Science Assistant."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from .inspector import load_dataframe
from .llm import LLMConfig
from .orchestrator import AssistantOrchestrator
from .samples import SAMPLE_DESCRIPTIONS, ensure_sample_csvs, load_sample_dataset
from .state import (
    CategoricalEncodingStrategy,
    OutlierStrategy,
    ScalingStrategy,
    TaskType,
    WorkflowStage,
)

app = typer.Typer(
    name="adsa",
    help="Autonomous Data Science Assistant CLI with human approval gates.",
    add_completion=False,
)
console = Console()


def _gate_prompt(gate_name: str, auto_approve: bool) -> str:
    """Prompt the user for an action at an approval gate.

    Displays a prompt with three options: approve (a), edit (e), or reject (r).
    In non-interactive mode (auto_approve=True), automatically approves.

    Args:
        gate_name: The human-readable name of the gate being prompted for,
            displayed in the prompt to inform the user of the decision point.
        auto_approve: If True, skip the prompt and automatically return "a"
            (approve), useful for scripting or batch mode.

    Returns:
        str: The user's choice as a single character: "a" (approve), "e" (edit),
            or "r" (reject).
    """
    if auto_approve:
        console.print(f"[green]Auto-approved:[/green] {gate_name}")
        return "a"
    choice = Prompt.ask(
        f"\n[bold yellow]{gate_name}[/bold yellow] — Choose action",
        choices=["a", "e", "r"],
        default="a",
        show_choices=True,
    )
    return choice


@app.command("samples")
def list_samples() -> None:
    """List built-in sample datasets and materialize CSVs in ./data.

    Retrieves the built-in sample datasets (customer_churn, housing_prices,
    breast_cancer, diabetes), downloads or reuses the CSV files, and displays
    a formatted table of available samples with their descriptions and paths.
    This command also ensures the ./data directory exists and contains the
    required sample files.

    Returns:
        None: Output is printed directly to the console.
    """
    paths = ensure_sample_csvs(Path("data"))
    table = Table(title="Available Sample Datasets")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Description")
    table.add_column("CSV Path", style="green")
    for name, desc in SAMPLE_DESCRIPTIONS.items():
        csv_p = str(paths.get(name, "-"))
        table.add_row(name, desc, csv_p)
    console.print(table)


@app.command("run")
def run_assistant(
    data: Optional[Path] = typer.Option(
        None, "--data", "-d", help="Path to CSV, TSV, Parquet, or JSON dataset."
    ),
    sample: Optional[str] = typer.Option(
        None,
        "--sample",
        "-s",
        help="Built-in sample dataset (customer_churn, housing_prices, breast_cancer, diabetes).",
    ),
    target: Optional[str] = typer.Option(
        None, "--target", "-t", help="Optional target column override."
    ),
    output_dir: Path = typer.Option(
        Path("outputs"), "--output-dir", "-o", help="Root directory for reports & model artifacts."
    ),
    auto_approve: bool = typer.Option(
        False, "--auto-approve", help="Automatically approve all gates (non-interactive mode)."
    ),
) -> None:
    """Run the human-in-the-loop Autonomous Data Science Assistant workflow.

    Executes the complete end-to-end data science workflow with interactive
    human approval gates (or auto-approval mode). The workflow consists of:
    1. Inspect: Profile the dataset and suggest problem framing
    2. Preprocess: Generate a preprocessing plan with feature engineering
    3. Train: Fit multiple candidate models and compare performance
    4. Report: Generate Markdown and HTML reports with the champion model

    Args:
        data: Path to a local dataset file (CSV, TSV, Parquet, or JSON).
            Mutually exclusive with --sample.
        sample: Name of a built-in sample dataset. If neither --data nor --sample
            is provided, defaults to "customer_churn".
        target: Optional name of the target column to use instead of the
            automated suggestion from data inspection.
        output_dir: Root directory where reports, model artifacts, and charts
            will be saved. Defaults to "./outputs".
        auto_approve: If True, skip all interactive gates and automatically
            approve all decisions with the default options.

    Returns:
        None: Results are printed to console and artifacts are written to disk.

    Raises:
        typer.Exit: Raised with code 1 if any gate is rejected by the user,
            terminating the workflow early.
    """
    if data is None and sample is None:
        sample = "customer_churn"
        console.print(
            "[dim]No --data or --sample provided; defaulting to built-in 'customer_churn'.[/dim]"
        )

    if data is not None:
        df = load_dataframe(data)
        dataset_name = data.stem
        source_path = str(data)
    else:
        assert sample is not None
        df, default_tgt = load_sample_dataset(sample)
        dataset_name = sample
        source_path = f"sample://{sample}"
        target = target or default_tgt

    orch = AssistantOrchestrator(
        df=df,
        dataset_name=dataset_name,
        source_path=source_path,
        output_root=output_dir,
        llm_config=LLMConfig.from_env(),
    )

    console.print(
        Panel.fit(
            f"[bold cyan]Autonomous Data Science Assistant[/bold cyan]\n"
            f"Dataset: [bold]{dataset_name}[/bold] ({df.shape[0]} rows × {df.shape[1]} cols)\n"
            f"Run ID: [dim]{orch.session.run_id}[/dim]",
            border_style="cyan",
        )
    )

    # Stage 1: Inspect
    session = orch.start_inspection(target_override=target)
    profile = session.dataset_profile
    framing = session.problem_framing
    assert profile is not None and framing is not None

    col_table = Table(title="Dataset Inspection Profile")
    col_table.add_column("Column", style="cyan")
    col_table.add_column("Kind")
    col_table.add_column("Missing %", justify="right")
    col_table.add_column("Unique", justify="right")
    col_table.add_column("Outliers %", justify="right")
    col_table.add_column("Skew", justify="right")
    for c in profile.columns:
        col_table.add_row(
            c.name,
            c.inferred_kind.value,
            f"{c.missing_pct:.1f}%",
            str(c.unique_count),
            f"{c.iqr_outlier_pct:.1f}%",
            f"{c.skewness:.2f}" if c.skewness is not None else "-",
        )
    console.print(col_table)
    if profile.warnings:
        console.print("[bold yellow]Warnings:[/bold yellow]")
        for w in profile.warnings[:10]:
            console.print(f"  • {w}")

    console.print(
        f"\n[bold]Proposed Framing:[/bold] target=[cyan]{framing.target_column}[/cyan], "
        f"task=[cyan]{framing.task_type.value}[/cyan], "
        f"ignored={framing.ignored_columns}, metric=[cyan]{framing.primary_metric}[/cyan]"
    )

    # Gate 1
    g1 = _gate_prompt("Gate 1 (Problem Framing) [a=approve, e=edit, r=reject]", auto_approve)
    if g1 == "r":
        orch.approve_problem_framing(approve=False)
        console.print("[red]Aborted at Gate 1.[/red]")
        raise typer.Exit(code=1)
    if g1 == "e":
        new_tgt = Prompt.ask("Target column", default=framing.target_column)
        new_task = Prompt.ask(
            "Task type", choices=["classification", "regression"], default=framing.task_type.value
        )
        ign_str = Prompt.ask(
            "Ignored columns (comma-separated)",
            default=",".join(framing.ignored_columns),
        )
        ignored = [x.strip() for x in ign_str.split(",") if x.strip()]
        framing = framing.model_copy(
            update={
                "target_column": new_tgt,
                "task_type": TaskType(new_task),
                "ignored_columns": ignored,
                "primary_metric": "f1_weighted" if new_task == "classification" else "r2",
            }
        )
    session = orch.approve_problem_framing(framing, approve=True)

    # Gate 2: Preprocessing
    plan = session.preprocessing_plan
    assert plan is not None
    console.print("\n[bold]Proposed Preprocessing Plan:[/bold]")
    for r in plan.rationale:
        console.print(f"  • {r}")
    console.print(
        f"  drop_duplicates={plan.drop_duplicates}, drop_columns={plan.drop_columns}, "
        f"outliers={plan.outlier_strategy.value}, scaling={plan.scaling.value}, "
        f"encoding={plan.categorical_encoding.value}, test_size={plan.test_size:.0%}, cv={plan.cv_folds}"
    )

    g2 = _gate_prompt("Gate 2 (Preprocessing Plan) [a=approve, e=edit, r=reject]", auto_approve)
    if g2 == "r":
        orch.approve_preprocessing_plan(approve=False)
        console.print("[red]Aborted at Gate 2.[/red]")
        raise typer.Exit(code=1)
    if g2 == "e":
        drop_dups = Confirm.ask("Drop duplicates?", default=plan.drop_duplicates)
        out_s = Prompt.ask("Outlier strategy", choices=["none", "iqr_clip"], default=plan.outlier_strategy.value)
        sc_s = Prompt.ask("Scaling", choices=["standard", "robust", "minmax", "none"], default=plan.scaling.value)
        enc_s = Prompt.ask("Encoding", choices=["onehot", "ordinal"], default=plan.categorical_encoding.value)
        plan = plan.model_copy(
            update={
                "drop_duplicates": drop_dups,
                "outlier_strategy": OutlierStrategy(out_s),
                "scaling": ScalingStrategy(sc_s),
                "categorical_encoding": CategoricalEncodingStrategy(enc_s),
            }
        )
    session = orch.approve_preprocessing_plan(plan, approve=True)

    # Gate 3: Candidate Models
    candidates = list(session.model_candidates)
    cand_table = Table(title="Proposed Candidate Models")
    cand_table.add_column("Model ID", style="cyan")
    cand_table.add_column("Display Name")
    cand_table.add_column("Enabled")
    cand_table.add_column("Rationale")
    for c in candidates:
        cand_table.add_row(c.model_id, c.display_name, str(c.enabled), c.rationale)
    console.print(cand_table)

    g3 = _gate_prompt("Gate 3 (Candidate Models) [a=approve, e=edit, r=reject]", auto_approve)
    if g3 == "r":
        orch.approve_and_train_models(approve=False)
        console.print("[red]Aborted at Gate 3.[/red]")
        raise typer.Exit(code=1)
    if g3 == "e":
        new_cands = []
        for c in candidates:
            en = Confirm.ask(f"Enable {c.display_name}?", default=c.enabled)
            new_cands.append(c.model_copy(update={"enabled": en}))
        candidates = new_cands

    console.print("\n[bold cyan]Training candidate models...[/bold cyan]")
    session = orch.approve_and_train_models(
        candidates,
        approve=True,
        progress_callback=lambda i, n, name: console.print(f"  [{i}/{n}] Training {name}..."),
    )

    # Gate 4: Compare & Approve Report
    res_table = Table(title="Model Comparison Results")
    res_table.add_column("Rank", justify="right")
    res_table.add_column("Model", style="cyan")
    res_table.add_column("CV Mean", justify="right")
    res_table.add_column("Primary Metric", justify="right", style="green")
    res_table.add_column("Time (s)", justify="right")
    res_table.add_column("Note")
    for idx, r in enumerate(session.training_results, start=1):
        if r.error:
            res_table.add_row(str(idx), r.display_name, "-", "ERR", f"{r.train_time_sec:.2f}", r.error)
        else:
            cv_s = f"{r.cv_score_mean:.4f}" if r.cv_score_mean is not None else "-"
            res_table.add_row(
                str(idx),
                r.display_name,
                cv_s,
                f"{r.primary_metric_name}={r.primary_metric_value:.4f}",
                f"{r.train_time_sec:.2f}",
                "Recommended" if r.model_id == session.recommended_model_id else "",
            )
    console.print(res_table)

    chosen_id = session.recommended_model_id
    g4 = _gate_prompt("Gate 4 (Champion & Report) [a=approve, e=edit, r=reject]", auto_approve)
    if g4 == "r":
        orch.approve_and_generate_report(approve=False)
        console.print("[red]Aborted at Gate 4.[/red]")
        raise typer.Exit(code=1)
    if g4 == "e":
        valid_ids = [r.model_id for r in session.training_results if not r.error]
        chosen_id = Prompt.ask("Select champion model_id", choices=valid_ids, default=chosen_id)

    session = orch.approve_and_generate_report(selected_model_id=chosen_id, approve=True)
    assert session.stage == WorkflowStage.COMPLETED and session.artifacts is not None

    console.print(
        Panel.fit(
            f"[bold green]Report Generated Successfully![/bold green]\n"
            f"Champion: [bold]{session.artifacts.chosen_model_name}[/bold]\n"
            f"Markdown: {session.artifacts.report_markdown_path}\n"
            f"HTML:     {session.artifacts.report_html_path}\n"
            f"Model:    {session.artifacts.model_bundle_path}",
            border_style="green",
        )
    )


if __name__ == "__main__":
    app()
