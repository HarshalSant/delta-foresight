from __future__ import annotations

import json
import sys

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="foresight")
def cli():
    """
    Delta Foresight — query your Delta table's future.

    \b
    Examples:
      foresight predict --table catalog.schema.daily_sales --as-of 2026-09-01
      foresight fingerprint --table catalog.schema.daily_sales
      foresight serve
    """


@cli.command()
@click.option("--table", "-t", required=True, help="Delta table path or Unity Catalog reference")
@click.option("--time-column", "-c", default="date", show_default=True, help="Datetime column name")
@click.option("--target-columns", "-T", multiple=True, help="Columns to forecast (repeatable)")
@click.option("--as-of", "-a", default=None, help="Target future date (ISO format: 2026-09-01)")
@click.option("--horizon-days", "-h", default=None, type=int, help="Days ahead to forecast")
@click.option("--confidence", "-C", default=0.90, show_default=True, type=float, help="Confidence level")
@click.option("--output", "-o", default=None, help="Output Delta table path to materialize forecast")
@click.option("--format", "fmt", default="table", type=click.Choice(["table", "json", "csv"]), show_default=True)
def predict(table, time_column, target_columns, as_of, horizon_days, confidence, output, fmt):
    """Generate a probabilistic forecast for a Delta table."""
    from delta_foresight.foresight import DeltaForesight

    if not as_of and not horizon_days:
        console.print("[red]Error:[/red] Provide --as-of or --horizon-days")
        sys.exit(1)

    with console.status(f"[bold green]Fitting Delta Foresight on [cyan]{table}[/cyan]..."):
        try:
            df = DeltaForesight(
                table=table,
                time_column=time_column,
                target_columns=list(target_columns) or None,
            )
            df.fit()
        except Exception as exc:
            console.print(f"[red]Fit failed:[/red] {exc}")
            sys.exit(1)

    with console.status("[bold green]Generating forecast..."):
        try:
            result = df.predict(
                as_of=as_of,
                horizon_days=horizon_days,
                confidence=confidence,
            )
        except Exception as exc:
            console.print(f"[red]Predict failed:[/red] {exc}")
            sys.exit(1)

    if output:
        with console.status(f"[bold green]Materializing to [cyan]{output}[/cyan]..."):
            df.materialize(output)
        console.print(f"[green]✓[/green] Forecast materialized to [cyan]{output}[/cyan]")

    _print_result(result, fmt, df.forecastable_columns, confidence)


@cli.command()
@click.option("--table", "-t", required=True, help="Delta table path or Unity Catalog reference")
@click.option("--time-column", "-c", default="date", show_default=True)
@click.option("--format", "fmt", default="table", type=click.Choice(["table", "json"]), show_default=True)
def fingerprint(table, time_column, fmt):
    """Analyse and display the temporal DNA of a Delta table."""
    from delta_foresight.foresight import DeltaForesight

    with console.status(f"[bold green]Extracting fingerprint from [cyan]{table}[/cyan]..."):
        try:
            df = DeltaForesight(table=table, time_column=time_column)
            df.fit()
            fp = df.fingerprint
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")
            sys.exit(1)

    if fmt == "json":
        data = {
            "table": table,
            "freq": fp.freq,
            "history_rows": fp.history_rows,
            "history_start": str(fp.history_start),
            "history_end": str(fp.history_end),
            "forecastable_columns": fp.forecastable_columns,
        }
        click.echo(json.dumps(data, indent=2))
        return

    console.print(f"\n[bold]Temporal Fingerprint:[/bold] [cyan]{table}[/cyan]\n")
    rich_table = Table(show_header=True, header_style="bold magenta")
    rich_table.add_column("Property", style="dim", width=24)
    rich_table.add_column("Value")
    rich_table.add_row("Detected Frequency", fp.freq)
    rich_table.add_row("History Start", str(fp.history_start.date()))
    rich_table.add_row("History End", str(fp.history_end.date()))
    rich_table.add_row("History Rows", str(fp.history_rows))
    rich_table.add_row("Forecastable Columns", ", ".join(fp.forecastable_columns))
    console.print(rich_table)

    col_table = Table(title="Column Fingerprints", show_header=True, header_style="bold blue")
    col_table.add_column("Column")
    col_table.add_column("Mean", justify="right")
    col_table.add_column("Std", justify="right")
    col_table.add_column("Trend", justify="right")
    col_table.add_column("Seasonality", justify="right")
    col_table.add_column("Null %", justify="right")

    for name, cf in fp.columns.items():
        col_table.add_row(
            name,
            f"{cf.mean:.2f}",
            f"{cf.std:.2f}",
            f"{cf.trend_slope:+.4f}/obs",
            f"period={cf.seasonality_period} str={cf.seasonality_strength:.2f}",
            f"{cf.null_rate * 100:.1f}%",
        )
    console.print(col_table)


@cli.command()
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=8080, show_default=True, type=int)
@click.option("--reload", is_flag=True, default=False)
def serve(host, port, reload):
    """Start the Delta Foresight REST API server."""
    try:
        import uvicorn
        console.print(f"[green]Starting Delta Foresight API on http://{host}:{port}[/green]")
        console.print(f"[dim]Docs: http://{host}:{port}/docs[/dim]")
        uvicorn.run("delta_foresight.api.app:app", host=host, port=port, reload=reload)
    except ImportError:
        console.print("[red]uvicorn not installed. Run: pip install uvicorn[/red]")
        sys.exit(1)


def _print_result(result, fmt, cols, confidence):
    conf_pct = int(confidence * 100)
    if fmt == "json":
        click.echo(result.to_json(orient="records", date_format="iso", indent=2))
        return
    if fmt == "csv":
        click.echo(result.to_csv(index=False))
        return

    console.print(f"\n[bold]Forecast (confidence={confidence:.0%})[/bold]\n")
    rich_table = Table(show_header=True, header_style="bold green")
    rich_table.add_column("Date", style="dim")
    for col in cols:
        rich_table.add_column(f"{col}_forecast", justify="right")
        rich_table.add_column(f"[{conf_pct}% CI]", justify="right", style="dim")

    for _, row in result.head(20).iterrows():
        cells = [str(row["ds"])[:10]]
        for col in cols:
            if f"{col}_forecast" not in result.columns:
                continue
            forecast_val = f"{row[f'{col}_forecast']:.2f}"
            lower = row.get(f"{col}_lower_{conf_pct}", float("nan"))
            upper = row.get(f"{col}_upper_{conf_pct}", float("nan"))
            ci = f"{lower:.2f}–{upper:.2f}"
            cells.extend([forecast_val, ci])
        rich_table.add_row(*cells)

    console.print(rich_table)
    if len(result) > 20:
        console.print(f"[dim]... {len(result) - 20} more rows[/dim]")
