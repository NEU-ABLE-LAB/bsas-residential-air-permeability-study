"""Execute the analysis notebook and export its interactive documentation."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import nbformat
from dotenv import load_dotenv
from jupyter_client import KernelManager
from nbclient import NotebookClient
from nbconvert import MarkdownExporter
from traitlets.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "infiltration_calcs.ipynb"
MARKDOWN_PATH = REPO_ROOT / "docs/analysis.md"
TEMPLATE_PATH = Path(__file__).with_name("notebook.md.j2")


def export_notebook(notebook: nbformat.NotebookNode, working_dir: Path) -> str:
    """Keep Markdown native while embedding plots and static widget state."""
    config = Config(
        {
            "ExtractOutputPreprocessor": {"enabled": False},
            "ExtractAttachmentsPreprocessor": {"enabled": False},
            "TagRemovePreprocessor": {
                "enabled": True,
                "remove_cell_tags": {"hide-cell-in-docs"},
            },
            "NbConvertBase": {
                "display_data_priority": [
                    "application/vnd.jupyter.widget-view+json",
                    "text/html",
                    "text/markdown",
                    "image/svg+xml",
                    "image/png",
                    "image/jpeg",
                    "text/latex",
                    "text/plain",
                ]
            },
        }
    )
    exporter = MarkdownExporter(
        config=config,
        raw_template=TEMPLATE_PATH.read_text(encoding="utf-8"),
        exclude_input=True,
        exclude_input_prompt=True,
        exclude_output_prompt=True,
    )
    # AnyWidget bundles contain <!-- and <script tokens. Escape every '<' so
    # JSON cannot enter an HTML script parsing state, including in Markdown.
    # Use multiple lines so attr_list cannot read a JSON object as attributes
    # on the preceding script element inside a markdown="1" container.
    exporter.register_filter(
        "widget_json",
        lambda value: json.dumps(value, indent=2).replace("<", r"\u003c"),
    )
    markdown, _ = exporter.from_notebook_node(
        notebook, resources={"metadata": {"path": str(working_dir)}}
    )
    # nbconvert indents some empty output lines. Keep Markdown hard breaks,
    # while avoiding whitespace-only lines and extra blank lines at EOF.
    lines = (line if line.strip() else "" for line in markdown.splitlines())
    return "\n".join(lines).rstrip() + "\n"


def render_notebook(
    notebook_path: Path,
    output_path: Path,
    *,
    working_dir: Path,
    timeout: int = 600,
) -> None:
    """Export a freshly executed copy, replacing the page only after success."""
    # Fill missing environment variables before the kernel inherits them.
    load_dotenv(REPO_ROOT / ".env", override=False)
    notebook = nbformat.read(notebook_path, as_version=4)
    notebook.metadata.pop("widgets", None)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    # Use this environment even when a user has registered another python3.
    kernel_manager = KernelManager(kernel_name="python3")
    kernel_manager.kernel_spec.argv = [
        sys.executable,
        "-m",
        "ipykernel_launcher",
        "-f",
        "{connection_file}",
    ]
    client = NotebookClient(
        notebook,
        km=kernel_manager,
        timeout=timeout,
        allow_errors=False,
        store_widget_state=True,
        resources={"metadata": {"path": str(working_dir)}},
    )
    client.execute(cleanup_kc=True)

    markdown = export_notebook(notebook, working_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(markdown)
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    """Render the repository notebook; return a failure status on errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="execution timeout per cell in seconds (default: 600)",
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be a positive number of seconds")

    print(f"Executing {NOTEBOOK_PATH.name}...", flush=True)
    try:
        render_notebook(
            NOTEBOOK_PATH,
            MARKDOWN_PATH,
            working_dir=REPO_ROOT,
            timeout=args.timeout,
        )
    except Exception as error:  # noqa: BLE001
        print(f"Notebook rendering failed: {error}", file=sys.stderr)
        return 1
    print(f"Rendered {MARKDOWN_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
