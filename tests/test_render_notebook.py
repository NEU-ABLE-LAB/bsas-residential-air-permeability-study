"""Exercise native documentation export and preservation of prior results."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("nbconvert")
nbformat = pytest.importorskip("nbformat")
BeautifulSoup = pytest.importorskip("bs4").BeautifulSoup

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/render_notebook.py"
spec = importlib.util.spec_from_file_location("render_notebook", SCRIPT)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


@pytest.fixture
def exported_notebook(tmp_path, monkeypatch):
    notebook_path = tmp_path / "input.ipynb"
    output_path = tmp_path / "docs/analysis.md"
    monkeypatch.setattr(renderer, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("RENDER_TEST_FILE_ONLY", raising=False)
    monkeypatch.setenv("RENDER_TEST_SHELL_ONLY", "inherited")
    monkeypatch.setenv("RENDER_TEST_PRECEDENCE", "from shell")
    (tmp_path / ".env").write_text(
        "RENDER_TEST_FILE_ONLY='from file'\n"
        "RENDER_TEST_PRECEDENCE='from file'\n",
        encoding="utf-8",
    )
    # The repository's .env must be found independently of the caller's cwd.
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    monkeypatch.chdir(caller_dir)
    (tmp_path / "marker.txt").write_text("working directory", encoding="utf-8")
    code = "\n".join(
        [
            "import os",
            "import sys",
            "from pathlib import Path",
            "import pandas as pd",
            "import ipywidgets as widgets",
            "from IPython.display import HTML, Markdown, display",
            "import matplotlib.pyplot as plt",
            "from itables.widget import ITable",
            "from itba_infiltration_calcs.display.selection import ResultSelector",
            f"assert sys.executable == {sys.executable!r}",
            'assert os.environ["RENDER_TEST_FILE_ONLY"] == "from file"',
            'assert os.environ["RENDER_TEST_SHELL_ONLY"] == "inherited"',
            'assert os.environ["RENDER_TEST_PRECEDENCE"] == "from shell"',
            'assert Path("marker.txt").read_text() == "working directory"',
            "assert hidden_setup == 42",
            'table = ITable(pd.DataFrame({"value": [1, 2]}))',
            'selector = ResultSelector([("ABCD", "Closed"), ("ABCD", "Open"), ("EFGH", None)])',
            'display(selector.view({"ABCD": table}))',
            'display(selector.view({"ABCD": widgets.Label("Building result")}))',
            'print("Rendered output")',
            'display(Markdown("| Value | Units |\\n| --- | --- |\\n| $V$ | $m^3$ |"))',
            'display(HTML("<p>HTML output</p>"))',
            "plt.plot([0, 1], [0, 1])",
            "plt.show()",
        ]
    )
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("# Export example"),
            nbformat.v4.new_markdown_cell(
                "Hidden Markdown", metadata={"tags": ["hide-cell-in-docs"]}
            ),
            nbformat.v4.new_code_cell(
                'hidden_setup = 42\nprint("Hidden output")',
                metadata={"tags": ["hide-cell-in-docs"]},
            ),
            nbformat.v4.new_markdown_cell("## Results\n\n### Building\n\n$x$"),
            nbformat.v4.new_code_cell(
                code,
                outputs=[
                    nbformat.v4.new_output("stream", text="STALE_OUTPUT")
                ],
            ),
            nbformat.v4.new_markdown_cell("## Results\n\nAfter the outputs."),
        ]
    )
    nbformat.write(notebook, notebook_path)
    original = notebook_path.read_bytes()

    renderer.render_notebook(
        notebook_path, output_path, working_dir=tmp_path, timeout=60
    )
    return notebook_path, output_path, original


def test_export_captures_widgets_and_preserves_notebook(exported_notebook):
    notebook_path, output_path, original = exported_notebook
    markdown = output_path.read_text(encoding="utf-8")
    assert notebook_path.read_bytes() == original
    assert "STALE_OUTPUT" not in markdown
    assert "# Export example" in markdown
    assert "Hidden Markdown" not in markdown
    assert "Hidden output" not in markdown
    assert "### Building" in markdown
    assert "import matplotlib" not in markdown
    assert "data:image/png;base64," in markdown
    assert "| Value | Units |" in markdown
    assert markdown.index("Rendered output") < markdown.index("HTML output")
    assert markdown.index("HTML output") < markdown.index("After the outputs")
    soup = BeautifulSoup(markdown, "html.parser")
    assert not soup.select("iframe, html, head, body, style, .jp-InputArea")
    assert "Rendered output" in soup.get_text()
    state_script = soup.find(
        "script", type="application/vnd.jupyter.widget-state+json"
    ).string
    # Raw HTML tokens in AnyWidget's JS can make browsers swallow </script>
    # into this element, even though BeautifulSoup can parse the same export.
    assert "<" not in state_script
    state = json.loads(state_script)["state"]
    views = soup.find_all(
        "script", type="application/vnd.jupyter.widget-view+json"
    )
    assert views
    assert all(json.loads(view.string)["model_id"] in state for view in views)
    dropdowns = [
        key
        for key, model in state.items()
        if model["model_name"] == "DropdownModel"
    ]
    stacks = [
        key
        for key, model in state.items()
        if model["model_name"] == "StackModel"
    ]
    links = [
        model["state"]
        for model in state.values()
        if model["model_name"] == "DirectionalLinkModel"
    ]
    assert len(dropdowns) == 1 and len(stacks) == len(links) == 2
    assert all(
        link["source"] == ["IPY_MODEL_" + dropdowns[0], "index"]
        for link in links
    )
    assert {link["target"][0] for link in links} == {
        "IPY_MODEL_" + key for key in stacks
    }
    assert not any(
        model["model_name"] == "TabModel" for model in state.values()
    )
    assert any(
        model["model_module"] == "anywidget" and model["state"]["_esm"]
        for model in state.values()
    )
    assert not list(output_path.parent.glob("*.tmp"))


def test_zensical_build_has_native_content_and_outline(exported_notebook):
    _, output_path, _ = exported_notebook
    config = output_path.parent.parent / "zensical.toml"
    config.write_text(
        """[project]
site_name = "Notebook export test"
docs_dir = "docs"
site_dir = "site"
nav = [{ "Analysis" = "analysis.md" }]
[project.markdown_extensions]
attr_list = {}
md_in_html = {}
tables = {}
toc.permalink = true
pymdownx.arithmatex.generic = true
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "zensical", "build", "--strict", "--clean"],
        cwd=config.parent,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    html = (config.parent / "site/analysis/index.html").read_text(
        encoding="utf-8"
    )
    soup = BeautifulSoup(html, "html.parser")
    article = soup.select_one("article.md-content__inner")
    assert (
        article.select_one(".notebook-content h1")
        .get_text()
        .startswith("Export example")
    )
    assert not article.select("iframe, .jp-Notebook, .jp-InputArea")
    assert article.select_one("table td .arithmatex")
    assert article.select_one("img[src^='data:image/png;base64,']")
    assert "HTML output" in article.get_text()
    assert "After the outputs" in article.get_text()
    toc = soup.select_one(".md-sidebar--secondary")
    for anchor in ["results", "building", "results_1"]:
        assert article.find(id=anchor)
        assert toc.find("a", href=f"#{anchor}")
    state = json.loads(
        article.find(
            "script", type="application/vnd.jupyter.widget-state+json"
        ).string
    )["state"]
    source = BeautifulSoup(
        output_path.read_text(encoding="utf-8"), "html.parser"
    )
    original_state = json.loads(
        source.find(
            "script", type="application/vnd.jupyter.widget-state+json"
        ).string
    )["state"]
    assert state == original_state
    for view in article.find_all(
        "script", type="application/vnd.jupyter.widget-view+json"
    ):
        assert json.loads(view.string)["model_id"] in state


@pytest.mark.parametrize("failure", ["execution", "export"])
def test_failure_preserves_previous_page(
    tmp_path, monkeypatch, capsys, failure
):
    notebook_path = tmp_path / "input.ipynb"
    output_path = tmp_path / "analysis.md"
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(
                'raise RuntimeError("execution failed")'
                if failure == "execution"
                else 'print("success")'
            )
        ]
    )
    nbformat.write(notebook, notebook_path)
    original = notebook_path.read_bytes()
    output_path.write_text("previous render", encoding="utf-8")
    monkeypatch.setattr(renderer, "NOTEBOOK_PATH", notebook_path)
    monkeypatch.setattr(renderer, "MARKDOWN_PATH", output_path)
    monkeypatch.setattr(renderer, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    if failure == "export":

        def fail_export(*args, **kwargs):
            raise RuntimeError("export failed")

        monkeypatch.setattr(
            renderer.MarkdownExporter, "from_notebook_node", fail_export
        )

    assert renderer.main() == 1
    assert f"{failure} failed" in capsys.readouterr().err
    assert output_path.read_text(encoding="utf-8") == "previous render"
    assert notebook_path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
