import json
import subprocess
import sys


def command(*args):
    return subprocess.run(
        [sys.executable, "-m", "geosdk.cli", *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_register_compile_execute_and_evaluate_cli(catalog, tmp_path):
    new_catalog = tmp_path / "registered.json"
    for kind, name, source in [
        ("Raster", "demo:image", "image.tif"),
        ("Vector", "demo:zones", "zones.gpkg"),
    ]:
        result = command(
            "register",
            "--catalog",
            new_catalog,
            "--source",
            catalog.base_dir / source,
            "--id",
            name,
            "--type",
            kind,
            "--revision",
            "cli-v1",
        )
        assert result.returncode == 0, result.stdout + result.stderr
    graph = tmp_path / "graph.json"
    result = command(
        "compile",
        "--catalog",
        new_catalog,
        "--source",
        catalog.base_dir / "program.geo.py",
        "--output",
        graph,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "results"
    result = command("execute", "--catalog", new_catalog, "--graph", graph, "--output", output)
    assert result.returncode == 0, result.stdout + result.stderr
    evaluation = tmp_path / "evaluation.json"
    result = command(
        "evaluate-demo",
        "--manifest",
        output / "manifest.json",
        "--expected",
        catalog.base_dir / "expected.json",
        "--zones",
        catalog.base_dir / "zones.gpkg",
        "--output",
        evaluation,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(evaluation.read_text())["correct"]
