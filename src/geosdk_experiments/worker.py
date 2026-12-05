"""Trusted SDK worker for local processes and historical container execution."""

import json
import shutil
import sys
from pathlib import Path


def main():
    request = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/request")
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/outputs")
    sdk = sys.argv[3] if len(sys.argv) > 3 else "/sdk"
    sys.path.insert(0, sdk)
    from geosdk.catalog import Catalog
    from geosdk.models import Graph
    from geosdk.runtime import Executor

    catalog = Catalog.from_file(request / "catalog.json")
    graph = Graph.model_validate_json((request / "graph.json").read_text(encoding="utf-8"))
    report = Executor(catalog).execute(graph, output / "sdk-results")
    from geosdk_experiments.benchmark_evaluation import output_suffix

    if set(report["outputs"]) == {"result"}:
        value = report["outputs"]["result"]
        extension = output_suffix(value["type"])
        shutil.copyfile(output / "sdk-results" / value["path"], output / ("result" + extension))
    else:
        names = {}
        for index, (name, value) in enumerate(report["outputs"].items()):
            filename = f"artifact_{index:02d}" + output_suffix(value["type"])
            shutil.copyfile(output / "sdk-results" / value["path"], output / filename)
            names[name] = filename
        (output / "result.json").write_text(
            json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        json.dumps(
            {"graph_sha256": report["graph_sha256"], "execution_elapsed_s": report["elapsed_s"]}
        )
    )


if __name__ == "__main__":
    main()
