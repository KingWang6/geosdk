import json
import sys
from pathlib import Path

from .catalog import Catalog
from .errors import GeoError
from .models import Graph
from .runtime import Executor


def main():
    root = Path(sys.argv[1]).resolve()
    try:
        catalog = Catalog.from_file(root / "catalog.json")
        graph = Graph.model_validate_json((root / "graph.json").read_text(encoding="utf-8"))
        payload = {"result": Executor(catalog).execute(graph, root / "outputs")}
        code = 0
    except Exception as exc:
        error = (
            exc.as_dict() if isinstance(exc, GeoError) else {"code": "WORKER", "message": str(exc)}
        )
        payload, code = {"error": error}, 1
    (root / "worker-result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
