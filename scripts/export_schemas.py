"""从实际契约导出图、资源和操作说明，避免手工维护副本。"""

import json
from pathlib import Path

from geosdk.language import language_description
from geosdk.models import CatalogDocument, Graph
from geosdk.registry import capabilities

root = Path(__file__).resolve().parents[1] / "schemas"
root.mkdir(exist_ok=True)
for name, value in {
    "graph-v1.schema.json": Graph.model_json_schema(),
    "catalog-v1.schema.json": CatalogDocument.model_json_schema(),
    "operations-v1.json": capabilities(),
    "language-v1.json": language_description(),
}.items():
    (root / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
