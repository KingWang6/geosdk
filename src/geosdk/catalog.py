import hashlib
import json
from pathlib import Path

from .errors import GeoError
from .models import CatalogDocument


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Catalog:
    def __init__(self, document: CatalogDocument, base_dir: Path):
        self.base_dir = Path(base_dir).resolve()
        self.resources = {}
        for resource in document.resources:
            if resource.id in self.resources:
                raise GeoError("CATALOG", "Duplicate resource id", resource_id=resource.id)
            if (resource.type == "Raster" and resource.raster is None) or (
                resource.type == "Vector" and resource.vector is None
            ):
                raise GeoError("CATALOG", "Resource metadata is required", resource_id=resource.id)
            self.resources[resource.id] = resource

    @classmethod
    def from_file(cls, path):
        path = Path(path).resolve()
        return cls(
            CatalogDocument.model_validate_json(path.read_text(encoding="utf-8")), path.parent
        )

    def get(self, resource_id):
        if resource_id not in self.resources:
            raise GeoError(
                "RESOURCE_UNKNOWN", "Resource is not registered", resource_id=resource_id
            )
        return self.resources[resource_id]

    def path(self, resource_id, verify=True):
        resource = self.get(resource_id)
        path = (self.base_dir / resource.path).resolve()
        if not path.is_file():
            raise GeoError(
                "RESOURCE_MISSING", "Registered resource is unavailable", resource_id=resource_id
            )
        # 首版只接受内容由单文件固定的资源，拒绝会改变读取结果的外置掩膜和辅助文件。
        suffixes = (".msk", ".aux.xml", "-wal", "-shm")
        if any(Path(str(path) + suffix).exists() for suffix in suffixes):
            raise GeoError(
                "RESOURCE_SIDECAR",
                "External masks, auxiliary metadata and active SQLite journals are not supported by single-file snapshots",
                resource_id=resource_id,
            )
        if verify and file_sha256(path) != resource.sha256:
            raise GeoError(
                "RESOURCE_CHANGED",
                "Resource content no longer matches the catalog snapshot",
                resource_id=resource_id,
            )
        return path

    def public_resources(self):
        return [r.model_dump(mode="json", exclude={"path"}) for r in self.resources.values()]

    def snapshot(self):
        payload = json.dumps(self.public_resources(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()
