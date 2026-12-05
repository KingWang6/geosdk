"""Trusted worker for the eager high-level Python baseline."""

import runpy
import sys
from pathlib import Path


def main():
    request = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    sdk = Path(sys.argv[3]).resolve()
    sys.path.insert(0, str(sdk))

    from geosdk.catalog import Catalog
    from geosdk.eager import EagerGeoProgram

    catalog = Catalog.from_file(request / "catalog.json")
    geo = EagerGeoProgram(catalog)
    namespace = runpy.run_path(str(request / "program.py"), init_globals={"geo": geo})
    if "result" not in namespace:
        raise RuntimeError("The eager Python program must assign its final result to 'result'.")

    suffix_by_type = {"Raster": ".tif", "Vector": ".gpkg", "Table": ".json"}
    result = namespace["result"]
    if isinstance(result, dict):
        suffix = ".json"
    else:
        suffix = suffix_by_type.get(result.type)
        if suffix is None:
            raise RuntimeError("Unsupported eager output type.")

    report = geo.execute(result, output / ("result" + suffix))
    print(
        __import__("json").dumps(
            {
                "execution_mode": report["execution_mode"],
                "execution_elapsed_s": report["elapsed_s"],
                "operation_count": len(report["trace"]),
            }
        )
    )


if __name__ == "__main__":
    main()
