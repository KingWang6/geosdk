"""Trusted worker for the function-oriented immediate-execution Python baseline."""

import json
import runpy
import sys
from pathlib import Path


def main():
    request = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    sdk = Path(sys.argv[3]).resolve()
    sys.path.insert(0, str(sdk))

    from geosdk.catalog import Catalog
    from geosdk.eager import FunctionalGIS

    catalog = Catalog.from_file(request / "catalog.json")
    gis = FunctionalGIS(catalog)
    namespace = runpy.run_path(
        str(request / "program.py"),
        init_globals=gis.namespace(),
    )
    if "result" not in namespace:
        raise RuntimeError("The functional Python program must assign its final object to 'result'.")

    result = namespace["result"]
    target = output / ("result" + gis.output_suffix(result))
    report = gis.write_result(result, target)
    print(
        json.dumps(
            {
                "execution_mode": report["execution_mode"],
                "execution_elapsed_s": report["elapsed_s"],
                "operation_count": len(report["trace"]),
            }
        )
    )


if __name__ == "__main__":
    main()
