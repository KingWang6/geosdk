import pytest

from geosdk import GeoError, GeoProgram, Graph
from geosdk.demo import native_graph
from geosdk.models import NodeRef
from geosdk.validation import validate_graph


def test_json_roundtrip_and_default_normalization(catalog):
    graph = Graph.model_validate_json(native_graph().model_dump_json())
    validated = validate_graph(graph, catalog)
    assert all(r.revision == "synthetic-v1" for r in validated.resources)
    assert validate_graph(validated, catalog).digest() == validated.digest()


@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda g: g["nodes"][0].update(operator="geo:unknown:v1"), "UNKNOWN_OPERATION"),
        (lambda g: g["nodes"][0].update(output_type="Vector"), "OUTPUT_TYPE"),
        (lambda g: g["nodes"][0]["params"].update(path="secret.tif"), "PARAMETER"),
        (lambda g: g["resources"][0].update(revision="outdated"), "RESOURCE_REVISION"),
        (
            lambda g: g["nodes"][2]["inputs"].update(image={"kind": "node", "ref": "missing"}),
            "NODE_REFERENCE",
        ),
        (
            lambda g: g["nodes"][2]["inputs"].update(image={"kind": "node", "ref": "n2"}),
            "INPUT_TYPE",
        ),
        (
            lambda g: g["nodes"][2]["inputs"].update(image={"kind": "node", "ref": "n3"}),
            "GRAPH_CYCLE",
        ),
        (lambda g: g["nodes"].append(g["nodes"][0].copy()), "NODE_DUPLICATE"),
    ],
)
def test_rejects_tampered_direct_json(catalog, mutation, code):
    payload = native_graph().model_dump(mode="json")
    mutation(payload)
    with pytest.raises(GeoError) as error:
        validate_graph(Graph.model_validate(payload), catalog)
    assert error.value.code == code


def test_data_dependent_errors_are_not_compiler_policy(catalog, tmp_path):
    from geosdk.runtime import Executor

    geo = GeoProgram()
    graph = validate_graph(geo.compile(geo.raster("demo:image").select("imaginary")), catalog)
    with pytest.raises(GeoError) as error:
        Executor(catalog).execute(graph, tmp_path / "missing-band")
    assert error.value.code == "EXECUTION"
    geo = GeoProgram()
    graph = validate_graph(
        geo.compile(geo.vector("demo:zones").reproject("EPSG:4326").buffer(50.0)), catalog
    )
    assert graph.nodes[-1].operator == "geo:vector.buffer:v2"


def test_output_path_names_are_not_filesystem_paths(catalog, tmp_path):
    from geosdk.runtime import Executor

    geo = GeoProgram()
    graph = geo.compile({"../../escape": geo.raster("demo:image").select("B8")})
    result = Executor(catalog).execute(graph, tmp_path / "output")
    assert result["outputs"]["../../escape"]["path"] == "output_0.tif"


def test_multiple_outputs_keep_shared_nodes():
    geo = GeoProgram()
    image = geo.raster("x")
    graph = geo.compile({"a": image.select("A"), "b": image.select("B")})
    assert len(graph.nodes) == 3
    assert graph.outputs["a"] == NodeRef(ref="n2")


def test_pinned_content_hash_cannot_be_rebound(catalog):
    graph = validate_graph(native_graph(), catalog)
    assert all(r.sha256 is not None for r in graph.resources)
    changed = graph.model_dump(mode="json")
    changed["resources"][0]["sha256"] = "0" * 64
    with pytest.raises(GeoError) as error:
        validate_graph(Graph.model_validate(changed), catalog)
    assert error.value.code == "RESOURCE_REVISION"


def test_crs_and_grid_are_not_preflight_rejection_rules(catalog):
    from geosdk.models import RasterMetadata

    resource = catalog.get("demo:image")
    metadata = resource.raster.model_dump()
    metadata["transform"][2] += 0.5
    catalog.resources["shifted"] = resource.model_copy(
        update={"id": "shifted", "raster": RasterMetadata(**metadata)}
    )
    geo = GeoProgram()
    graph = validate_graph(
        geo.compile(geo.raster("demo:image").add(geo.raster("shifted"))), catalog
    )
    assert graph.nodes[-1].operator == "geo:raster.add:v1"
    geo = GeoProgram()
    graph = validate_graph(
        geo.compile(geo.raster("demo:image").clip(geo.vector("demo:zones").reproject("EPSG:4326"))),
        catalog,
    )
    assert graph.nodes[-1].operator == "geo:raster.clip:v1"
