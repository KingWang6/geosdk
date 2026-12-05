import ast
import subprocess
import sys

import pytest

from geosdk import GeoError, GeoProgram
from geosdk.demo import PROGRAM, native_graph
from geosdk.language import compile_source


def test_native_sdk_does_not_need_ast(monkeypatch):
    monkeypatch.setattr(ast, "parse", lambda *a, **k: pytest.fail("SDK called AST parser"))
    assert native_graph().nodes


def test_sdk_does_not_import_gis_or_open_resources():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from geosdk import GeoProgram; p=GeoProgram(); p.compile(p.raster('does-not-exist').select('B8')); assert 'rasterio' not in sys.modules; assert 'geopandas' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_native_and_text_graph_are_identical():
    assert native_graph().canonical_json() == compile_source(PROGRAM).canonical_json()


@pytest.mark.parametrize(
    "source",
    [
        "import os\nresult = geo.raster('x')",
        "result = __import__('os').system('echo bad')",
        "result = geo.__class__()",
        "result = geo.raster('x').program.raster('y')",
        "result = geo.raster('x').select(*['B8'])",
        "result = geo.raster('x', **{})",
        "result = geo.raster((lambda: 'x')())",
        "result = [geo.raster('x') for x in []]",
        "for x in []:\n    result = geo.raster('x')",
        "geo = geo.raster('x')",
        "_x = geo.raster('x')\nresult=_x",
        "x = x.select('B8')\nresult=x",
        "result = missing.select('B8')",
        "result = geo.raster('x').compile()",
        "x = geo.raster('x')\nx.foo = 1\nresult=x",
        "result = geo.raster('x') + 1",
        "result = geo.raster('x').add(True)",
        "result = 3",
    ],
)
def test_rejects_out_of_language_programs(source):
    with pytest.raises(GeoError):
        compile_source(source)


def test_rejected_text_has_no_side_effect(tmp_path):
    sentinel = tmp_path / "should-not-exist"
    with pytest.raises(GeoError):
        compile_source(f"open({str(sentinel)!r}, 'w').write('bad')\nresult = geo.raster('x')")
    assert not sentinel.exists()


def test_ownership_and_pruning():
    a, b = GeoProgram(), GeoProgram()
    image = a.raster("x")
    with pytest.raises(GeoError, match="this GeoProgram"):
        image.add(b.raster("y"))
    a.raster("unused")
    graph = a.compile(image.select("B8"))
    assert [r.id for r in graph.resources] == ["x"]
    assert len(graph.nodes) == 2


def test_reassignment_preserves_old_expression_and_matches_native_graph():
    source = """x = geo.raster("x")
original = x
x = x.select("B8")
result = original.select("B4").add(x)
"""
    p = GeoProgram()
    original = p.raster("x")
    selected = original.select("B8")
    native = p.compile(original.select("B4").add(selected))
    assert compile_source(source).canonical_json() == native.canonical_json()


def test_result_can_be_rebound_and_rhs_uses_previous_binding():
    from geosdk.validation import validate_graph

    source = """result = geo.raster("x").select("B8")
result = result.add(result)
result = result.rename("sum")
"""
    graph = validate_graph(compile_source(source))
    add = next(n for n in graph.nodes if n.operator == "geo:raster.add:v1")
    assert add.inputs["image"] == add.inputs["other"]
    assert add.inputs["image"].ref != add.id
    assert graph.nodes[-1].params["names"] == ["sum"]


def test_rebinding_discards_only_unreachable_graph_nodes():
    graph = compile_source("""x = geo.raster("unused")
x = geo.raster("kept")
result = x
""")
    assert [r.id for r in graph.resources] == ["kept"]
    assert len(graph.nodes) == 1
