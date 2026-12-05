from graphlib import CycleError, TopologicalSorter

from pydantic import ValidationError

from .errors import GeoError
from .models import Graph, Node, ResourceUse
from .registry import operation


def validate_graph(graph: Graph, catalog=None) -> Graph:
    """重新检查不可信 JSON 图，返回物化默认参数与资源版本的独立图。"""
    nodes = {}
    declarations = {}
    for resource in graph.resources:
        if resource.id in declarations:
            raise GeoError(
                "RESOURCE_DUPLICATE", "Duplicate resource declaration", resource_id=resource.id
            )
        declarations[resource.id] = resource
    normalized = {}
    used_resources = set()
    for node in graph.nodes:
        if node.id in nodes:
            raise GeoError("NODE_DUPLICATE", "Duplicate node id", node_id=node.id)
        nodes[node.id] = node
    for node in graph.nodes:
        op = operation(node.operator)
        required = set(op.inputs) - set(op.optional_inputs)
        if not required <= set(node.inputs) or set(node.inputs) - set(op.inputs):
            raise GeoError("INPUT_SLOTS", "Unexpected or missing input slots", node_id=node.id)
        if node.output_type != op.output:
            raise GeoError(
                "OUTPUT_TYPE", "Declared output type does not match operation", node_id=node.id
            )
        for name, ref in node.inputs.items():
            upstream = nodes.get(ref.ref)
            if upstream is None:
                raise GeoError(
                    "NODE_REFERENCE",
                    "Input references unknown node",
                    node_id=node.id,
                    reference=ref.ref,
                )
            if upstream.output_type != op.inputs[name]:
                raise GeoError(
                    "INPUT_TYPE", "Input reference has the wrong type", node_id=node.id, input=name
                )
        try:
            params = op.params.model_validate(node.params).model_dump(mode="json")
        except ValidationError as exc:
            raise GeoError(
                "PARAMETER",
                "Invalid graph parameters",
                node_id=node.id,
                errors=exc.errors(include_url=False, include_input=False, include_context=False),
            ) from exc
        if node.operator in ("geo:raster.load:v1", "geo:vector.load:v1"):
            rid = params["resource_id"]
            decl = declarations.get(rid)
            if decl is None or decl.type != op.output:
                raise GeoError(
                    "RESOURCE_TYPE",
                    "Resource declaration is absent or has wrong type",
                    resource_id=rid,
                )
            if catalog:
                actual = catalog.get(rid)
                if actual.type != op.output:
                    raise GeoError(
                        "RESOURCE_TYPE", "Catalog resource has wrong type", resource_id=rid
                    )
                if decl.revision is not None and decl.revision != actual.revision:
                    raise GeoError(
                        "RESOURCE_REVISION", "Graph resource revision is stale", resource_id=rid
                    )
                if decl.sha256 is not None and decl.sha256 != actual.sha256:
                    raise GeoError(
                        "RESOURCE_REVISION", "Graph resource fingerprint is stale", resource_id=rid
                    )
                declarations[rid] = ResourceUse(
                    id=rid, type=op.output, revision=actual.revision, sha256=actual.sha256
                )
            used_resources.add(rid)
        if node.operator.split(":")[1] in (
            "raster.add",
            "raster.subtract",
            "raster.multiply",
            "raster.divide",
            "raster.compare",
        ):
            if ("other" in node.inputs) == (params["scalar"] is not None):
                raise GeoError(
                    "PARAMETER", "Provide exactly one other raster or scalar", node_id=node.id
                )
        if "names" in params:
            names = params["names"]
            if any(not name.strip() for name in names) or len(names) != len(set(names)):
                raise GeoError("PARAMETER", "Names must be nonempty and unique", node_id=node.id)
        if "statistics" in params and len(params["statistics"]) != len(set(params["statistics"])):
            raise GeoError("PARAMETER", "Statistics must be unique", node_id=node.id)
        normalized[node.id] = Node(
            id=node.id,
            operator=node.operator,
            inputs=node.inputs,
            params=params,
            output_type=node.output_type,
        )
    if set(declarations) != used_resources:
        raise GeoError("RESOURCE_UNUSED", "Every declared resource must be used")
    for ref in graph.outputs.values():
        if ref.ref not in nodes:
            raise GeoError("OUTPUT", "Output references an unknown node")
    try:
        order = list(
            TopologicalSorter(
                {key: sorted(v.ref for v in nodes[key].inputs.values()) for key in sorted(nodes)}
            ).static_order()
        )
    except CycleError as exc:
        raise GeoError("GRAPH_CYCLE", "Graph must be acyclic") from exc
    reachable = set()

    def include(key):
        if key not in reachable:
            reachable.add(key)
            for ref in nodes[key].inputs.values():
                include(ref.ref)

    for ref in graph.outputs.values():
        include(ref.ref)
    if reachable != set(nodes):
        raise GeoError("GRAPH_UNUSED", "Graph contains nodes not reachable from outputs")
    return Graph(
        resources=[declarations[k] for k in sorted(declarations)],
        nodes=[normalized[k] for k in order],
        outputs=graph.outputs,
    )
