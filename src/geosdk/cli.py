import argparse
import json
import os
import sys
from pathlib import Path

from .errors import GeoError


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _register(args):
    from .catalog import file_sha256
    from .models import CatalogDocument, Resource
    from .runtime import describe_raster, describe_vector

    source = Path(args.source).resolve()
    catalog_path = Path(args.catalog).resolve()
    if not source.is_file():
        raise GeoError("RESOURCE_MISSING", "Source file does not exist")
    allowed = {"Raster": {".tif", ".tiff"}, "Vector": {".gpkg", ".geojson"}}
    if source.suffix.lower() not in allowed[args.type]:
        raise GeoError(
            "FORMAT", "First version supports self-contained GeoTIFF, GeoPackage and GeoJSON"
        )
    doc = (
        CatalogDocument.model_validate_json(catalog_path.read_text(encoding="utf-8"))
        if catalog_path.exists()
        else CatalogDocument(resources=[])
    )
    if any(r.id == args.id for r in doc.resources):
        raise GeoError("RESOURCE_DUPLICATE", "Resource id already exists; use a new versioned id")
    resource = Resource(
        id=args.id,
        type=args.type,
        revision=args.revision,
        path=str(source),
        sha256=file_sha256(source),
        raster=describe_raster(source) if args.type == "Raster" else None,
        vector=describe_vector(source) if args.type == "Vector" else None,
    )
    updated = CatalogDocument(resources=[*doc.resources, resource])
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    emit(
        {
            "catalog": str(catalog_path),
            "resource": resource.model_dump(mode="json", exclude={"path"}),
        }
    )


def run(args):
    from .catalog import Catalog
    from .language import compile_source
    from .models import Graph
    from .validation import validate_graph

    if args.command == "experiment":
        from .experiment import ExperimentConfig, create_plan, run_plan, summarize
        from .experiment_bundle import prepare_bundle

        if args.experiment_command == "prepare":
            value = prepare_bundle(args.pilot, args.output)
        elif args.experiment_command == "plan":
            config = ExperimentConfig(
                base_url=args.base_url,
                model=args.model,
                key_env=args.key_env,
                repetitions=args.repetitions,
                max_repairs=args.max_repairs,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                model_timeout_s=args.timeout,
                execution_timeout_s=args.execution_timeout,
                image=args.image,
                arms=args.arms,
                order_seed=args.order_seed,
                execution_backend=args.backend,
                python_executable=args.python,
            )
            value = create_plan(args.bundle, args.output, config)
        elif args.experiment_command == "run":
            value = run_plan(args.plan)
        elif args.experiment_command == "doctor":
            from .experiment_execution import DockerExecutor, LocalExecutor

            value = (
                LocalExecutor(args.python).preflight()
                if args.backend == "local"
                else DockerExecutor(args.image).preflight()
            )
        else:
            value = summarize(args.plan)
        emit(value)
        if args.experiment_command == "run" and any(
            v["infrastructure_errors"] or v["pending_or_interrupted"]
            for v in value["arms"].values()
        ):
            return 2
        return 0

    if args.command == "register":
        return _register(args)
    if args.command == "evaluate-demo":
        from .evaluation import evaluate_demo

        manifest_path = Path(args.manifest).resolve()
        report = evaluate_demo(
            json.loads(manifest_path.read_text(encoding="utf-8")),
            manifest_path.parent,
            args.expected,
            args.zones,
        )
        output = Path(args.output)
        if output.exists():
            raise GeoError("OUTPUT_EXISTS", "Evaluation file already exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        emit(report)
        return 0 if report["correct"] else 1
    if args.command == "demo":
        from .demo import PROGRAM, create_demo, native_graph
        from .evaluation import evaluate_demo
        from .runtime import Executor

        root = Path(args.directory).resolve()
        catalog = Catalog.from_file(create_demo(root / "data"))
        parsed = compile_source(PROGRAM)
        if parsed.canonical_json() != native_graph().canonical_json():
            raise GeoError("COMPILER_MISMATCH", "Native SDK and restricted compiler graphs differ")
        manifest = Executor(catalog).execute(parsed, root / "results")
        evaluation = evaluate_demo(
            manifest,
            root / "results",
            root / "data" / "expected.json",
            root / "data" / "zones.gpkg",
        )
        report = {
            "native_text_graph_equal": True,
            "evaluation": evaluation,
            "manifest": str(root / "results" / "manifest.json"),
        }
        (root / "verification.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        emit(report)
        return 0 if evaluation["correct"] else 1
    if args.command == "serve":
        import uvicorn

        from .service import create_app

        uvicorn.run(create_app(args.catalog, args.jobs_root), host="127.0.0.1", port=args.port)
        return
    catalog = Catalog.from_file(args.catalog)
    if args.command == "compile":
        graph = validate_graph(
            compile_source(Path(args.source).read_text(encoding="utf-8")), catalog
        )
        output = Path(args.output)
        if output.exists():
            raise GeoError("OUTPUT_EXISTS", "Graph output file already exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(graph.model_dump_json(indent=2), encoding="utf-8")
        emit(
            {
                "graph": str(output.resolve()),
                "graph_sha256": graph.digest(),
                "validation_scope": "program_contract_and_graph",
            }
        )
    elif args.command == "execute":
        from .runtime import Executor

        graph = Graph.model_validate_json(Path(args.graph).read_text(encoding="utf-8"))
        emit(Executor(catalog).execute(graph, args.output))
    elif args.command == "generate":
        from .llm import ModelConfig, generate

        root = Path(args.output).resolve()
        if root.exists() and any(root.iterdir()):
            raise GeoError("OUTPUT_EXISTS", "Run directory must be empty")
        root.mkdir(parents=True, exist_ok=True)
        config = ModelConfig(
            args.base_url,
            args.model,
            args.key_env,
            args.timeout,
            args.max_tokens,
            args.reasoning_effort,
        )
        result = generate(
            Path(args.task).read_text(encoding="utf-8"),
            catalog,
            config,
            root / "generation",
            args.max_repairs,
        )
        report = {"attempts": result["attempts"], "graph_sha256": result["graph"].digest()}
        if args.execute:
            from .runtime import Executor

            manifest = Executor(catalog).execute(result["graph"], root / "results")
            report["execution"] = {
                "manifest": str(root / "results" / "manifest.json"),
                "outputs": manifest["outputs"],
            }
        (root / "run.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        emit(report)


def parser():
    root = argparse.ArgumentParser(description="Declarative GeoSDK research prototype")
    commands = root.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("experiment", help="Paired Python/SDK pilot experiment entry")
    phases = experiment.add_subparsers(dest="experiment_command", required=True)
    prepare = phases.add_parser(
        "prepare", help="Freeze public task inputs and private reference outputs"
    )
    prepare.add_argument("--pilot", required=True)
    prepare.add_argument("--output", required=True)
    plan = phases.add_parser(
        "plan", help="Prepare exact prompts/order/budget without any model calls"
    )
    plan.add_argument("--bundle", required=True)
    plan.add_argument("--output", required=True)
    plan.add_argument(
        "--base-url", default=os.getenv("GEOSDK_BASE_URL", "http://127.0.0.1:8080/v1")
    )
    plan.add_argument("--model", default=os.getenv("GEOSDK_MODEL", "qwen3.8-flash-next-iq3_s"))
    plan.add_argument("--key-env", default="GEOSDK_API_KEY")
    plan.add_argument("--repetitions", type=int, default=1)
    plan.add_argument("--max-repairs", type=int, default=0)
    plan.add_argument("--max-tokens", type=int, default=128000)
    plan.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh"],
        default=os.getenv("GEOSDK_REASONING_EFFORT", "low"),
    )
    plan.add_argument("--timeout", type=float, default=1800)
    plan.add_argument("--execution-timeout", type=int, default=180)
    plan.add_argument("--image", default="geosdk-experiment:1")
    plan.add_argument("--backend", choices=["local", "docker"], default="local")
    plan.add_argument("--python", default=sys.executable)
    plan.add_argument("--order-seed", type=int, default=20261105)
    plan.add_argument("--arms", choices=["python", "sdk"], nargs="+", default=["python", "sdk"])
    for name in ("run", "summarize"):
        phase = phases.add_parser(name)
        phase.add_argument("--plan", required=True)
    doctor = phases.add_parser("doctor", help="Check GIS execution environment without model calls")
    doctor.add_argument("--image", default="geosdk-experiment:1")
    doctor.add_argument("--backend", choices=["local", "docker"], default="local")
    doctor.add_argument("--python", default=sys.executable)
    demo = commands.add_parser(
        "demo", help="Create and verify a hand-computable synthetic NDVI workflow"
    )
    demo.add_argument("--directory", required=True)
    evaluation = commands.add_parser(
        "evaluate-demo", help="Offline scoring for the synthetic NDVI fixture only"
    )
    for flag in ("manifest", "expected", "zones", "output"):
        evaluation.add_argument(f"--{flag}", required=True)
    register = commands.add_parser("register")
    for flag in ("catalog", "source", "id", "revision"):
        register.add_argument(f"--{flag}", required=True)
    register.add_argument("--type", choices=["Raster", "Vector"], required=True)
    compile_cmd = commands.add_parser("compile")
    execute = commands.add_parser("execute")
    serve = commands.add_parser("serve")
    generate_cmd = commands.add_parser("generate")
    for cmd in (compile_cmd, execute, serve, generate_cmd):
        cmd.add_argument("--catalog", required=True)
    compile_cmd.add_argument("--source", required=True)
    compile_cmd.add_argument("--output", required=True)
    execute.add_argument("--graph", required=True)
    execute.add_argument("--output", required=True)
    serve.add_argument("--jobs-root", default="runtime/jobs")
    serve.add_argument("--port", type=int, default=8765)
    generate_cmd.add_argument("--task", required=True)
    generate_cmd.add_argument("--output", required=True)
    generate_cmd.add_argument(
        "--base-url", default=os.getenv("GEOSDK_BASE_URL", "http://127.0.0.1:8080/v1")
    )
    generate_cmd.add_argument(
        "--model", default=os.getenv("GEOSDK_MODEL", "qwen3.8-flash-next-iq3_s")
    )
    generate_cmd.add_argument("--key-env", default="GEOSDK_API_KEY")
    generate_cmd.add_argument("--timeout", type=float, default=1800)
    generate_cmd.add_argument("--max-tokens", type=int, default=128000)
    generate_cmd.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh"],
        default=os.getenv("GEOSDK_REASONING_EFFORT", "low"),
    )
    generate_cmd.add_argument("--max-repairs", type=int, default=1)
    generate_cmd.add_argument("--execute", action="store_true")
    return root


def main():
    try:
        return run(parser().parse_args()) or 0
    except GeoError as exc:
        emit({"error": exc.as_dict()})
        return 1
    except (ValueError, OSError) as exc:
        emit({"error": {"code": "INPUT", "message": str(exc)}})
        return 1


if __name__ == "__main__":
    sys.exit(main())
