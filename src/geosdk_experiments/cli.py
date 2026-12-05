"""CLI subcommands for the experiment package."""

import os
import sys


def add_parser(commands):
    experiment = commands.add_parser("experiment", help="Run direct Python, eager Python SDK, and declarative GeoSDK experiments")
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
    plan.add_argument("--arms", choices=["python", "eager", "sdk"], nargs="+", default=["python", "sdk"])
    for name in ("run", "summarize"):
        phase = phases.add_parser(name)
        phase.add_argument("--plan", required=True)
    doctor = phases.add_parser("doctor", help="Check GIS execution environment without model calls")
    doctor.add_argument("--image", default="geosdk-experiment:1")
    doctor.add_argument("--backend", choices=["local", "docker"], default="local")
    doctor.add_argument("--python", default=sys.executable)


def run(args, emit):
    from .bundle import prepare_bundle
    from .runner import ExperimentConfig, create_plan, run_plan, summarize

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
        from .execution import DockerExecutor, LocalExecutor

        value = (
            LocalExecutor(args.python).preflight()
            if args.backend == "local"
            else DockerExecutor(args.image).preflight()
        )
    else:
        value = summarize(args.plan)
    emit(value)
    if args.experiment_command == "run" and any(
        v["infrastructure_errors"] or v["pending_or_interrupted"] for v in value["arms"].values()
    ):
        return 2
    return 0
