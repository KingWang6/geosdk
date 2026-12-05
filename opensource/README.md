# GeoSDK Code-Generation Benchmark

A 50-task GIS benchmark measures first-generation correctness for direct Python and
restricted GeoSDK programs. Each model generates one program per task per path.

## Repository layout

| Directory | Contents |
| --- | --- |
| `bundle/` | Local task package with prompts, inputs, output contracts, and independent scoring references |
| [reference](reference) | Independent Python reference workflows |
| [../src/geosdk_experiments](../src/geosdk_experiments) | Experiment planning and execution package |
| [scripts](scripts) | Offline scoring and paired aggregation |
| [protocol](protocol) | Model settings and scoring rules |

## Models

| label | model id | deployment |
| --- | --- | --- |
| qwen | `qwen3.8-flash-next-iq3_s` | local |
| deepseek | `deepseek-ai/DeepSeek-V4.1-Flash` | online (SiliconFlow) |
| kimi | `moonshotai/Kimi-K2.7-Code` | online (SiliconFlow) |

## Run the benchmark

From `opensource/`, use the project's Python 3.12 environment or install the GIS
and service dependencies with `python -m pip install -e "../[gis,service]"`.

Place an authorized copy of the full task package in `opensource/bundle/` before running the benchmark. See [data provenance and terms](DATA_LICENSE.md).

Set `SILICONFLOW_API_KEY` for DeepSeek and Kimi, or `GEOSDK_API_KEY` for Qwen.
Set the endpoint and model options using the [run configuration](protocol/formal_protocol_50_v1.json).
The example below runs DeepSeek on all 50 tasks.

```python
import sys
from geosdk_experiments.runner import ExperimentConfig, create_plan, run_plan

config = ExperimentConfig(
    base_url="https://api.siliconflow.cn/v1",
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    key_env="SILICONFLOW_API_KEY",
    max_tokens=16384,
    reasoning_effort=None,
    enable_thinking=True,
    thinking_budget=32768,
    model_timeout_s=1800,
    execution_backend="local",
    python_executable=sys.executable,
    order_seed=1,
    max_repairs=0,
    repetitions=1,
)

create_plan("bundle", "runs/deepseek50", config)
run_plan("runs/deepseek50")
```

Use `runs/qwen50` and `runs/kimi50` for the other two runs. Score each completed
run offline, then aggregate the three models.

```bash
python scripts/score.py runs/qwen50
python scripts/score.py runs/deepseek50
python scripts/score.py runs/kimi50
python scripts/summarize.py
```

The scorer compares delivered artifacts with the independent references under the
[fixed precision geometry policy](protocol/geometry_reevaluation_policy_v2.json).
The [reported summary](../outputs/experiment50-records/summary.json) covers a retrospective
three-model analysis of the 50 tasks.

[Task index](task_index.csv) · [Task ID mapping](task_id_mapping.json) ·
[Code license](LICENSE) · [Data provenance and terms](DATA_LICENSE.md)
