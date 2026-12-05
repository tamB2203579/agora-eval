"""One isolated subprocess per case/system. Receives no gold reference."""
import argparse
import faulthandler
import os
from pathlib import Path
import time

# Source checkouts can be named agora-eval while the installed package is eval.
if __package__ in (None, ""):
    import importlib.util
    import sys

    package_dir = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "eval", package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["eval"] = package
    spec.loader.exec_module(package)
    __package__ = "eval"


from .config import VARIANTS
from .gateway import Gateway
from .storage import read_json, update_case
from .prompts import parse_modeling


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    faulthandler.dump_traceback_later(600, repeat=True)
    request = read_json(args.request)
    work = args.request.resolve().parent
    os.chdir(work)
    (work / "log").mkdir(exist_ok=True)
    started = time.perf_counter()
    result = {"fingerprint": request["fingerprint"], "status": "failed",
              "config": {k: v for k, v in request.items() if k not in {"fingerprint", "result_path"}}}
    with Gateway() as gateway:
        try:
            if request["system"] in VARIANTS:
                from .systems.agora import run_agora
                output, details = run_agora(request["case"], gateway, work, request["system"], request["rounds"])
            else:
                from .systems.baselines import ADAPTERS
                output, details = ADAPTERS[request["system"]](request["case"], gateway, work)
            result["output"] = output
            if not output.strip():
                raise ValueError("Empty output")
            result.update(output=output, **details)
            if request["case"]["task"] == "requirements_modeling":
                result["prediction"] = parse_modeling(output)
            result["status"] = "completed"
        except Exception as exc:
            result.update(error_type=type(exc).__name__, error=str(exc)[:2000])
        finally:
            result.update(telemetry={**gateway.summary(), "latency_seconds": time.perf_counter() - started})
            if (work / "graph_resource.json").exists():
                result["graph_resource"] = read_json(work / "graph_resource.json")
            if (work / "requirements.json").exists():
                result["requirements"] = read_json(work / "requirements.json")
            update_case(Path(request["result_path"]), "generation", result)
            faulthandler.cancel_dump_traceback_later()
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
