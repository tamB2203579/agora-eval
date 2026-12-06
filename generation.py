"""Run isolated generation workers and checkpoint their artifacts."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from tempfile import mkdtemp
import subprocess
import sys
import time

from .config import BACKEND, EVAL, ROOT, TASK_SYSTEMS, VARIANTS, generation_settings
from .dataset import generation_case
from .storage import digest, save_json, read_json, create_case, locked, export_scores


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def code_fingerprint():
    # Fingerprint the code and prompts used to generate the output.
    files = [EVAL / n for n in ("worker.py", "gateway.py", "systems/agora.py", "systems/baselines.py")]
    import ast
    prompt_source = (EVAL / "prompts.py").read_text(encoding="utf-8")
    generation_prompts = [ast.get_source_segment(prompt_source, node) for node in ast.parse(prompt_source).body
                          if isinstance(node, ast.FunctionDef) and node.name in {"srs_prompt", "output_prompt", "parse_modeling"}]
    return digest({"files": {p.relative_to(EVAL).as_posix(): digest(p.read_bytes()) for p in files},
                   "generation_prompts": generation_prompts})


@lru_cache(maxsize=None)
def interpreter(system):
    if system in ("metagpt", "iredev", "agent4re"):
        import shutil
        conda = shutil.which("conda")
        if not conda:
            raise FileNotFoundError("Conda is required to locate isolated baseline environments")
        registry = json.loads(subprocess.check_output([conda, "env", "list", "--json"], text=True))
        name = "eval-" + system
        prefixes = [Path(p) for p in registry["envs"] if Path(p).name == name]
        if len(prefixes) != 1:
            raise FileNotFoundError(f"Create the isolated Conda environment first: conda create -n {name} python=3.11 pip")
        path = prefixes[0] / ("python.exe" if os.name == "nt" else "bin/python")
        if not path.is_file():
            raise FileNotFoundError(f"Python missing from Conda environment {name}: {path}")
        return str(path)
    if system in VARIANTS:
        backend_python = BACKEND / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
        if backend_python.is_file():
            return str(backend_python)
    return sys.executable


@lru_cache(maxsize=None)
def environment_identity(system):
    code = "import json,sys; print(json.dumps({'python':sys.version}))"
    return json.loads(subprocess.check_output([interpreter(system), "-c", code], text=True, encoding="utf-8"))


def create_workspace(result_path):
    """Keep every attempt's backend data and logs alongside its eval results."""
    artifacts = result_path.resolve().parent.parent / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=result_path.stem + "-", dir=artifacts))


def generate_cases(args, cases):
    import psutil
    systems = args.systems or list(dict.fromkeys(s for c in cases for s in TASK_SYSTEMS[c["task"]]))
    generation_code = code_fingerprint()
    production_code = None
    if any(system in VARIANTS for system in systems):
        if not (BACKEND / "app").is_dir():
            raise FileNotFoundError(f"Set AGORA_BACKEND_DIR to the backend containing app/: {BACKEND}")
        production_code = digest({p.relative_to(BACKEND).as_posix(): digest(p.read_bytes())
                                  for p in sorted((BACKEND / "app").rglob("*.py"))})
    jobs, failures = [], 0
    for case in cases:
        for system in systems:
            if system not in TASK_SYSTEMS[case["task"]]:
                continue
            vendor = {"metagpt": "metagpt", "iredev": "iReDev", "agent4re": "agent4re"}.get(system)
            config = {"case": generation_case(case), "system": system, "generation": generation_settings(),
                      "variant": VARIANTS.get(system), "rounds": args.rounds, "seed": args.seed,
                      "code_sha256": generation_code, "repository_revision": revision(EVAL),
                      "production_code_sha256": production_code,
                      "vendor_revision": revision(EVAL / "vendor" / vendor) if vendor else None,
                      "environment": environment_identity(system)}
            fingerprint = digest(config)
            path = create_case(args.run_dir, case, system)
            with locked(path):
                record = read_json(path)
                saved = record.get("generation", {})
                if saved and saved.get("fingerprint") != fingerprint:
                    raise ValueError(f"Generation configuration changed. Use a new run: {path}")
                if saved.get("status") == "completed":
                    continue
                if saved.get("status") == "running" and psutil.pid_exists(saved.get("owner_pid", -1)):
                    failures += 1
                    continue
                if saved and not args.retry_failed:
                    failures += 1
                    continue
                for stage in ("metrics", "judge"):
                    record.pop(stage, None)
                record["generation"] = {"status": "running", "fingerprint": fingerprint,
                                        "config": config, "owner_pid": os.getpid()}
                save_json(path, record)
            jobs.append((path, config, fingerprint))
    export_scores(args.run_dir)

    def run_job(job):
        path, config, fingerprint = job
        started = time.perf_counter()
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT), str(BACKEND))),
               "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": str(args.seed)}
        work = create_workspace(path)
        request = {**config, "fingerprint": fingerprint, "result_path": str(path.resolve())}
        save_json(work / "request.json", request)
        error = None
        try:
            with (work / "worker.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen([interpreter(config["system"]), "-u", str(EVAL / "worker.py"),
                                            str(work / "request.json")],
                                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    parent = psutil.Process(process.pid)
                    for child in parent.children(recursive=True):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                    process.kill()
                    process.wait()
                    raise TimeoutError(f"Worker exceeded {args.timeout}s")
        except Exception as exc:
            error = str(exc)
        with locked(path):
            record = read_json(path)
            result = record["generation"]
            result["artifacts_path"] = str(work)
            if error or result["status"] == "running":
                result.update(status="failed", error=error or "Worker exited without completing the case")
                if (work / "worker.log").exists():
                    result["worker_error"] = (work / "worker.log").read_text(encoding="utf-8")[-2000:]
            result.setdefault("telemetry", {})["latency_seconds"] = time.perf_counter() - started
            result.pop("owner_pid", None)
            save_json(path, record)
        export_scores(args.run_dir)
        print(f"{result['status'].upper()} {config['system']} {config['case']['case_id']}", flush=True)
        return result["status"]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failures += sum(f.result() != "completed" for f in as_completed([pool.submit(run_job, job) for job in jobs]))
    export_scores(args.run_dir)
    return int(failures > 0)
