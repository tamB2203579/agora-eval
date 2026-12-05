"""Compact run manifests, per-case checkpoints and CSV scores."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, gettempdir
from uuid import uuid4

from .config import EVAL

RESULTS = EVAL / "results"


def digest(value):
    data = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(data, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def locked(path):
    """Serialize writers across processes without adding files to results."""
    directory = Path(gettempdir()) / "agora-eval-locks"
    directory.mkdir(exist_ok=True)
    name = digest(str(Path(path).resolve())) + ".lock"
    with (directory / name).open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def new_run(label):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", label):
        raise ValueError("Run label must use lowercase letters, digits, hyphens or underscores")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return RESULTS / f"{stamp}_{label}_{uuid4().hex[:8]}"


def case_path(run, case_id, system):
    for name in (case_id, system):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"Invalid result identifier: {name}")
    return Path(run) / "cases" / f"{case_id}__{system}.json"


def case_files(run):
    return sorted((Path(run) / "cases").glob("*.json"))


def initialize_run(run, dataset, task, settings=None):
    run = Path(run)
    manifest = run / "manifest.json"
    identity = digest(Path(dataset).read_bytes())
    with locked(manifest):
        record = read_json(manifest) if manifest.exists() else {
            "run_id": run.name, "created_at": datetime.now(timezone.utc).isoformat(), "task": task,
            "dataset": Path(dataset).name, "dataset_sha256": identity,
            "prompt_sha256": digest((EVAL / "prompts.json").read_bytes()),
            "code_sha256": digest({p.relative_to(EVAL).as_posix(): digest(p.read_bytes())
                                 for folder in (EVAL, EVAL / "systems", EVAL / "metrics")
                                 for p in sorted(folder.glob("*.py"))}),
        }
        if record["dataset_sha256"] != identity or record["task"] != task:
            raise ValueError("Run dataset or task changed. Use a new run directory.")
        if settings is not None:
            if record.get("generation_settings", settings) != settings:
                raise ValueError("Run generation settings changed. Use a new run directory.")
            record["generation_settings"] = settings
        save_json(manifest, record)
    export_scores(run)


def create_case(run, case, system):
    path = case_path(run, case["case_id"], system)
    with locked(path):
        if path.exists():
            record = read_json(path)
            if record["input"] != case:
                raise ValueError(f"Case input changed: {path}")
        else:
            save_json(path, {"case_id": case["case_id"], "dataset": case["dataset"],
                             "task": case["task"], "system": system, "input": case})
    export_scores(run)
    return path


def update_case(path, stage, value, *, generation_sha256=None):
    path = Path(path)
    with locked(path):
        record = read_json(path)
        if generation_sha256 is not None and digest(record.get("generation")) != generation_sha256:
            raise ValueError("Generation changed during scoring")
        record[stage] = value
        save_json(path, record)
    export_scores(path.parent.parent)


def export_scores(run):
    run = Path(run)
    with locked(run / "scores.csv"):
        rows = []
        for path in case_files(run):
            record = read_json(path)
            row = {key: record[key] for key in ("case_id", "dataset", "task", "system")}
            statuses = []
            for stage in ("generation", "metrics", "judge", "elicitation"):
                result = record.get(stage, {})
                status = result.get("status", "")
                row[stage + "_status"] = status
                if status:
                    statuses.append(status)
                if status == "completed":
                    row.update({key: val for key, val in result.get("scores", {}).items()
                                if type(val) in (int, float)})
                row.update({stage + "_" + key: result.get("telemetry", {}).get(key)
                            for key in ("total_tokens", "request_seconds", "latency_seconds")})
                if result.get("error"):
                    row[stage + "_error"] = result["error"]
            row["status"] = "failed" if "failed" in statuses else "running" if "running" in statuses else "completed" if statuses else "pending"
            rows.append(row)
        manifest = run / "manifest.json"
        if manifest.exists():
            with locked(manifest):
                record = read_json(manifest)
                record.update(case_ids=sorted({r["case_id"] for r in rows}),
                              systems=sorted({r["system"] for r in rows}),
                              updated_at=datetime.now(timezone.utc).isoformat())
                save_json(manifest, record)
        fields = list(dict.fromkeys(key for row in rows for key in row)) or ["case_id", "system", "status"]
        run.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=run, mode="w", newline="", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary, run / "scores.csv")
        finally:
            temporary.unlink(missing_ok=True)


def short_name(case_id):
    name = case_id.removeprefix("req_e2e_selected_a_").lower()
    aliases = {"automated_teller_machine_studocu": "atm", "bank_computer_for_the_atm_studocu": "security",
               "bank_management_system": "bank_management", "alibaba_shopping_website_studocu": "alibaba",
               "amazonweb_application_studocu": "amazon"}
    return aliases.get(name, re.sub(r"_(?:studocu|stufocu)$", "", name))
