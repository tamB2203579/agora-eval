"""Evaluate generated requirements against MARE5, REQ_E2E and ReqElicitBench."""
import argparse
from pathlib import Path

from .config import EVAL, TASK_SYSTEMS, generation_settings
from .dataset import build_dataset, load_dataset
from .generation import generate_cases
from .storage import digest, read_json
from .storage import new_run, initialize_run, case_files, update_case
from .storage import short_name


def generate(args):
    return generate_cases(args, selected_cases(args))


def selected_cases(args):
    rows = [r for r in load_dataset(args.dataset) if r["eligible"] == "true"]
    if args.stage == "judge":
        rows = [r for r in rows if r["task"] == "srs_generation"]
    if args.systems:
        rows = [r for r in rows if any(s in TASK_SYSTEMS[r["task"]] for s in args.systems)]
    if args.case_ids:
        aliases = {short_name(r["case_id"]): r["case_id"] for r in rows if r["task"] == "srs_generation"}
        args.case_ids = [aliases.get(name, name) for name in args.case_ids]
        missing = set(args.case_ids) - {r["case_id"] for r in rows}
        if missing:
            raise ValueError(f"Unknown case IDs: {sorted(missing)}")
        rows = [r for r in rows if r["case_id"] in args.case_ids]
    if args.task:
        rows = [r for r in rows if r["task"] == args.task]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No eligible cases match the requested task, systems and case IDs")
    return rows


def generations(args):
    cases = {r["case_id"]: r for r in selected_cases(args)}
    found = False
    for path in case_files(args.run_dir):
        record = read_json(path)
        if record["case_id"] in cases and (not args.systems or record["system"] in args.systems):
            case = cases[record["case_id"]]
            if record["input"] != case:
                raise ValueError(f"Dataset case differs from saved input: {path}")
            found = True
            generation = record.get("generation", {"status": "pending"})
            result = {key: record[key] for key in ("case_id", "task", "system")}
            result.update(generation, generation_sha256=digest(generation))
            yield path, result, case
    if not found:
        raise ValueError(f"No case results match the selected cases/systems in {args.run_dir}")


def metrics(args):
    from .metrics.srs import text_scores, SemanticScorer
    from .metrics.modelling import evaluate_samples
    samples = list(generations(args))
    scorer = None
    failures = evaluate_samples([sample for sample in samples if sample[2]["task"] == "requirements_modeling"],
                                workers=args.workers, retry_failed=args.retry_failed)
    failures += sum(result["status"] != "completed" for _, result, _ in samples)
    for path, result, case in samples:
        if case["task"] == "requirements_modeling":
            continue
        if result["status"] != "completed":
            continue
        saved = read_json(path).get("metrics", {})
        fingerprint = digest({"output": result["output"], "reference": case["gold_text"], "semantic": args.semantic, "device": args.device if args.semantic else None,
                              "scoring_code": digest((EVAL / "metrics" / "srs.py").read_bytes())})
        if saved.get("fingerprint") == fingerprint and saved.get("status") == "completed":
            continue
        update_case(path, "metrics", {"status": "running", "fingerprint": fingerprint},
                    generation_sha256=result["generation_sha256"])
        try:
            scores = text_scores(result["output"], case["gold_text"])
            if args.semantic:
                if scorer is None:
                    scorer = SemanticScorer(args.device)
                scores.update(scorer.score(result["output"], case["gold_text"]))
            update_case(path, "metrics", {"fingerprint": fingerprint, "status": "completed", "scores": scores,
                               "source_sha256": digest([result["output"], case["gold_text"]])},
                        generation_sha256=result["generation_sha256"])
            print(f"METRICS {result['system']} {case['case_id']}", flush=True)
        except Exception as exc:
            failures += 1
            update_case(path, "metrics", {"fingerprint": fingerprint, "status": "failed", "error": str(exc)[:2000]},
                        generation_sha256=result["generation_sha256"])
            print(f"METRICS FAILED {result['system']} {case['case_id']}: {exc}", flush=True)
    return int(failures > 0)


def judge(args):
    from .metrics.srs import judge_generation
    failures = 0
    for path, result, case in generations(args):
        failures += result["status"] != "completed"
        if result["status"] == "completed" and case["task"] == "srs_generation":
            record = judge_generation(path, result["output"], case)
            failures += record["status"] != "completed"
            print(f"JUDGE {result['system']} {case['case_id']} {record['status']}", flush=True)
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dataset", "generate", "metrics", "judge", "elicitation"])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--run-dir", "--out", dest="run_dir", type=Path)
    parser.add_argument("--label", default="benchmark")
    parser.add_argument("--case-ids", nargs="+")
    parser.add_argument("--task", choices=list(TASK_SYSTEMS))
    parser.add_argument("--systems", nargs="+", choices=list(dict.fromkeys(s for ss in TASK_SYSTEMS.values() for s in ss)))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--artifact", type=Path, help="Structured requirements.json for elicitation")
    parser.add_argument("--case-index", type=int, help="Zero-based ReqElicitBench test case")
    parser.add_argument("--system", default="artifact", help="System label for an elicitation artifact")
    args = parser.parse_args()
    if args.workers < 1 or args.rounds < 1 or args.timeout < 1:
        parser.error("workers, rounds and timeout must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.stage == "elicitation":
        from .metrics.elicitation import evaluate_artifact
        if args.artifact is None or args.case_index is None:
            parser.error("elicitation requires --artifact and --case-index")
        dataset = args.dataset or EVAL / "datasets/reqelicitbench.json"
        directory = args.run_dir or new_run(args.label)
        initialize_run(directory, dataset, "elicitation")
        print(f"RUN_DIR {directory}", flush=True)
        result = evaluate_artifact(args.artifact, args.case_index, dataset, directory, args.system)
        print(result)
        return int(result["status"] != "completed")
    args.dataset = args.dataset or EVAL / "datasets/gold_dataset.csv"
    if args.stage != "dataset":
        if args.run_dir is None:
            if args.stage != "generate":
                parser.error("Scoring requires --run-dir for an existing run")
            args.run_dir = new_run(args.label)
        args.run_dir = args.run_dir.expanduser().resolve()
        if args.stage in ("metrics", "judge") and args.task is None:
            args.task = read_json(args.run_dir / "manifest.json")["task"]
        tasks = {case["task"] for case in selected_cases(args)}
        if len(tasks) != 1:
            parser.error("Select one task with --task or --case-ids")
        settings = {**generation_settings(), "rounds": args.rounds, "seed": args.seed} if args.stage == "generate" else None
        initialize_run(args.run_dir, args.dataset, tasks.pop(), settings)
    if args.stage == "dataset":
        rows = build_dataset(output=args.dataset)
        print(f"Built {len(rows)} cases: 5 MARE5 + 29 REQ_E2E IEEE 830-1998")
        return 0
    print(f"RUN_DIR {args.run_dir}", flush=True)
    return {"generate": generate, "metrics": metrics, "judge": judge}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
