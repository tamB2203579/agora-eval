"""Blinded LLM many-to-one matching; atomic precision and gold coverage recall.

Only persisted generation outputs are judged. No lexical/embedding matcher is used.
The judge returns alignments/coverage; deterministic Python computes the scores.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time

from ..config import JUDGE_MODEL
from ..gateway import Gateway, complete
from ..storage import digest, read_json, update_case
from ..prompts import load_prompt, parse_modeling

POLICY = "llm_many_to_one_atomic_precision"
SETTINGS = {"model": JUDGE_MODEL, "temperature": 0.0, "max_tokens": 4096, "reasoning_effort": "none"}


def decode_alignment(raw):
    """Allow an outer JSON code fence without altering the LLM's judgment."""
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.DOTALL | re.IGNORECASE)
    return json.loads(fenced.group(1) if fenced else text)


def payload(case, prediction):
    gold = json.loads(case["gold_json"])
    return {"project_context": case["input_text"],
            "predictions": {kind: [{"id": i, "label": label} for i, label in enumerate(prediction[kind])]
                            for kind in ("actors", "usecases")},
            "gold": {kind: [{"id": i, "label": label} for i, label in enumerate(gold[kind])]
                     for kind in ("actors", "usecases")}}


def validate_alignment(alignment, prediction, reference):
    if not isinstance(alignment, dict) or set(alignment) != {"actors", "usecases"}:
        raise ValueError("Matching response must contain exactly actors and usecases arrays")
    validated = {}
    for kind in ("actors", "usecases"):
        groups = alignment[kind]
        if not isinstance(groups, list) or len(groups) != len(reference[kind]):
            raise ValueError(f"{kind}: one group is required for every gold item")
        gold_seen, predicted_seen = set(), set()
        for group in groups:
            if not isinstance(group, dict) or set(group) != {"gold_id", "prediction_ids", "coverage", "reason"}:
                raise ValueError(f"{kind}: invalid group schema")
            gold_id, ids, coverage = group["gold_id"], group["prediction_ids"], group["coverage"]
            if type(gold_id) is not int or not 0 <= gold_id < len(reference[kind]) or gold_id in gold_seen:
                raise ValueError(f"{kind}: unknown or repeated gold ID")
            gold_seen.add(gold_id)
            if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < len(prediction[kind]) for i in ids):
                raise ValueError(f"{kind}: unknown prediction ID")
            if len(ids) != len(set(ids)) or predicted_seen.intersection(ids):
                raise ValueError(f"{kind}: a prediction cannot be reused within/across gold groups")
            predicted_seen.update(ids)
            if coverage not in ("full", "partial", "none"):
                raise ValueError(f"{kind}: invalid coverage value")
            if (coverage == "none" and ids) or (coverage != "none" and not ids):
                raise ValueError(f"{kind}: coverage and group members disagree")
            if not isinstance(group["reason"], str) or not group["reason"].strip():
                raise ValueError(f"{kind}: a short justification is required")
        validated[kind] = sorted(groups, key=lambda group: group["gold_id"])
    return validated


def score_counts(covered_gold, matched_predictions, prediction_count, gold_count):
    """Precision and recall have independent numerators under many-to-one matching."""
    numerator = matched_predictions
    denominator = prediction_count
    precision = numerator / denominator if denominator else 0.0
    recall = covered_gold / gold_count if gold_count else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "precision_numerator": numerator, "precision_denominator": denominator,
            "recall_numerator": covered_gold, "recall_denominator": gold_count,
            "covered_gold_count": covered_gold, "raw_prediction_count": prediction_count,
            "gold_count": gold_count, "covered_prediction_count": matched_predictions}


def score_alignment(alignment, prediction, reference):
    alignment = validate_alignment(alignment, prediction, reference)
    scores, details = {}, {}
    for kind, groups in alignment.items():
        full = [group for group in groups if group["coverage"] == "full"]
        covered_predictions = {i for group in full for i in group["prediction_ids"]}
        values = score_counts(len(full), len(covered_predictions), len(prediction[kind]), len(reference[kind]))
        scores.update({f"{kind}_{key}": value for key, value in values.items()})
        details[kind] = {
            "gold_groups": [{**group, "gold_label": reference[kind][group["gold_id"]],
                             "prediction_labels": [prediction[kind][i] for i in group["prediction_ids"]]}
                            for group in groups],
            "false_positive_predictions": [{"id": i, "label": label} for i, label in enumerate(prediction[kind]) if i not in covered_predictions],
            "false_negative_gold_ids": [group["gold_id"] for group in groups if group["coverage"] != "full"],
        }
    return scores, details


def matcher_metadata(prompt):
    return {"policy": POLICY, "settings": SETTINGS, "prompt_sha256": digest(prompt),
            "code_sha256": digest(Path(__file__).read_bytes()), "system_identity_blinded": True,
            "precision_unit": "atomic predictions in fully covered groups / all atomic predictions",
            "recall_unit": "fully covered gold concepts / all gold concepts"}


def scored_result(alignment, prediction, reference):
    scores, groups = score_alignment(alignment, prediction, reference)
    return {"scores": scores, "alignment": groups, "scoring": {"policy": POLICY}}


def evaluate_samples(samples, workers=2, retry_failed=False):
    """Score per-case JSON checkpoints against their saved benchmark inputs."""
    prompt = load_prompt("mare_matching_prompt")
    matcher = matcher_metadata(prompt)
    jobs, failures = [], 0
    for path, generation, case in samples:
        if generation["task"] != "requirements_modeling" or generation["status"] != "completed":
            continue
        prediction = parse_modeling(generation["output"])
        data = payload(case, prediction)
        fingerprint = digest({"payload": data, "matcher": matcher})
        saved = read_json(path).get("metrics")
        if saved:
            if saved.get("fingerprint") == fingerprint:
                if saved["status"] == "completed":
                    continue
                if not retry_failed:
                    failures += 1
                    continue
        jobs.append((path, generation, case, prediction, data, fingerprint))

    def score_job(job):
        path, generation, case, prediction, data, fingerprint = job
        started = time.perf_counter()
        result = {"status": "failed", "fingerprint": fingerprint, "matcher": matcher,
                  "generation_sha256": generation["generation_sha256"], "gold_sha256": digest(case["gold_json"])}
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
        reference = json.loads(case["gold_json"])
        update_case(path, "metrics", {**result, "status": "running"}, generation_sha256=result["generation_sha256"])
        try:
            with Gateway(settings=SETTINGS) as gateway:
                try:
                    raw = complete(gateway, messages)
                    alignment = decode_alignment(raw)
                    result.update(status="completed", **scored_result(alignment, prediction, reference))
                finally:
                    result["telemetry"] = {**gateway.summary(), "latency_seconds": time.perf_counter() - started}
        except Exception as exc:
            result.update(error_type=type(exc).__name__, error=str(exc)[:2000])
        update_case(path, "metrics", result, generation_sha256=result["generation_sha256"])
        print(f"LLM MATCH {generation['system']} {generation['case_id']}: {result['status']} "
              + (f"actor F1={result['scores']['actors_f1']:.3f}, use-case F1={result['scores']['usecases_f1']:.3f}" if result['status'] == 'completed' else result.get('error', '')), flush=True)
        return result["status"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        failures += sum(f.result() != "completed" for f in as_completed([pool.submit(score_job, job) for job in jobs]))
    return int(failures > 0)
