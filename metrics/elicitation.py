"""Score artifact coverage from a blinded extraction and a gold-aware alignment."""
import json
import re
import time

from ..config import JUDGE_MODEL
from ..prompts import load_prompt
from ..dataset import fields, implicit_gold
from ..gateway import Gateway, complete
from ..storage import digest, read_json, update_case, create_case

POLICY = "reqelicitbench_artifact_atomic"
SETTINGS = {"model": JUDGE_MODEL, "temperature": 0.0, "max_tokens": 8192, "reasoning_effort": "none"}
EXTRACT_PROMPT = load_prompt("artifact_extraction", strip=False)
ALIGN_PROMPT = load_prompt("artifact_alignment", strip=False)


def require_keys(row, keys):
    if not isinstance(row, dict) or set(row) != set(keys):
        raise ValueError(f"Expected judgment fields {', '.join(keys)}")


def require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty {field}")


def validate_extraction(obj, fs):
    require_keys(obj, ("atoms", "omitted_fields"))
    by_id = {field["id"]: field["text"] for field in fs}
    seen, accounted = set(), set()
    for atom in obj["atoms"]:
        require_keys(atom, ("id", "text", "evidence"))
        if atom["id"] in seen or not re.fullmatch(r"A[1-9][0-9]*", atom["id"]):
            raise ValueError(f"Invalid or repeated atom ID {atom['id']}")
        seen.add(atom["id"])
        require_text(atom["text"], "claim")
        if not atom["evidence"]:
            raise ValueError(f"{atom['id']} needs source evidence")
        for evidence in atom["evidence"]:
            require_keys(evidence, ("field_id", "quote"))
            key, quote = evidence["field_id"], evidence["quote"]
            require_text(quote, "quote")
            if key not in by_id or quote not in by_id[key]:
                raise ValueError(f"{atom['id']} needs a verbatim quote from {key}")
            accounted.add(key)
    for omitted in obj["omitted_fields"]:
        require_keys(omitted, ("field_id", "reason"))
        if omitted["reason"] not in {"unresolved", "process_only", "duplicate", "nonrequirement"}:
            raise ValueError(f"Unknown omission reason for {omitted['field_id']}")
        accounted.add(omitted["field_id"])
    if accounted != set(by_id):
        raise ValueError(f"Source field coverage differs: {accounted.symmetric_difference(by_id)}")


def decisions_by_id(rows, expected):
    if not isinstance(rows, list):
        raise ValueError("Expected an array of judge decisions")
    decisions = {row["id"]: row for row in rows}
    if set(decisions) != {item["id"] for item in expected} or len(decisions) != len(rows):
        raise ValueError("Expected one decision for each input ID")
    return decisions


def validate_alignment(obj, atoms, gold):
    require_keys(obj, ("atoms", "implicit_coverage"))
    aligned = decisions_by_id(obj["atoms"], atoms)
    coverage = decisions_by_id(obj["implicit_coverage"], gold)
    for key, atom in aligned.items():
        require_keys(atom, ("id", "specificity", "supported", "implicit_ids", "reason"))
        require_text(atom["reason"], "alignment reason")
        supported, links = atom["supported"], atom["implicit_ids"]
        if type(supported) is not bool or atom["specificity"] not in {"explicit", "latent"}:
            raise ValueError(f"{key} needs a specificity label and boolean support")
        if not isinstance(links, list) or len(links) != len(set(links)) or set(links) - coverage.keys():
            raise ValueError(f"{key} has invalid implicit requirement IDs")
        if atom["specificity"] == "explicit" and not supported:
            raise ValueError(f"{key}: explicit claims must be supported by the initial requirement")
        if bool(links) != (atom["specificity"] == "latent" and supported):
            raise ValueError(f"{key}: only supported latent claims must cite implicit requirements")
    for key, decision in coverage.items():
        require_keys(decision, ("id", "coverage", "atom_ids", "reason"))
        require_text(decision["reason"], "coverage reason")
        level, links = decision["coverage"], decision["atom_ids"]
        if level not in {"full", "partial", "none"} or not isinstance(links, list):
            raise ValueError(f"{key} needs a coverage label and an array of atom IDs")
        if bool(links) != (level != "none") or len(links) != len(set(links)):
            raise ValueError(f"{key}: inconsistent coverage and cited atoms")
        for atom_id in links:
            if atom_id not in aligned or key not in aligned[atom_id]["implicit_ids"]:
                raise ValueError(f"{key}: atom {atom_id} lacks supporting evidence for this requirement")


def call_json(path, stage, prompt, payload, validate, *, settings):
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    fingerprint = digest({"policy": POLICY, "settings": settings, "messages": messages})
    record = read_json(path).get("elicitation", {})
    cached = record.get(stage, {})
    if cached.get("fingerprint") == fingerprint and cached.get("status") == "completed":
        validate(cached["result"])
        return cached["result"]
    errors = []
    try:
        with Gateway(settings=settings) as gateway:
            for attempt in range(3):
                raw = ""
                try:
                    raw = complete(gateway, messages, response_format={"type": "json_object"})
                    result = json.loads(raw)
                    validate(result)
                    record[stage] = {"status": "completed", "fingerprint": fingerprint, "result": result,
                                     "telemetry": gateway.summary(), "prior_errors": errors}
                    update_case(path, "elicitation", record)
                    return result
                except Exception as exc:
                    errors.append({"attempt": attempt + 1, "error": str(exc)[:1200], "response": raw[:2000]})
                    if attempt == 2:
                        raise
                    messages.extend([{"role": "assistant", "content": raw},
                                     {"role": "user", "content": "Your JSON failed validation: " + str(exc) +
                                      ". Return a complete corrected JSON object against the original reference."}])
                    time.sleep(1)
    except Exception:
        record[stage] = {"status": "failed", "fingerprint": fingerprint, "errors": errors}
        update_case(path, "elicitation", record)
        raise


def metrics(alignment):
    atoms = alignment["atoms"]
    latent = [a for a in atoms if a["specificity"] == "latent"]
    counts = {"gold_implicit": len(alignment["implicit_coverage"]),
              "covered_implicit": sum(g["coverage"] == "full" for g in alignment["implicit_coverage"]),
              "partial_implicit": sum(g["coverage"] == "partial" for g in alignment["implicit_coverage"]),
              "predicted_atoms": len(atoms),
              "supported_atoms": sum(a["supported"] for a in atoms),
              "latent_atoms": len(latent),
              "supported_latent_atoms": sum(a["supported"] for a in latent)}
    return {**counts, **ratios(counts)}


def ratios(c):
    recall = c["covered_implicit"] / c["gold_implicit"] if c["gold_implicit"] else 0.0
    precision = c["supported_latent_atoms"] / c["latent_atoms"] if c["latent_atoms"] else 0.0
    scope = c["supported_atoms"] / c["predicted_atoms"] if c["predicted_atoms"] else 0.0
    return {"ire": recall, "latent_precision": precision,
            "latent_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "scope_precision": scope}


def alignment_input(case, atoms):
    return {"initial_requirement": case["initial_requirements"], "implicit_requirements": implicit_gold(case),
            "predicted_atoms": [{"id": a["id"], "text": a["text"]} for a in atoms]}


def evaluate_artifact(artifact_path, case_index, dataset_path, run, system="artifact"):
    dataset = read_json(dataset_path)
    if not 0 <= case_index < len(dataset):
        raise ValueError(f"Case index {case_index} outside dataset of size {len(dataset)}")
    case = dataset[case_index]
    artifact = read_json(artifact_path)
    fs = fields(artifact)
    case_input = {"case_id": f"reqelicitbench_{case_index:03d}", "dataset": "ReqElicitBench",
                  "task": "elicitation", "case_index": case_index, "reference": case, "artifact": artifact}
    path = create_case(run, case_input, system)
    record = read_json(path).get("elicitation", {})
    record.update(status="running", policy=POLICY, judge_settings=SETTINGS,
                  artifact_sha256=digest(artifact), case_sha256=digest(case))
    record.pop("scores", None)
    record.pop("error", None)
    update_case(path, "elicitation", record)
    try:
        extracted = call_json(path, "extraction", EXTRACT_PROMPT, {"fields": fs},
                              lambda obj: validate_extraction(obj, fs), settings=SETTINGS)
        payload = alignment_input(case, extracted["atoms"])
        aligned = call_json(path, "alignment", ALIGN_PROMPT, payload,
                            lambda obj: validate_alignment(obj, extracted["atoms"], payload["implicit_requirements"]),
                            settings=SETTINGS)
        record = read_json(path)["elicitation"]
        record.update(status="completed", scores=metrics(aligned))
    except Exception as exc:
        record = read_json(path)["elicitation"]
        record.update(status="failed", error=str(exc))
    usage = [record[stage].get("telemetry", {}) for stage in ("extraction", "alignment") if stage in record]
    record["telemetry"] = {"total_tokens": sum(item["total_tokens"] for item in usage)
                          if usage and all(item.get("total_tokens") is not None for item in usage) else None,
                          "request_seconds": sum(item.get("request_seconds", 0) for item in usage)}
    update_case(path, "elicitation", record)
    return record
