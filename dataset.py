"""Normalize approved MARE5 and IEEE 830-1998 cases without synthesizing inputs."""
import csv
import json
from pathlib import Path

from .config import EVAL
from .storage import digest

FIELDS = ["schema_version", "case_id", "dataset", "task", "title", "language", "srs_standard",
          "input_text", "input_source", "gold_json", "gold_text", "gold_source", "template_json",
          "eligible", "exclusion_reason", "quality_flags_json", "source_sha256_json"]


def srs_markdown(rows):
    lines, previous = [], []
    for row in rows:
        hierarchy = [row.get(k, "").strip() for k in ("section", "subsection", "subsubsection")]
        for level, title in enumerate(hierarchy):
            if title and (len(previous) <= level or previous[:level + 1] != hierarchy[:level + 1]):
                lines.append("#" * (level + 1) + " " + title)
        previous = hierarchy
        if (row.get("content") or "").strip():
            lines.append(row["content"].strip())
    return "\n\n".join(lines)


def build_dataset(directory=EVAL / "datasets", output=EVAL / "datasets/gold_dataset.csv"):
    directory = Path(directory)
    records = []
    def base(input_file, gold_file):
        return {"schema_version": "1", "language": "en", "eligible": "true", "exclusion_reason": "",
                "input_text": input_file.read_text(encoding="utf-8-sig").strip(),
                "input_source": input_file.relative_to(directory).as_posix(),
                "gold_source": gold_file.relative_to(directory).as_posix(),
                "source_sha256_json": json.dumps({"input": digest(input_file.read_bytes()), "gold": digest(gold_file.read_bytes())})}
    for folder in sorted((directory / "mare_cases").iterdir()):
        if not folder.is_dir():
            continue
        inputs, golds = list(folder.glob("*.txt")), list(folder.glob("*_result.json"))
        if len(inputs) != 1 or len(golds) != 1:
            raise ValueError(f"Expected exactly one input/gold in {folder}")
        gold = json.loads(golds[0].read_text(encoding="utf-8-sig"))
        if not all(isinstance(gold.get(k), list) and all(isinstance(v, str) for v in gold[k]) for k in ("actors", "usecases")):
            raise ValueError(f"Invalid MARE labels in {golds[0]}")
        records.append({**base(inputs[0], golds[0]), "case_id": "mare5_" + folder.name.lower(), "dataset": "MARE5",
                        "task": "requirements_modeling", "title": inputs[0].stem, "srs_standard": "",
                        "gold_json": json.dumps(gold, ensure_ascii=False), "gold_text": "", "template_json": "[]", "quality_flags_json": "[]"})
    req = directory / "req_e2e"
    input_files = {p.stem.removeprefix("rs_"): p for p in (req / "project_summary_llm_processed").glob("*.txt")}
    for gold_file in sorted((req / "requirement_specifications_ieee_1998").glob("*.csv")):
        key = gold_file.stem.removeprefix("srs_")
        input_file = input_files.get(key)
        if input_file is None:
            raise ValueError(f"Missing project input for {gold_file.name}")
        with gold_file.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["section", "subsection", "content"]:
                raise ValueError(f"Unexpected schema in {gold_file}")
            rows = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f"Malformed CSV in {gold_file}")
        headings = list(dict.fromkeys((row["section"], row["subsection"]) for row in rows))
        empty = sum(not row["content"].strip() for row in rows)
        records.append({**base(input_file, gold_file), "case_id": "req_e2e_" + key, "dataset": "REQ_E2E", "task": "srs_generation",
                        "title": key.removeprefix("selected_a_").removesuffix("_studocu").replace("_", " "),
                        "srs_standard": "IEEE 830-1998", "gold_json": json.dumps(rows, ensure_ascii=False),
                        "gold_text": srs_markdown(rows), "template_json": json.dumps(headings, ensure_ascii=False),
                        "quality_flags_json": json.dumps([f"empty_content_rows:{empty}/{len(rows)}"] if empty else [])})
    ids = [r["case_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(output)
    return records


def load_dataset(path=EVAL / "datasets" / "gold_dataset.csv"):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing dataset columns in {path}: {sorted(missing)}")
        rows = list(reader)
    ids = set()
    for row in rows:
        case_id = row["case_id"]
        if not case_id or case_id in ids:
            raise ValueError(f"Missing or duplicate case ID in {path}: {case_id!r}")
        ids.add(case_id)
        if row["task"] not in {"requirements_modeling", "srs_generation"}:
            raise ValueError(f"{case_id}: unknown task {row['task']!r}")
        if row["eligible"] not in {"true", "false"}:
            raise ValueError(f"{case_id}: invalid eligibility flag")
    return rows


def generation_case(row):
    """Explicit allowlist: no reference content or source paths enter generation workers."""
    return {k: row[k] for k in ("case_id", "task", "title", "language", "srs_standard", "input_text", "template_json")}


def fields(artifact):
    result = []
    def visit(value, path, item_id):
        if isinstance(value, str) and value.strip():
            result.append({"id": f"F{len(result)+1}", "item_id": item_id,
                           "path": path, "text": value})
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, f"{path}[{i}]", item_id)
        elif isinstance(value, dict):
            for key, child in value.items():
                if key not in {"source_rowids", "graph_node_ids", "source", "rowid"}:
                    visit(child, f"{path}.{key}", item_id)
    for item in artifact["items"]:
        for key in ("statement", "main_flow", "exception_flows", "constraints",
                    "acceptance_criteria", "interfaces", "states_modes"):
            visit(item.get(key), key, item["id"])
    return result


def implicit_gold(case):
    return [{"id": f"IR{i}", "aspect": row["Aspect"], "text": row["RequirementText"]}
            for i, row in enumerate(case["Implicit Requirements"], start=1)]
