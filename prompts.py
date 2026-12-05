"""Load evaluation prompt templates and validate their output contracts."""
import json
from pathlib import Path

PROMPT_FILE = Path(__file__).with_suffix(".json")


def load_prompt(name, *, strip=True, **values):
    lines = json.loads(PROMPT_FILE.read_text(encoding="utf-8"))[name]
    template = "\n".join(lines)
    if strip:
        template = template.strip()
    return template.format(**values) if values else template

def srs_prompt(case):
    headings = json.loads(case["template_json"])
    outline = "\n".join(" / ".join(h for h in pair if h) for pair in headings)
    return """Write a complete Software Requirements Specification in English, following IEEE 830-1998. Use the project input as evidence; label unknown facts TBD and assumptions explicitly. State testable functional/nonfunctional requirements with stable IDs and goal traceability. Return the complete document as Markdown. Keep it concise enough to finish within 2500 output tokens; cover every mandatory section without repetition. Follow these required headings in order:
{outline}""".format(outline=outline)


def output_prompt(case):
    return """Extract the actors and use cases of the software described below.
Return ONLY a JSON object with two arrays of strings: {"actors": [...], "usecases": [...]}.
Actors are external user roles or systems. Use cases are distinct user goals, named as short verb phrases.
Use only information supported by the project input. Do not invent capabilities.""" if case["task"] == "requirements_modeling" else srs_prompt(case)


def parse_modeling(raw):
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    data = json.loads(text)
    if not isinstance(data, dict) or any(not isinstance(data.get(k), list) or any(not isinstance(s, str) or not s.strip() for s in data[k]) for k in ("actors", "usecases")):
        raise ValueError("Invalid actor/use-case extraction")
    return data
