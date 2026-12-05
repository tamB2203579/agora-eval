"""Approved evaluation matrix; no production defaults are changed."""
import os
from pathlib import Path

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
BACKEND = Path(os.environ.get("AGORA_BACKEND_DIR", ROOT / "backend")).expanduser().resolve()
GENERATION_MODEL = os.environ.get("EVAL_GENERATION_MODEL", "gpt-6-luna")
JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "deepseek-v4.1-flash")
MAX_TOKENS = 4096
TEMPERATURE = 1.0
VARIANTS = {
    "agora_full": {"oasis": "protocol", "tkg": True, "live_update": True},
    "agora_unverified": {"oasis": "protocol", "tkg": True, "live_update": True, "evidence_gate": False},
    "agora_no_tkg": {"oasis": "protocol", "tkg": False, "live_update": False},
    "agora_no_oasis": {"oasis": "disabled", "tkg": True, "live_update": False},
    "agora_static_tkg": {"oasis": "protocol", "tkg": True, "live_update": False},
    "agora_free_chat": {"oasis": "free_chat", "tkg": False, "live_update": False},
}
TASK_SYSTEMS = {
    "requirements_modeling": ["prompting", *VARIANTS, "iredev"],
    "srs_generation": ["agora_full", "metagpt", "iredev", "agent4re"],
}


def generation_settings():
    return {"model": GENERATION_MODEL, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE}
