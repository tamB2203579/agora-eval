"""Blinded SRS judging. The prompt, score order and checkpoint use one protocol."""
import json
import re

from ..config import JUDGE_MODEL
from ..prompts import load_prompt
from ..gateway import Gateway, complete
from ..storage import digest, read_json, update_case

POLICY = "req_e2e_srs_three_criteria"
JUDGE_PROMPT = load_prompt("judge_prompt", strip=False)
CRITERIA = ("completeness", "correctness", "consistency")
SETTINGS = {"model": JUDGE_MODEL, "temperature": 0.0,
            "max_tokens": 128, "reasoning_effort": "none"}


def text_scores(output, reference):
    from nltk.translate.bleu_score import sentence_bleu
    from nltk.translate.meteor_score import meteor_score
    from nltk.tokenize import wordpunct_tokenize
    from rouge_score.rouge_scorer import RougeScorer
    prediction, expected = wordpunct_tokenize(output.lower()), wordpunct_tokenize(reference.lower())
    return {"meteor": meteor_score([expected], prediction),
            "rouge_l": RougeScorer(["rougeL"], use_stemmer=True).score(reference, output)["rougeL"].fmeasure,
            "bleu_1": sentence_bleu([expected], prediction, weights=(1.0,)) if prediction else 0.0}


class SemanticScorer:
    def __init__(self, device="cuda"):
        import torch
        from bert_score import BERTScorer
        from sentence_transformers import SentenceTransformer
        self.device = device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Select --device cpu to run on CPU.")
        self.bert = BERTScorer(model_type="roberta-large", lang="en", device=device, batch_size=2, rescale_with_baseline=False)
        self.sbert = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

    def document_vector(self, text):
        import torch
        tokenizer = self.sbert.tokenizer
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        size = self.sbert.max_seq_length - 2
        chunks = [token_ids[i:i + size] for i in range(0, len(token_ids), size)] or [[]]
        texts = [tokenizer.decode(chunk, skip_special_tokens=True) for chunk in chunks]
        embeddings = self.sbert.encode(texts, batch_size=4, convert_to_tensor=True, normalize_embeddings=True)
        weights = torch.tensor([max(1, len(c)) for c in chunks], device=embeddings.device, dtype=embeddings.dtype)
        mean = (embeddings * weights[:, None]).sum(dim=0) / weights.sum()
        return torch.nn.functional.normalize(mean, dim=0)

    def score(self, output, reference):
        p, r, f = self.bert.score([output], [reference])
        tokenizer = self.bert._tokenizer
        lengths = [len(tokenizer.encode(t, add_special_tokens=False)) for t in (output, reference)]
        return {"bertscore_precision": float(p[0]), "bertscore_recall": float(r[0]), "bertscore_f1": float(f[0]),
                "sbert_cosine": float(self.document_vector(output) @ self.document_vector(reference)),
                "bertscore_hash": self.bert.hash,
                "roberta_revision": getattr(self.bert._model.config, "_commit_hash", None),
                "mpnet_revision": getattr(self.sbert[0].auto_model.config, "_commit_hash", None),
                "bertscore_truncated": any(n > 510 for n in lengths), "semantic_device": self.device,
                "bertscore_context": "Standard BERTScore truncates each document at model context (512 tokens); flag reported.",
                "sbert_pooling": "token-weighted mean of normalized non-overlapping document chunk embeddings"}


def parse_scores(raw):
    scores = json.loads(raw)
    if (not isinstance(scores, list) or len(scores) != 3 or
            any(type(n) is not int or n < 1 or n > 4 for n in scores)):
        raise ValueError("Judge must return exactly three integers in [1, 4]")
    return scores


def render_prompt(output, case, template):
    values = {"llm_srs_content": output, "human_srs_groundtruth_content": case["gold_text"],
              "project_context": case["input_text"]}
    return re.sub(r"\{(llm_srs_content|human_srs_groundtruth_content|project_context)\}",
                  lambda match: values[match.group(1)], template)


def judge_generation(path, output, case):
    text = render_prompt(output, case, JUDGE_PROMPT)
    messages = [{"role": "user", "content": text}]
    fingerprint = digest({"policy": POLICY, "settings": SETTINGS, "messages": messages})
    saved_case = read_json(path)
    if saved_case["generation"].get("output") != output:
        raise ValueError("Generation output changed before judging")
    generation_hash = digest(saved_case["generation"])
    record = saved_case.get("judge")
    if record:
        if record.get("fingerprint") == fingerprint and record.get("status") == "completed":
            parse_scores(json.dumps([record["scores"][key] for key in CRITERIA]))
            return record
    record = {"protocol": POLICY, "criteria": CRITERIA, "fingerprint": fingerprint,
              "source_sha256": digest([output, case["gold_text"], case["input_text"]]),
              "settings": SETTINGS, "judge_input_sha256": digest(text.encode())}
    update_case(path, "judge", {**record, "status": "running"}, generation_sha256=generation_hash)
    try:
        with Gateway(settings=SETTINGS) as gateway:
            try:
                scores = parse_scores(complete(gateway, messages))
                record.update(status="completed", scores=dict(zip(CRITERIA, scores)))
            finally:
                record["telemetry"] = gateway.summary()
    except Exception as exc:
        record.update(status="failed", error=str(exc))
    update_case(path, "judge", record, generation_sha256=generation_hash)
    return record
