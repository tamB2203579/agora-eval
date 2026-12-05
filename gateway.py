"""Loopback API gateway with in-memory token and request accounting.

Providers do not expose pure inference duration here. API duration includes network,
queueing and provider processing and is deliberately reported under a separate name.
"""
from contextlib import AbstractContextManager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import json
import threading
import time

import httpx
from dotenv import dotenv_values

from .config import BACKEND, EVAL, generation_settings


class Gateway(AbstractContextManager):
    def __init__(self, settings=None, upstream=None):
        env = {**dotenv_values(BACKEND.parent / ".env"), **dotenv_values(EVAL / ".env"), **os.environ} if upstream is None else upstream
        self.upstream = str(env["LLM_BASE_URL"]).rstrip("/")
        self.key = env["LLM_API_KEY"]
        self.settings = settings or generation_settings()
        self.records, self.lock = [], threading.Lock()
        self.client = httpx.Client(timeout=180, headers={"Authorization": f"Bearer {self.key}"})
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.path.rstrip("/") != "/v1/models":
                    self.send_error(404)
                    return
                payload = {"object": "list", "data": [{"id": gateway.settings["model"], "object": "model"}]}
                self.reply(200, json.dumps(payload).encode())

            def reply(self, status, body, content_type="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                endpoint = self.path.removeprefix("/v1")
                if endpoint not in ("/chat/completions", "/embeddings"):
                    self.send_error(404)
                    return
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                stream = bool(payload.pop("stream", False))
                payload.pop("stream_options", None)
                if endpoint == "/chat/completions":
                    payload.pop("max_completion_tokens", None)
                    payload.update(gateway.settings)
                started = time.perf_counter()
                try:
                    response = gateway.client.post(gateway.upstream + endpoint, json=payload)
                    status = response.status_code
                    try:
                        body = response.json()
                    except ValueError:
                        body = {"error": {"type": "non_json_provider_response"}}
                except httpx.HTTPError as exc:
                    status, body = 502, {"error": {"type": type(exc).__name__}}
                duration = time.perf_counter() - started
                record = {"endpoint": endpoint, "http_status": status, "usage": body.get("usage"),
                          "request_seconds": duration,
                          "truncated": sum(c.get("finish_reason") == "length" for c in body.get("choices", []))}
                with gateway.lock:
                    gateway.records.append(record)
                if stream and status == 200 and endpoint == "/chat/completions":
                    # Present the completion through the streaming SDK interface.
                    chunks = []
                    for choice in body.get("choices", []):
                        message = dict(choice["message"])
                        for i, tool in enumerate(message.get("tool_calls") or []):
                            tool["index"] = i
                        chunks.append({"id": body["id"], "object": "chat.completion.chunk", "created": body.get("created", 0),
                                       "model": body.get("model"), "choices": [{"index": choice.get("index", 0), "delta": message, "finish_reason": None}]})
                        chunks.append({"id": body["id"], "object": "chat.completion.chunk", "created": body.get("created", 0),
                                       "model": body.get("model"), "choices": [{"index": choice.get("index", 0), "delta": {}, "finish_reason": choice.get("finish_reason")}], "usage": body.get("usage")})
                    encoded = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
                    self.reply(status, encoded.encode(), "text/event-stream")
                else:
                    self.reply(status, json.dumps(body).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.client.close()

    def summary(self):
        records = list(self.records)
        chat = [r for r in records if r["endpoint"] == "/chat/completions"]
        usage = [r["usage"] for r in chat if r.get("usage")]
        complete = len(usage) == len(chat)
        tokens = {k: sum(u.get(src, 0) for u in usage) if complete else None for k, src in
                  (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"), ("total_tokens", "total_tokens"))}
        return {**tokens, "usage_complete": complete, "llm_calls": len(chat),
                "known_input_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
                "known_output_tokens": sum(u.get("completion_tokens", 0) for u in usage),
                "known_total_tokens": sum(u.get("total_tokens", 0) for u in usage),
                "failed_calls": sum(r["http_status"] >= 400 for r in records),
                "truncated_calls": sum(r["truncated"] for r in chat),
                "request_seconds": sum(r["request_seconds"] for r in chat), "inference_seconds": None,
                "embedding_calls": len(records) - len(chat), "inference_time_status": "not_exposed_by_provider"}


def client(gateway):
    from openai import OpenAI
    return OpenAI(base_url=gateway.url, api_key="eval-loopback", max_retries=0, timeout=190)


def complete(gateway, messages, *, allow_truncated=False, **kwargs):
    response = client(gateway).chat.completions.create(**gateway.settings, messages=messages, **kwargs)
    choice = response.choices[0]
    if choice.finish_reason == "length" and not allow_truncated:
        raise ValueError("Generation truncated at the fixed token budget")
    content = choice.message.content or ""
    if not content.strip():
        raise ValueError("Empty generation")
    return content
