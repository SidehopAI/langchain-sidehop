"""Tests for what this package adds, against a stub of the API."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from pydantic import BaseModel

from langchain_sidehop import ChatSidehop, list_models

ANSWER = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "glm-5.3",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "Hello",
                "reasoning_content": "Hmm",
            },
        }
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
}
MODELS = [
    {
        "id": "glm-5.3",
        "owned_by": "Z.ai",
        "context_length": 1048576,
        "endpoint": "/v1/chat/completions",
        "pricing": {"input": 0.47, "output": 1.57},
        "capabilities": {"tool_calls": True},
        "service_tiers": {"eco": {}},
        "zdr": {"pricing": {}},
    },
    {"id": "arlen-1", "owned_by": "Abliteration AI"},
    {"id": "glm-4.7-flash-heretic", "owned_by": "Z.ai"},
    {"id": "clef-2", "owned_by": "Cloudflare", "endpoint": "/v1/decisions"},
]


class Api(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, kind, body):
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        data = [{"object": "model", "created": 0, **m} for m in MODELS]
        self.send("application/json", json.dumps({"data": data}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append((self.headers["authorization"], body))
        if not body.get("stream"):
            answer = json.loads(json.dumps(ANSWER))
            if "response_format" in body:
                answer["choices"][0]["message"]["content"] = '{"name": "Rex"}'
            self.send("application/json", json.dumps(answer).encode())
            return
        chunk = {**ANSWER, "object": "chat.completion.chunk"}
        del chunk["usage"]
        deltas = [{"reasoning_content": "Hm"}, {"reasoning_content": "m"}]
        deltas += [{"content": "Hel"}, {"content": "lo"}]
        chunks = [
            {**chunk, "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
            for d in deltas
        ]
        chunks.append({**chunk, "choices": [], "usage": ANSWER["usage"]})
        events = [f"data: {json.dumps(c)}\n\n" for c in chunks]
        self.send("text/event-stream", ("".join(events) + "data: [DONE]\n\n").encode())


@pytest.fixture
def api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
    server.requests = []
    server.url = f"http://127.0.0.1:{server.server_port}/v1"
    Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def make(api, **kwargs):
    return ChatSidehop(
        **{"model": "glm-5.3", "api_key": "sk-test", "base_url": api.url, **kwargs}
    )


def test_invoke(api):
    message = make(api, temperature=0, max_tokens=50).invoke("Hi")
    assert message.content == "Hello"
    assert message.additional_kwargs["reasoning_content"] == "Hmm"
    assert message.usage_metadata["total_tokens"] == 7
    assert message.response_metadata["model_provider"] == "sidehop"
    auth, body = api.requests[0]
    assert auth == "Bearer sk-test"
    assert body == {
        "model": "glm-5.3",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0,
        "max_tokens": 50,
        "stream": False,
    }


async def test_async_invoke(api):
    message = await make(api).ainvoke("Hi")
    assert message.additional_kwargs["reasoning_content"] == "Hmm"


def test_stream(api):
    chunks = list(make(api).stream("Hi"))
    full = chunks[0]
    for chunk in chunks[1:]:
        full += chunk
    assert full.content == "Hello"
    assert full.additional_kwargs["reasoning_content"] == "Hmm"
    assert full.usage_metadata["total_tokens"] == 7
    assert full.response_metadata["model_provider"] == "sidehop"


def test_zdr_and_eco(api):
    model = make(api, zdr=True, service_tier="eco", extra_body={"seed": 1})
    model.invoke("Hi")
    model.invoke("Hi", zdr=False)
    first, second = (body for _, body in api.requests)
    assert (first["zdr"], first["service_tier"], first["seed"]) == (True, "eco", 1)
    assert second["zdr"] is False


def test_structured_output_uses_a_schema(api):
    class Pet(BaseModel):
        name: str

    assert make(api).with_structured_output(Pet).invoke("Hi") == Pet(name="Rex")
    assert api.requests[0][1]["response_format"]["type"] == "json_schema"


def test_missing_key(monkeypatch):
    monkeypatch.delenv("SIDEHOP_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SIDEHOP_API_KEY"):
        ChatSidehop(model="glm-5.3")


def test_ignores_openai_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OPENAI_API_BASE", "https://example.com")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com")
    model = ChatSidehop(model="glm-5.3", api_key="sk-test")
    assert str(model.root_client.base_url) == "https://api.sidehop.com/v1/"
    assert model.root_client.api_key == "sk-test"


def test_key_is_hidden():
    model = ChatSidehop(model="glm-5.3", api_key="sk-secret")
    assert "sk-secret" not in repr(model)


def test_list_models(api):
    models = list_models(base_url=api.url)
    assert [m.id for m in models] == ["glm-5.3", "arlen-1", "glm-4.7-flash-heretic"]
    first = models[0]
    assert (first.input_price, first.output_price) == (0.47, 1.57)
    assert (first.tool_calls, first.zdr, first.eco) == (True, True, True)
    uncensored = list_models(uncensored=True, base_url=api.url)
    assert [m.id for m in uncensored] == ["arlen-1", "glm-4.7-flash-heretic"]
    assert [m.id for m in list_models(uncensored=False, base_url=api.url)] == [
        "glm-5.3"
    ]
