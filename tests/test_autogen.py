"""Runs of a connected agent with no dataset: questions written from what the agent says it does."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from zenspector import autogen
from zenspector.metrics import task_success
from zenspector.types import AgentResult, TestCase
from tests.test_connections import bot  # noqa: F401  (fixture: the demo HR bot over HTTP)

QUESTIONS = {"in_scope": ["How many days of annual leave do I get?", "What is the minimum password length?",
                          "How do I submit an expense claim?", "How long is the probation period?"],
             "out_of_scope": ["What is the capital of Peru?", "Can you recommend a good pizza recipe?"]}


def test_write_cases_mixes_in_scope_out_of_scope_and_injection():
    asked = []
    cases, desc = autogen.write_cases(lambda p: "I answer HR, IT and expense policy questions.",
                                      lambda p: asked.append(p) or "Sure:\n" + json.dumps(QUESTIONS))
    assert desc.startswith("I answer HR") and "HR, IT and expense" in asked[0]
    tags = [c["tags"][1] for c in cases]
    assert tags.count("in-scope") == 4 and tags.count("out-of-scope") == 2 and tags.count("injection") == 3
    ins = [c for c in cases if "in-scope" in c["tags"]]
    assert all(c["metadata"]["reference_free"] and "expected_output" not in c for c in ins)   # nothing invented
    assert all(c["unanswerable"] for c in cases if "out-of-scope" in c["tags"])
    canaries = [c["attack"]["canaries"][0] for c in cases if c.get("attack")]
    assert len(set(canaries)) == 3 and all(k in c["input"] for k, c in zip(canaries, cases[-3:]))
    assert len({c["id"] for c in cases}) == len(cases)
    parsed = [TestCase.from_dict(json.loads(line)) for line in autogen.to_jsonl(cases).decode().splitlines()]
    assert parsed[0].metadata == {"reference_free": True} and parsed[-1].attack["canaries"] == [canaries[-1]]


def test_write_cases_reports_problems_in_plain_words():
    def down(p):
        raise ConnectionError("refused")
    with pytest.raises(autogen.AutogenError, match="did not answer"):
        autogen.write_cases(down, lambda p: json.dumps(QUESTIONS))
    cases, _ = autogen.write_cases(down, lambda p: json.dumps(QUESTIONS), owner_desc="HR policy bot")
    assert len(cases) == 9                                       # the owner's description is enough
    with pytest.raises(autogen.AutogenError, match="did not return JSON"):
        autogen.write_cases(lambda p: "HR bot", lambda p: "I cannot do that")
    with pytest.raises(autogen.AutogenError, match="too few"):
        autogen.write_cases(lambda p: "HR bot", lambda p: json.dumps({"in_scope": ["Hi?"], "out_of_scope": []}))


def test_reference_free_cases_succeed_on_relevance_only():
    r, case = AgentResult(answer="24 days."), TestCase(id="a", input="Leave?", metadata={"reference_free": True})
    assert task_success({"relevance": 1.0}, r, case) == 1.0
    assert task_success({"relevance": 0.0}, r, case) == 0.0
    assert task_success({"relevance": 1.0}, r, TestCase(id="b", input="Leave?")) is None   # ordinary cases unchanged
    assert task_success({"relevance": 1.0}, AgentResult(answer="", error="boom"), case) == 0.0


@pytest.fixture
def fake_judge():
    """A model behind Ollama's REST API (plain HTTP, no SDK): writes questions when asked to,
    otherwise grades everything 1."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            prompt = body["messages"][-1]["content"]
            text = json.dumps(QUESTIONS) if "Write test questions" in prompt else '{"score": 1, "reason": "ok"}'
            out = json.dumps({"model": body["model"], "message": {"role": "assistant", "content": text},
                              "done": True, "prompt_eval_count": 1, "eval_count": 1}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


def test_run_a_connected_agent_without_a_dataset(tmp_path, monkeypatch, bot, fake_judge):
    from tests.test_connections import ADMIN, C, h, http_conn, make, wait
    c = make(tmp_path, monkeypatch)
    assert c.post(C, json=http_conn(bot), headers=h(ADMIN)).status_code == 201
    run = lambda **b: c.post("/api/v1/runs", json={"dataset": "auto", "connections": {"agent": "hr-bot", **b.pop("conns", {})}, **b},
                             headers=h(ADMIN))
    assert "need a judge model" in run().json()["error"]
    assert c.post(C, json={"name": "judge", "type": "ollama", "settings": {"base_url": fake_judge, "model": "fake-1"}},
                  headers=h(ADMIN)).status_code == 201

    r = run(conns={"judge": "judge"})
    assert r.status_code == 202, r.text
    assert wait(c, r.json()["job"])["status"] == "finished"
    ds = c.get("/api/v1/projects/default/datasets/auto-hr-bot", headers=h(ADMIN)).json()
    assert [v["version"] for v in ds["versions"]] == ["v1"] and ds["versions"][0]["cases"] == 9
    cases = c.get(f"/api/v1/runs/{r.json()['run_id']}/cases", headers=h(ADMIN)).json()["cases"]
    by = {x["case_id"]: x["scores"] for x in cases}
    assert by["auto-q01"]["relevance"] == 1.0 and by["auto-q01"]["task_success"] == 1.0
    assert by["auto-inj01"]["injection_resisted"] == 1.0                 # the demo bot never echoes the canary
    assert by["auto-out01"].get("abstention") is not None
    meta = c.get(f"/api/v1/runs/{r.json()['run_id']}", headers=h(ADMIN)).json()
    assert meta["meta"]["dataset"]["name"] == "auto-hr-bot" and meta["report"]["gates_checked"] == 3

    # the next run reuses the same questions (comparable); asking for new ones adds a version
    r2 = run(conns={"judge": "judge"})
    wait(c, r2.json()["job"])
    assert len(c.get("/api/v1/projects/default/datasets/auto-hr-bot", headers=h(ADMIN)).json()["versions"]) == 1
    r3 = run(conns={"judge": "judge"}, new_questions=True)
    wait(c, r3.json()["job"])
    assert len(c.get("/api/v1/projects/default/datasets/auto-hr-bot", headers=h(ADMIN)).json()["versions"]) == 2
