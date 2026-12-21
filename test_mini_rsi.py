import json
import pytest
import agent, main
from data import D, load, norm, read, score


def mock(role, p):
    if role == "learner":
        return json.dumps(
            {
                "skills": [
                    dict(
                        id="S001",
                        name="MOCK",
                        description="MOCK",
                        instructions={
                            k: (
                                "KEEP"
                                if p["library"] and k != "check"
                                else "MOCK " + str(len(str(p["library"])))
                            )
                            for k in agent.PARTS
                        },
                    )
                ]
            }
        )
    if role == "selector":
        return '{"skill_id":"S001"}'
    return json.dumps(
        dict(action="read", title=p["titles"][0])
        if p["turn"] == 1
        else dict(action="finish", answer="MOCK")
    )


def test_sample():
    seen = []
    out = D / "expanded"
    m = load(out / "manifest.json")
    for k in ("L1", "L2", "L3", "test", "smoke"):
        rows = load(out / f"{k}.json")
        assert [r["id"] for r in rows] == m["groups"][k]
        if k != "smoke":
            n = 10 if k == "test" else 3
            assert (
                len(rows) == n * 10
                and sum(r["type"] == "bridge" for r in rows) == 7 * n
            )
        seen += rows
    assert (
        len({r["id"] for r in seen}) == len({norm(r["question"]) for r in seen}) == 192
    )
    assert len(set(m["excluded_test_ids"])) == 40
    assert not set(m["excluded_test_ids"]) & set(m["groups"]["test"])


def test_feedback():
    assert score("The CAT!", "cat") == (1, 1)
    assert score("no", "no way") == score("noanswer", "noanswer x") == (0, 0)
    assert score("x x", "x y") == (0, 0.5)
    assert score("", "Paris") == (0, 0)


def test_tool():
    ctx = {"title": ["one"], "sentences": [["x"]]}
    assert read(ctx, "one") == [(0, "x")]
    assert "error" in read(ctx, "../two")
    pred, steps, reads = agent.execute(
        lambda *_: '{"action":"read","title":"one"}', "q", ctx, None
    )
    assert not pred and len(steps) == 4 and len(reads) == 3 and "error" in steps[-1]


def test_roles():
    a = dict(id="S1", name="a", description="d", instructions="ONLY")
    lib = [a, dict(a, id="S2", instructions="SECRET")]
    assert agent.select_skill(None, "q", []) == (None, "empty_library")
    for raw, state in [
        ('{"skill_id":null}', "none"),
        ('{"skill_id":"S3"}', "invalid"),
        ("bad", "invalid"),
    ]:
        assert agent.select_skill(lambda *_: raw, "q", lib) == (None, state)

    def stub(role, p):
        if role == "selector":
            assert set(p) == {"question", "catalog"} and "instructions" not in str(p)
            return '{"skill_id":"S1"}'
        assert "SECRET" not in str(p) and p["skill"] == "ONLY"
        return '{"action":"finish","answer":"x"}'

    skill, state = agent.select_skill(stub, "q", lib)
    assert state == "selected"
    agent.execute(stub, "q", {"title": []}, skill)
    for raw in [
        "bad",
        json.dumps({"skills": [a, a]}),
        json.dumps({"skills": [dict(a, name="x" * 61)]}),
    ]:
        assert agent.learn(lambda *_: raw, [a], [])["new"] == [a]


def test_loop(tmp_path, monkeypatch):
    learner = main.learn
    seen = []

    def spy(call, lib, records):
        assert all(r["group"].startswith("L") for r in records)
        seen.extend(r["id"] for r in records)
        return learner(call, lib, records)

    monkeypatch.setattr(main, "learn", spy)
    folder = main.run("mock", 2500, tmp_path)
    assert len(seen) == 90
    assert len(list(folder.glob("skills_v*.json"))) == 4
    rows = [
        json.loads(s)
        for s in (folder / "records.jsonl").read_text(encoding="utf8").splitlines()
    ]
    assert len(rows) == 490 and not set(seen) & {r["id"] for r in rows[90:]}
    assert [r["group"] for r in rows[90:]] == [
        f"V{i}" for i in range(4) for _ in range(100)
    ]
    assert not (folder / "skills.json").exists()
    assert not list(folder.glob("*.png"))



def test_limit(tmp_path):
    with pytest.raises(RuntimeError, match="budget_exhausted"):
        main.run("mock", 2, tmp_path)
    config = load(next(tmp_path.glob("*/config.json")))
    assert config["requests"] == 2 and config["status"] == "incomplete"


def test_auth(tmp_path, monkeypatch):
    for k, v in dict(
        API_KEY="dummy", API_BASE_URL="https://example.invalid/v1", MODEL_NAME="test"
    ).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(
        agent.requests,
        "post",
        lambda *a, **kw: type("Response", (), {"status_code": 401})(),
    )
    with pytest.raises(RuntimeError, match="infrastructure_error"):
        main.run("smoke", 20, tmp_path)
    assert load(tmp_path / "status.json")["requests"] == 1


def test_local_keyless(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_LOCAL_HTTP", "1")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("MODEL_NAME", "test")
    monkeypatch.delenv("API_KEY", raising=False)

    class Response:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": '{"skill_id":null}'}}]}

    def post(self, url, **kw):
        assert not self.trust_env and "Authorization" not in kw["headers"]
        assert url.endswith("/v1/chat/completions")
        return Response()

    monkeypatch.setattr(agent.requests.Session, "post", post)
    call = agent.client(tmp_path, "smoke", 1, {})
    call.id = call.group = "fixture"
    assert call("selector", {}) == '{"skill_id":null}'
    monkeypatch.setenv("API_KEY", "dummy")
    with pytest.raises(ValueError):
        agent.client(tmp_path, "smoke", 1, {})


def test_schema_only_for_learner(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_LOCAL_HTTP", "1")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("MODEL_NAME", "test")
    monkeypatch.delenv("API_KEY", raising=False)
    sent = []

    def post(self, url, **kw):
        sent.append(kw["json"])

        class Response:
            status_code = 200

            def json(self):
                return {"choices": [{"message": {"content": '{"skills":[]}'}}]}

        return Response()

    monkeypatch.setattr(agent.requests.Session, "post", post)
    call = agent.client(tmp_path, "run", 3, {})
    call.group = call.id = "fixture"
    for role in ("selector", "executor", "learner"):
        call(role, {})
    assert "response_format" not in sent[0]
    assert "response_format" not in sent[1]
    spec = sent[2]["response_format"]["json_schema"]
    assert spec["strict"]
    array = spec["schema"]["properties"]["skills"]
    assert array["maxItems"] == 1
    assert set(array["items"]["properties"]["instructions"]["required"]) == set(
        agent.PARTS
    )


def test_context_guard():
    big = {
        "records": [
            {"gold": "ok", "steps": [{"raw": "read", "observation": "字" * 40000}]}
        ]
    }
    msgs, compact = agent.messages_for("learner", big)
    assert compact and json.loads(msgs[-1]["content"])["records"] == [
        {"gold": "ok", "steps": [{"raw": "read"}]}
    ]
    assert "observation" in big["records"][0]["steps"][0]
    with pytest.raises(RuntimeError, match="context_budget_exceeded"):
        agent.messages_for("executor", big)
    with pytest.raises(ValueError, match="learning records required"):
        agent.learn(None, [], [{"group": "V0"}])


def test_no_labels_in_public_roles():
    payloads = []

    def reply(role, p):
        payloads.append(json.dumps(p))
        return (
            '{"skill_id":null}'
            if role == "selector"
            else '{"action":"finish","answer":"guess"}'
        )

    row = dict(
        id="id",
        type="bridge",
        question="question",
        context={"title": ["doc"]},
        answer="PRIVATE_GOLD",
        supporting_facts={"title": ["PRIVATE_SUPPORT"]},
    )
    agent.task(reply, row, [dict(id="S1", name="n", description="d", instructions={})])
    assert len(payloads) == 2 and "PRIVATE" not in str(payloads)


def test_paired():
    base = [
        dict(
            id=i,
            em=0,
            f1=0,
            doc_recall=0,
            full_coverage=0,
            kind="bridge" if i < 70 else "comparison",
        )
        for i in range(100)
    ]
    final = [dict(r) for r in base]
    final[1].update(em=1, f1=1)
    base[0].update(em=1, f1=1)
    pairs = main.paired(dict(V0=base, V1=base, V3=final))
    assert (
        pairs["V0"]["metrics"]["em"]["wins"]
        == pairs["V0"]["metrics"]["em"]["losses"]
        == 1
    )
    assert pairs["V1"]["metrics"]["em"]["ties"] == 98
    with pytest.raises(ValueError):
        main.paired(dict(V0=base, V1=base, V3=final[::-1]))


def test_retry_counts_and_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("ALLOW_LOCAL_HTTP", "1")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("MODEL_NAME", "test")
    monkeypatch.delenv("API_KEY", raising=False)
    attempts = []

    class Reply:
        def __init__(self, n):
            self.status_code = 502 if n == 2 else 200
            self.text = "timeout"

        def json(self):
            return {"choices": [{"message": {"content": '{"skill_id":null}'}}]}

    def send(*args, **kw):
        attempts.append(kw)
        return Reply(len(attempts))

    monkeypatch.setattr(agent.requests.Session, "post", send)
    monkeypatch.setattr(agent.time, "sleep", lambda t: None)
    old = tmp_path / "partial"
    old.mkdir()
    cfg = {"mode": "run"}
    c = agent.client(old, "run", 3, cfg)
    c.id = c.group = "fixture"
    c("selector", {})
    c("selector", {})
    assert [a["http"] for a in c.calls] == [200, 502, 200]
    with pytest.raises(RuntimeError, match="budget_exhausted"):
        c("selector", {})
    # Simulate an interruption just before the single retry.
    cfg.update(error="infrastructure_error")
    (old / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    (old / "calls.jsonl").write_text(
        "".join(json.dumps(a) + "\n" for a in c.calls[:2]), encoding="utf8"
    )
    with pytest.raises(ValueError, match="protocol changed"):
        agent.client(tmp_path, "run", 4, {"mode": "run"}, old)
    replay = agent.client(tmp_path, "run", 3, {"mode": "run"}, old)
    replay.id = replay.group = "fixture"
    replay("selector", {})
    assert len(attempts) == 3
    replay("selector", {})
    assert len(attempts) == 4 and replay.calls == c.calls


def test_resume_after_failed_retry(tmp_path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setenv("ALLOW_LOCAL_HTTP", "1")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("MODEL_NAME", "test")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)
    ok = Mock(status_code=200)
    ok.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    send = Mock(side_effect=[Mock(status_code=502), Mock(status_code=502), ok])
    monkeypatch.setattr(agent.requests.Session, "post", send)

    old = tmp_path / "interrupted"
    old.mkdir()
    cfg = {"mode": "run"}
    call = agent.client(old, "run", 3, cfg)
    call.id = call.group = "fixture"
    with pytest.raises(RuntimeError, match="infrastructure_error"):
        call("selector", {})
    assert [c["http"] for c in call.calls] == [502, 502]
    cfg.update(error="infrastructure_error")
    (old / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    original = (old / "calls.jsonl").read_bytes()

    resumed = agent.client(tmp_path, "run", 3, {"mode": "run"}, old)
    resumed.id = resumed.group = "fixture"
    assert resumed("selector", {}) == "ok"
    assert [c["http"] for c in resumed.calls] == [502, 502, 200]
    assert (old / "calls.jsonl").read_bytes() == original
    with pytest.raises(RuntimeError, match="budget_exhausted"):
        resumed("selector", {})
    assert send.call_count == 3


def test_archive_replay(tmp_path, monkeypatch):
    """Replay the latest complete fresh run using recorded completions, never the API."""
    runs = [
        f.parent
        for f in main.OUT.glob("RUN_*/protocol.json")
        if "3 x 30" in load(f)["plan"]
        and load(f.parent / "config.json")["status"] == "complete"
    ]
    if not runs:
        pytest.skip("No completed fresh run")
    src = sorted(runs)[-1]
    logs = [
        json.loads(line)
        for line in (src / "calls.jsonl").read_text(encoding="utf8").splitlines()
    ]

    def replay(role, payload):
        messages, compact = agent.messages_for(role, payload)
        while True:
            item = logs[len(replay.calls)]
            replay.calls.append(item)
            assert (item["role"], item["group"], item["id"]) == (
                role,
                replay.group,
                replay.id,
            )
            assert item["compact"] == compact
            assert item["content_bytes"] == sum(
                len(m["content"].encode()) for m in messages
            )
            if item["status"] == "ok":
                return item["response"]

    replay.calls = []
    monkeypatch.setattr(main, "client", lambda *args: replay)
    dst = main.run("run", 700, tmp_path)
    assert not list(dst.glob("*.md"))
    assert not list(dst.glob("*.png"))
    assert not (dst / "skills.json").exists()
    assert len(replay.calls) == len(logs)
    for name in (
        "records.jsonl",
        "metrics.json",
        "frozen.json",
        "paired.json",
        *(f"skills_v{i}.json" for i in range(4)),
        "update1.json",
        "update2.json",
        "update3.json",
    ):
        assert (dst / name).read_bytes() == (src / name).read_bytes()


def test_checklist():
    parts = dict(locate="First.", check="Second.", submit="Third.")
    entry = dict(id="S001", name="test", description="fixture", instructions=parts)

    def learner(*_):
        return json.dumps(dict(skills=[entry]))

    assert agent.learn(learner, [], [])["new"][0]["instructions"] == parts
    parts["submit"] = "x" * 251
    assert agent.learn(learner, [], [])["status"] == "invalid"
    del parts["submit"]
    assert agent.learn(learner, [], [])["status"] == "invalid"


def test_patch_and_evidence():
    from data import evidence

    skill = dict(
        id="S001",
        name="name",
        description="scope",
        instructions=dict(locate="a", check="b", submit="c"),
    )
    delta = dict(locate="KEEP", check="d", submit="KEEP")
    cb = lambda *_: json.dumps({"skills": [dict(skill, instructions=delta)]})
    h = agent.learn(cb, [skill], [])
    assert h["new"][0]["instructions"] == dict(locate="a", check="d", submit="c")
    assert h["changed"] == ["check"] and skill["instructions"]["check"] == "b"
    delta["submit"] = "e"
    assert agent.learn(cb, [skill], [])["status"] == "invalid"
    good = dict(title="a", observation=[[0, "x"]])
    r = evidence(
        [good, good, dict(title="b", observation={"error": "unknown title"})],
        {"title": ["a", "a", "b"]},
    )
    assert r["doc_recall"] == 0.5 and not r["full_coverage"]
    assert main.exact_p(0, 0) == 1 and main.exact_p(6, 0) == 0.03125


def test_published_skill_snapshots():
    from pathlib import Path

    root = Path("reference_results")
    names = [f"skills_v{i}.json" for i in range(4)]
    assert sorted(p.name for p in root.iterdir() if not p.name.startswith(".")) == names
    v0, v1, v2, v3 = [load(root / name) for name in names]
    assert v0 == [] and len(v1) == len(v2) == 1
    assert v1[0]["id"] == "S001"
    for version in (v1, v2):
        parts = version[0]["instructions"]
        assert set(parts) == set(agent.PARTS)
        assert all(isinstance(v, str) and v.strip() for v in parts.values())
    assert v1[0]["instructions"]["check"] != v2[0]["instructions"]["check"]
    v1[0]["instructions"]["check"] = v2[0]["instructions"]["check"]
    assert v1 == v2 == v3
    assert (root / names[2]).read_bytes() == (root / names[3]).read_bytes()
