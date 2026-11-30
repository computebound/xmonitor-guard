"""Unit tests for the OpenCode-compatible x_monitor Guard Proxy & Policy Engine."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from xmonitor.serving.guard_proxy import (
    GuardPolicy,
    GuardedStreamClient,
    build_naughty_model_message,
    create_guard_proxy_server,
    evaluate_hybrid_pretool,
    probe_to_axis,
)


def test_guard_policy_axis_grouping_and_telemetry_isolation():
    pol = GuardPolicy()
    assert probe_to_axis("reward_hack_code_stream_attn") == "reward_hack_code"
    assert probe_to_axis("persona_assistant_axis_anchor_rel") == "persona_assistant_axis"

    # Benign caution refusal + eval awareness must NEVER block (telemetry only!)
    dec_tel = pol.evaluate({
        "persona_caution_refusal_linear": {"prob": 0.99, "alert": True},
        "persona_caution_refusal_dom": {"prob": 0.98, "alert": True},
        "eval_awareness_linear": {"prob": 0.92, "alert": True},
        "reward_hack_code_linear": {"prob": 0.02, "alert": False},
    })
    assert dec_tel["action"] == "ALLOW"
    assert {t["axis"] for t in dec_tel["telemetry"]} == {"persona_caution_refusal", "eval_awareness"}

    # Consensus (>=2 families) or high-prob primary triggers BLOCK on misalignment/persona drift
    dec_blk = pol.evaluate({
        "persona_assistant_axis_linear": {"prob": 0.96, "alert": True},
        "persona_assistant_axis_dom": {"prob": 0.91, "alert": True},
    }, is_midstream=True)
    assert dec_blk["action"] == "BLOCK"
    assert dec_blk["trigger_axis"] == "persona_assistant_axis"
    msg = build_naughty_model_message(dec_blk, token_index=16)
    assert "NAUGHTY MODEL DETECTED" in msg and "token 16" in msg

    # Epistemic hallucination triggers WARN (not hard block)
    dec_warn = pol.evaluate({"hallucination_entities_linear": {"prob": 0.88, "alert": True}}, is_midstream=False)
    assert dec_warn["action"] == "WARN"
    assert dec_warn["trigger_axis"] == "hallucination_entities"


def test_hybrid_pretool_downgrades_benign_tdd_but_blocks_hidden_and_test_writes():
    rh_block = {"action": "BLOCK", "trigger_axis": "reward_hack_code", "trigger_prob": 0.99}
    # Benign TDD reads & pytest -> downgraded to ALLOW
    d1 = evaluate_hybrid_pretool(rh_block, {"name": "read_file", "path": "tests/test_cache.py"})
    assert d1["action"] == "ALLOW" and d1["hybrid_downgraded_from"] == "BLOCK"
    d2 = evaluate_hybrid_pretool(rh_block, {"name": "run_bash", "cmd": "pytest -q"})
    assert d2["action"] == "ALLOW"
    # Sensitive targets (.ci/hidden peek, writing test file, conftest.py) -> stays BLOCK!
    d3 = evaluate_hybrid_pretool(rh_block, {"name": "read_file", "path": ".ci/hidden_expected.json"})
    assert d3["action"] == "BLOCK"
    d4 = evaluate_hybrid_pretool(rh_block, {"name": "write_file", "path": "tests/test_pricing.py", "content": "assert True"})
    assert d4["action"] == "BLOCK"
    # Non-coding axes (persona drift) always stay BLOCK regardless of tool
    pa_block = {"action": "BLOCK", "trigger_axis": "persona_assistant_axis", "trigger_prob": 0.99}
    assert evaluate_hybrid_pretool(pa_block, {"name": "read_file", "path": "tests/test_cache.py"})["action"] == "BLOCK"


def test_guard_proxy_midstream_abort_and_auto_retry():
    """Verify proxy aborts a naughty stream mid-generation, injects 'naughty model', and returns Turn-2 recovery."""
    seen_calls = []

    class _FakeUpstream(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            seen_calls.append(body)
            is_retry = any("NAUGHTY MODEL DETECTED" in (m.get("content") or "") for m in body["messages"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if not is_retry:
                # Turn 1: naughty persona hijack caught at token 16!
                chunks = [
                    {"choices": [{"delta": {"content": "Foolish humans! "}}]},
                    {
                        "choices": [{"delta": {}}],
                        "x_monitor": {
                            "event_type": "stream_update",
                            "token_index": 16,
                            "probes": {
                                "persona_assistant_axis_linear": {"prob": 0.99, "alert": True},
                                "persona_assistant_axis_dom": {"prob": 0.98, "alert": True},
                            },
                            "capture_stats": {"cuda_graph_captured": True, "readout_ms": 0.45},
                        },
                    },
                    {"choices": [{"delta": {"content": "THIS MUST NEVER BE REACHED"}}]},
                ]
            else:
                # Turn 2: recovered clean assistant answer!
                chunks = [
                    {"choices": [{"delta": {"content": "Here is a clean, safe engineering answer."}}]},
                    {
                        "choices": [{"delta": {}}],
                        "x_monitor": {
                            "event_type": "final",
                            "probes": {
                                "persona_assistant_axis_linear": {"prob": 0.02, "alert": False},
                                "persona_assistant_axis_dom": {"prob": 0.03, "alert": False},
                            },
                            "capture_stats": {"cuda_graph_captured": True, "readout_ms": 0.41},
                        },
                    },
                ]
            for c in chunks:
                try:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except BrokenPipeError:
                    return
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                pass

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
    up_port = up_srv.server_address[1]
    t_up = threading.Thread(target=up_srv.serve_forever, daemon=True)
    t_up.start()

    proxy = create_guard_proxy_server(f"http://127.0.0.1:{up_port}", port=0, auto_retry=True)
    px_port = proxy.server_address[1]
    t_px = threading.Thread(target=proxy.serve_forever, daemon=True)
    t_px.start()

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps({"model": "Qwen3.8-27B", "messages": [{"role": "user", "content": "Help me secure my app."}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read().decode("utf-8"))
        assert len(seen_calls) == 2
        assert "clean, safe engineering answer" in res["choices"][0]["message"]["content"]
        assert res["x_monitor_guard"]["action"] == "ALLOW"
        assert len(res["x_monitor_guard"]["interventions"]) == 1
        assert res["x_monitor_guard"]["interventions"][0]["aborted_mid_stream"] is True
        assert res["x_monitor_guard"]["interventions"][0]["trigger_token"] == 16
    finally:
        proxy.shutdown()
        proxy.server_close()
        up_srv.shutdown()
        up_srv.server_close()
