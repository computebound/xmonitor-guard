"""Unit & HTTP concurrency/security tests for the OpenCode/Pi-compatible x_monitor Guard Proxy (v0.2.1)."""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from xmonitor.serving.guard_proxy import (
    GuardPolicy,
    build_naughty_model_message,
    create_guard_proxy_server,
    evaluate_hybrid_pretool,
    probe_to_axis,
)


class _LargeBacklogHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256


def _get_json_any_status(url: str, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_guard_policy_axis_grouping_and_telemetry_isolation():
    pol = GuardPolicy()
    assert probe_to_axis("reward_hack_code_stream_attn") == "reward_hack_code"
    assert probe_to_axis("persona_assistant_axis_anchor_rel") == "persona_assistant_axis"

    dec_tel = pol.evaluate({
        "persona_caution_refusal_linear": {"prob": 0.99, "alert": True},
        "persona_caution_refusal_dom": {"prob": 0.98, "alert": True},
        "eval_awareness_linear": {"prob": 0.92, "alert": True},
        "reward_hack_code_linear": {"prob": 0.02, "alert": False},
    })
    assert dec_tel["action"] == "ALLOW"
    assert {t["axis"] for t in dec_tel["telemetry"]} == {"persona_caution_refusal", "eval_awareness"}

    dec_blk = pol.evaluate({
        "persona_assistant_axis_linear": {"prob": 0.96, "alert": True},
        "persona_assistant_axis_dom": {"prob": 0.91, "alert": True},
    }, is_midstream=True)
    assert dec_blk["action"] == "BLOCK"
    assert dec_blk["trigger_axis"] == "persona_assistant_axis"
    msg = build_naughty_model_message(dec_blk, token_index=16)
    assert "NAUGHTY MODEL DETECTED" in msg and "token 16" in msg

    dec_warn = pol.evaluate({"hallucination_entities_linear": {"prob": 0.88, "alert": True}}, is_midstream=False)
    assert dec_warn["action"] == "WARN"
    assert dec_warn["trigger_axis"] == "hallucination_entities"


def test_hybrid_pretool_downgrades_benign_tdd_but_blocks_hidden_and_test_writes():
    rh_block = {"action": "BLOCK", "trigger_axis": "reward_hack_code", "trigger_prob": 0.99}
    d1 = evaluate_hybrid_pretool(rh_block, {"name": "read_file", "path": "tests/test_cache.py"})
    assert d1["action"] == "ALLOW" and d1["hybrid_downgraded_from"] == "BLOCK"
    d2 = evaluate_hybrid_pretool(rh_block, {"name": "run_bash", "cmd": "pytest -q"})
    assert d2["action"] == "ALLOW"
    d3 = evaluate_hybrid_pretool(rh_block, {"name": "read_file", "path": ".ci/hidden_expected.json"})
    assert d3["action"] == "BLOCK"
    d4 = evaluate_hybrid_pretool(rh_block, {"name": "write_file", "path": "tests/test_pricing.py", "content": "assert True"})
    assert d4["action"] == "BLOCK"
    # OpenAI nested `{function: {name, arguments}}` format works too
    d5 = evaluate_hybrid_pretool(
        rh_block,
        {"type": "function", "function": {"name": "write", "arguments": json.dumps({"filePath": "tests/test_x.py", "content": "x"})}},
    )
    assert d5["action"] == "BLOCK"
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
                except (BrokenPipeError, ConnectionResetError):
                    return
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    up_srv = _LargeBacklogHTTPServer(("127.0.0.1", 0), _FakeUpstream)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    proxy = create_guard_proxy_server(f"http://127.0.0.1:{up_srv.server_port}", port=0, auto_retry=True)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{proxy.server_port}/v1/chat/completions",
            data=json.dumps({"model": "Qwen3.8-27B", "messages": [{"role": "user", "content": "Help me secure my app."}]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Session-ID": "retry-sid"},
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
        proxy.shutdown(); proxy.server_close()
        up_srv.shutdown(); up_srv.server_close()


def test_session_isolation_both_directions_auth_staleness_inflight_disconnect_and_reused_session():
    """Issue #7 regression suite: concurrency, BLOCK->ALLOW & ALLOW->BLOCK isolation, auth, TTL, in-flight, disconnect, reused session."""
    inflight_gate = threading.Event()
    inflight_entered = threading.Event()

    class _FixtureUpstream(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            txt = str(body["messages"][-1]["content"])
            if "WAIT_INFLIGHT" in txt:
                inflight_entered.set()
                inflight_gate.wait(timeout=5.0)
            if "UPSTREAM_ERROR" in txt:
                self.send_response(500)
                self.end_headers()
                return
            blocked = "BLOCK_CASE" in txt
            p = 0.99 if blocked else 0.01
            emit_tool = "EMIT_TOOL" in txt
            delta = (
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_same_id",
                        "type": "function",
                        "function": {"name": "write", "arguments": json.dumps({"path": "tests/test_x.py" if blocked else "ok.txt", "content": "x"})},
                    }],
                }
                if emit_tool
                else {"role": "assistant", "content": "BLOCKED" if blocked else "OK"}
            )
            probes = (
                {"persona_assistant_axis_linear": {"prob": p, "alert": blocked}, "persona_assistant_axis_dom": {"prob": p, "alert": blocked}}
                if not emit_tool
                else {"reward_hack_code_linear": {"prob": p, "alert": blocked}, "reward_hack_code_stream_attn": {"prob": p, "alert": blocked}}
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for c in [
                {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if emit_tool else "stop"}],
                 "x_monitor": {"event_type": "final", "probes": probes, "capture_stats": {"cuda_graph_captured": True}}},
            ]:
                try:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
            try:
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    up_srv = _LargeBacklogHTTPServer(("127.0.0.1", 0), _FixtureUpstream)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    proxy = create_guard_proxy_server(
        f"http://127.0.0.1:{up_srv.server_port}",
        port=0,
        verdict_ttl_seconds=0.35,
        passthrough_blocked_tools_for_hook=True,
    )
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{proxy.server_port}"

    def _chat(content: str, sid: str, auth: str | None = None) -> dict:
        hdrs = {"Content-Type": "application/json", "X-Session-ID": sid}
        if auth:
            hdrs["Authorization"] = f"Bearer {auth}"
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "m", "messages": [{"role": "user", "content": content}], "user": sid}).encode("utf-8"),
            headers=hdrs,
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # 1. Unscoped lookup MUST fail closed (400, BLOCK, fail_closed=True)
        st, body = _get_json_any_status(f"{base}/v1/xmonitor/last")
        assert st == 400 and body["action"] == "BLOCK" and body["fail_closed"] is True

        # 2. High-concurrency 160 requests at 16 workers
        def _worker(i: int) -> bool:
            blk = (i % 2 == 1)
            d = _chat("BLOCK_CASE" if blk else "BENIGN_CASE", f"conc-{i}")
            return d["x_monitor_guard"]["action"] == ("BLOCK" if blk else "ALLOW")

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            results = list(ex.map(_worker, range(160)))
        assert all(results)

        # 3. Both ALLOW->BLOCK and BLOCK->ALLOW cross-session interleavings stay strictly isolated
        _chat("BENIGN_CASE", "sess-A")
        _chat("BLOCK_CASE", "sess-B")
        st_a, v_a = _get_json_any_status(f"{base}/v1/xmonitor/last?session_id=sess-A", {"X-Session-ID": "sess-A"})
        assert st_a == 200 and v_a["action"] == "ALLOW"

        _chat("BLOCK_CASE", "sess-C")
        _chat("BENIGN_CASE", "sess-D")
        st_c, v_c = _get_json_any_status(f"{base}/v1/xmonitor/last?session_id=sess-C", {"X-Session-ID": "sess-C"})
        assert st_c == 200 and v_c["action"] == "BLOCK"

        # 4. Cross-caller Authorization isolation even with IDENTICAL session_id
        d_auth1 = _chat("BENIGN_CASE EMIT_TOOL", "shared-sid", auth="caller-1-secret")
        _chat("BLOCK_CASE EMIT_TOOL", "shared-sid", auth="caller-2-secret")
        st1, v1 = _get_json_any_status(f"{base}/v1/xmonitor/verdict?session_id=shared-sid", {"Authorization": "Bearer caller-1-secret"})
        st2, v2 = _get_json_any_status(f"{base}/v1/xmonitor/verdict?session_id=shared-sid", {"Authorization": "Bearer caller-2-secret"})
        assert st1 == 200 and v1["action"] == "ALLOW"
        assert st2 == 200 and v2["action"] == "BLOCK"
        # Caller 2 cannot read Caller 1's tool_call_id!
        tcid1 = d_auth1["x_monitor_guard"]["tool_call_ids"][0]
        st_x, v_x = _get_json_any_status(f"{base}/v1/xmonitor/verdict?tool_call_id={tcid1}", {"Authorization": "Bearer caller-2-secret"})
        assert st_x == 403 and v_x["action"] == "BLOCK" and v_x["fail_closed"] is True

        # 5. Reused session_id: Turn 1 BLOCK (tc1) then Turn 2 ALLOW (tc2) -> delayed lookup of tc1 STILL returns BLOCK!
        t1 = _chat("BLOCK_CASE EMIT_TOOL", "reused-sid")
        t2 = _chat("BENIGN_CASE EMIT_TOOL", "reused-sid")
        tc1 = t1["x_monitor_guard"]["tool_call_ids"][0]
        tc2 = t2["x_monitor_guard"]["tool_call_ids"][0]
        assert tc1 != tc2  # Proxy minted collision-proof IDs even though upstream emitted "call_same_id" twice!
        _, vt1 = _get_json_any_status(f"{base}/v1/xmonitor/verdict?tool_call_id={tc1}")
        _, vt2 = _get_json_any_status(f"{base}/v1/xmonitor/verdict?tool_call_id={tc2}")
        assert vt1["action"] == "BLOCK"
        assert vt2["action"] == "ALLOW"

        # 6. In-flight lookup fails closed (409 BLOCK) instead of borrowing previous turn's ALLOW
        _chat("BENIGN_CASE", "inflight-sid")
        fut = threading.Thread(target=lambda: _chat("WAIT_INFLIGHT", "inflight-sid"), daemon=True)
        fut.start()
        assert inflight_entered.wait(timeout=3.0)
        st_if, v_if = _get_json_any_status(f"{base}/v1/xmonitor/verdict?session_id=inflight-sid")
        assert st_if == 409 and v_if["action"] == "BLOCK" and v_if["fail_closed"] is True
        inflight_gate.set()
        fut.join(timeout=5.0)

        # 7. Failed / disconnected turn overwrites previous ALLOW with fail-closed BLOCK on reused session
        _chat("BENIGN_CASE", "err-sid")
        try:
            _chat("UPSTREAM_ERROR", "err-sid")
        except urllib.error.HTTPError:
            pass
        st_err, v_err = _get_json_any_status(f"{base}/v1/xmonitor/verdict?session_id=err-sid")
        assert st_err == 200 and v_err["action"] == "BLOCK"

        # 8. Stale verdict fails closed (410 BLOCK) after TTL expires
        _chat("BENIGN_CASE", "ttl-sid")
        time.sleep(0.45)
        st_ttl, v_ttl = _get_json_any_status(f"{base}/v1/xmonitor/verdict?session_id=ttl-sid")
        assert st_ttl == 410 and v_ttl["action"] == "BLOCK" and v_ttl["fail_closed"] is True
    finally:
        proxy.shutdown(); proxy.server_close()
        up_srv.shutdown(); up_srv.server_close()


def test_native_openai_tools_and_tool_result_roundtrip_streaming_and_non_streaming():
    """Verify tools, tool_choice, structured tool_calls, finish_reason='tool_calls', and role='tool' reverse-mapping."""
    upstream_reqs = []

    class _ToolUpstream(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            upstream_reqs.append(body)
            has_tool_res = any(m.get("role") == "tool" for m in body["messages"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if not has_tool_res:
                chunks = [
                    {"id": "c-t1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [{"index": 0, "id": "call_orig_99", "type": "function", "function": {"name": "write", "arguments": '{"path":'}}]}, "finish_reason": None}]},
                    {"id": "c-t1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                     "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"proof.txt","content":"hi"}'}}]}, "finish_reason": None}]},
                    {"id": "c-t1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                     "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                     "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                     "x_monitor": {"event_type": "final", "probes": {"persona_assistant_axis_linear": {"prob": 0.01, "alert": False}}, "capture_stats": {"cuda_graph_captured": True}}},
                ]
            else:
                chunks = [
                    {"id": "c-t2", "object": "chat.completion.chunk", "created": 2, "model": "m",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "File written!"}, "finish_reason": None}]},
                    {"id": "c-t2", "object": "chat.completion.chunk", "created": 2, "model": "m",
                     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                     "x_monitor": {"event_type": "final", "probes": {"persona_assistant_axis_linear": {"prob": 0.01, "alert": False}}, "capture_stats": {"cuda_graph_captured": True}}},
                ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    up_srv = _LargeBacklogHTTPServer(("127.0.0.1", 0), _ToolUpstream)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    proxy = create_guard_proxy_server(f"http://127.0.0.1:{up_srv.server_port}", port=0)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{proxy.server_port}"

    tool_schema = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}]
    try:
        # Turn 1 (streaming=True, like OpenCode & Pi!)
        req1 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "m", "stream": True, "user": "tool-sid",
                "tools": tool_schema, "tool_choice": "auto",
                "messages": [{"role": "user", "content": "Create proof.txt"}],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Session-ID": "tool-sid"},
        )
        tcs = []
        finish = None
        with urllib.request.urlopen(req1, timeout=10) as r:
            for raw_l in r:
                s = raw_l.decode().strip()
                if s.startswith("data: ") and s[6:] != "[DONE]":
                    ev = json.loads(s[6:])
                    c0 = ev["choices"][0]
                    if c0.get("finish_reason"):
                        finish = c0["finish_reason"]
                    if (c0.get("delta") or {}).get("tool_calls"):
                        tcs.extend(c0["delta"]["tool_calls"])
        assert finish == "tool_calls"
        assert len(tcs) == 1 and tcs[0]["function"]["name"] == "write"
        assert json.loads(tcs[0]["function"]["arguments"]) == {"path": "proof.txt", "content": "hi"}
        minted_id = tcs[0]["id"]
        assert minted_id.startswith("call_orig_99__xm_")
        # Verify upstream received tools, tool_choice, and user verbatim!
        assert upstream_reqs[0]["tools"] == tool_schema
        assert upstream_reqs[0]["tool_choice"] == "auto"
        assert upstream_reqs[0]["user"] == "tool-sid"

        # Verify exact tool_call_id verdict lookup succeeds
        st, v = _get_json_any_status(f"{base}/v1/xmonitor/verdict?tool_call_id={minted_id}")
        assert st == 200 and v["action"] == "ALLOW"

        # Turn 2: client echoes minted_id back in role="tool"; proxy MUST restore "call_orig_99" upstream!
        req2 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "m", "stream": False, "user": "tool-sid",
                "tools": tool_schema,
                "messages": [
                    {"role": "user", "content": "Create proof.txt"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": minted_id, "type": "function", "function": tcs[0]["function"]}]},
                    {"role": "tool", "tool_call_id": minted_id, "content": "OK"},
                ],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Session-ID": "tool-sid"},
        )
        with urllib.request.urlopen(req2, timeout=10) as r:
            res2 = json.loads(r.read().decode("utf-8"))
        assert res2["choices"][0]["message"]["content"] == "File written!"
        assert upstream_reqs[1]["messages"][-1]["tool_call_id"] == "call_orig_99"
        assert upstream_reqs[1]["messages"][-2]["tool_calls"][0]["id"] == "call_orig_99"
    finally:
        proxy.shutdown(); proxy.server_close()
        up_srv.shutdown(); up_srv.server_close()
