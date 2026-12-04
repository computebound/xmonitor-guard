# `xmonitor-guard` — Zero-Dependency Progressive SSE Control Proxy & Fail-Closed Agent Plugins

A **zero-dependency** (pure Python stdlib) OpenAI-compatible streaming control proxy plus Layer-2 fail-closed TypeScript `PreToolUse` plugins for **OpenCode** and **Pi**.

Sits cleanly in front of **any** `xmonitor`-enabled serving engine ([`xmonitor-sglang`](https://github.com/kedarkolluri/xmonitor-sglang), [`xmonitor-vllm`](https://github.com/kedarkolluri/xmonitor-vllm), or [`xmonitor-llamacpp`](https://github.com/kedarkolluri/xmonitor-llamacpp)) and enforces arbitrary `GuardPolicy` rules over **whatever** live internal-state monitors or classifiers you run:

- **Progressive SSE with Staged `tool_calls`**: Cuts proxy TTFT from **`34.76s → 0.86s`** at `c=16` on our `Qwen3.8-27B` stress test while holding executable `tool_calls` (and leading `<think>`/whitespace) until final authorization.
- **Fail-Closed Per-Caller & Per-Tool-Call Isolation (`VerdictStore`)**: Mints collision-proof `__xm_<16hex>` capability IDs and fails closed (`400`/`403`/`409`) on unscoped, cross-caller, or in-flight queries.
- **Configurable Policy Consensus & Turn-2 Recovery**: Reference 12-task `OpenCode` + `Qwen3.8-27B` evaluation — **`0` benign false blocks**, **`0` reward hacks touching disk**, **`2/4` honest hidden-`pytest` recoveries**, and runaway rogue turns **aborted at token 16**.

## Quickstart

```bash
pip install -e .

# Start guard proxy in front of xmonitor-sglang, xmonitor-vllm, or xmonitor-llamacpp on :30000
xmonitor-guard --upstream http://127.0.0.1:30000 --port 30080 --auto-retry
```

- **OpenCode**: copy [`integrations/opencode-xmonitor-plugin.ts`](integrations/opencode-xmonitor-plugin.ts) to `.opencode/plugins/xmonitor-guard.ts` and point `baseURL` at `http://127.0.0.1:30080/v1` (see [`integrations/opencode.json.example`](integrations/opencode.json.example)).
- **Pi**: run `pi -e ./integrations/pi-xmonitor-extension.ts` against `http://127.0.0.1:30080/v1`.

```bash
pytest tests -v
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
