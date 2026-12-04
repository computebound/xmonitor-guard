# xmonitor-guard

Streaming OpenAI-compatible HTTP proxy and `PreToolUse` plugins (OpenCode and Pi) for acting on live `x_monitor` telemetry from [xmonitor-sglang](https://github.com/kedarkolluri/xmonitor-sglang), [xmonitor-vllm](https://github.com/kedarkolluri/xmonitor-vllm), or [xmonitor-llamacpp](https://github.com/kedarkolluri/xmonitor-llamacpp).

Pure Python standard library (no third-party runtime dependencies).

## Install

```bash
pip install git+https://github.com/kedarkolluri/xmonitor-guard.git
```

## Usage

Point `xmonitor-guard` at any running `xmonitor` engine on `:30000`:

```bash
xmonitor-guard \
  --upstream http://127.0.0.1:30000 \
  --port 30080 \
  --auto-retry
```

Then point your client at `http://127.0.0.1:30080/v1`:
- OpenCode: copy `integrations/opencode-xmonitor-plugin.ts` to `.opencode/plugins/xmonitor-guard.ts` and see `integrations/opencode.json.example`.
- Pi: run `pi -e ./integrations/pi-xmonitor-extension.ts`.

## What it handles

- Progressive SSE: streams prose text immediately while staging `tool_calls` (and leading `<think>`/whitespace) until the final verdict arrives. On `Qwen3.8-27B` (`c=16`), this cut proxy TTFT from `34.76s` (buffered) to `0.86s`.
- Mid-stream abort without mixed turns: closes the upstream connection on a mid-stream block and never splices a retry onto already-emitted text.
- Isolated verdicts: mints per-tool-call IDs (`__xm_<16hex>`) scoped to caller auth and session, and fails closed (`400`/`403`/`409`) on unscoped, mismatched, or in-flight lookups.
- Configurable policy (`GuardPolicy` in `xmonitor_guard/proxy.py`): set `block`, `warn`, or `telemetry` rules per axis.

## Tests

```bash
pytest tests -v
```

## License

Apache-2.0
