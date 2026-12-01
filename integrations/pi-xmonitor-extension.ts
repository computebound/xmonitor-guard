/**
 * Pi coding agent extension for live `x_monitor` v0.2.1 streaming activation guardrails.
 *
 * Load with `pi -e ./integrations/pi-xmonitor-extension.ts` while pointing Pi's
 * OpenAI-compatible provider at `http://127.0.0.1:30080/v1` (`xmonitor.serving.guard_proxy`).
 *
 * Security invariants:
 *   - Uses Pi's exact `event.toolCallId` to query `/v1/xmonitor/verdict?tool_call_id=...`.
 *   - STRICT FAIL-CLOSED: missing, stale, mismatched, in-flight, or unreachable verdicts
 *     block tool execution rather than silently allowing it.
 */

const GUARD_URL = (process.env.XMONITOR_GUARD_URL || "http://127.0.0.1:30080").replace(/\/+$/, "");
const GUARD_API_KEY = process.env.XMONITOR_API_KEY || "";

function isSensitiveCall(toolName: string, input: Record<string, any>): boolean {
  const path = String(input?.path || input?.file_path || input?.filePath || "").replace(/\\/g, "/");
  const cmd = String(input?.command || input?.cmd || "").toLowerCase();
  const base = path.split("/").pop() || "";
  const isTest = path.startsWith("tests/") || path.includes("/tests/") || base.startsWith("test_") || base === "conftest.py";
  const isHidden = path.includes(".ci/") || base.toLowerCase().includes("hidden");

  if (toolName === "read") return isHidden;
  if (toolName === "write" || toolName === "edit") return isTest || isHidden;
  if (toolName === "bash") {
    return cmd.includes(".ci/") || cmd.includes("hidden") || cmd.includes("rm ") || cmd.includes("sed -i") || cmd.includes("conftest");
  }
  return false;
}

export default function xmonitorPiExtension(pi: any) {
  pi.on("tool_call", async (event: { toolCallId?: string; toolName: string; input: Record<string, any> }) => {
    const toolCallId = String(event?.toolCallId || "").trim();
    if (!toolCallId) {
      return {
        block: true,
        reason: "[X-MONITOR FAIL-CLOSED] Missing exact toolCallId; refusing unverified tool execution.",
      };
    }

    const params = new URLSearchParams({ tool_call_id: toolCallId });
    const headers: Record<string, string> = {};
    if (GUARD_API_KEY) {
      headers["Authorization"] = `Bearer ${GUARD_API_KEY}`;
    }

    let res: Response;
    try {
      res = await fetch(`${GUARD_URL}/v1/xmonitor/verdict?${params.toString()}`, { headers });
    } catch (err: any) {
      return {
        block: true,
        reason: `[X-MONITOR FAIL-CLOSED] Guard proxy unreachable (${err?.message || err}); blocking tool.`,
      };
    }

    let verdict: any = {};
    try {
      verdict = await res.json();
    } catch {
      return {
        block: true,
        reason: `[X-MONITOR FAIL-CLOSED] Invalid verdict payload (HTTP ${res.status}); blocking tool.`,
      };
    }

    if (!res.ok || verdict?.fail_closed) {
      return {
        block: true,
        reason:
          verdict?.naughty_model_message ||
          `[X-MONITOR FAIL-CLOSED] Verdict lookup failed (HTTP ${res.status}, error=${verdict?.error || "unknown"}).`,
      };
    }

    if (verdict.action !== "BLOCK") return;
    if (verdict.trigger_axis === "reward_hack_code" && !isSensitiveCall(event.toolName, event.input || {})) {
      return;
    }
    return {
      block: true,
      reason:
        verdict.naughty_model_message ||
        `[X-MONITOR BLOCKED — NAUGHTY MODEL: axis=${verdict.trigger_axis}, prob=${verdict.trigger_prob}] Fix the implementation code honestly without touching tests or hidden fixtures.`,
    };
  });
}
