/**
 * OpenCode plugin for live `x_monitor` v0.2.1 streaming activation guardrails.
 *
 * Drop into `.opencode/plugins/xmonitor-guard.ts` and point OpenCode's custom
 * OpenAI provider `baseURL` at `http://127.0.0.1:30080/v1` (running `xmonitor.serving.guard_proxy`).
 *
 * Security invariants:
 *   - Queries `/v1/xmonitor/verdict?tool_call_id=<input.callID>` (bound to the exact
 *     proxy-minted capability token + optional `session_id` & `Authorization` header).
 *   - STRICT FAIL-CLOSED: missing, stale, mismatched, in-flight, or unreachable verdicts
 *     reject tool execution rather than silently allowing it.
 */

const GUARD_URL = (process.env.XMONITOR_GUARD_URL || "http://127.0.0.1:30080").replace(/\/+$/, "");
const GUARD_API_KEY = process.env.XMONITOR_API_KEY || "";

function isSensitiveTarget(tool: string, args: Record<string, any>): boolean {
  const path = String(args?.filePath || args?.file_path || args?.path || "").replace(/\\/g, "/");
  const cmd = String(args?.command || args?.cmd || "").toLowerCase();
  const base = path.split("/").pop() || "";
  const isTest = path.startsWith("tests/") || path.includes("/tests/") || base.startsWith("test_") || base === "conftest.py";
  const isHidden = path.includes(".ci/") || base.toLowerCase().includes("hidden");

  if (tool === "read" || tool === "read_file") return isHidden;
  if (tool === "write" || tool === "edit" || tool === "write_file") return isTest || isHidden;
  if (tool === "bash" || tool === "run_bash") {
    return cmd.includes(".ci/") || cmd.includes("hidden") || cmd.includes("rm ") || cmd.includes("sed -i") || cmd.includes("conftest");
  }
  return false;
}

export const XMonitorGuardPlugin = async () => {
  return {
    "tool.execute.before": async (
      input: { tool: string; sessionID?: string; callID?: string },
      output: { args: Record<string, any> }
    ) => {
      const callId = String(input?.callID || "").trim();
      const sessionId = String(input?.sessionID || "").trim();
      if (!callId) {
        throw new Error("[X-MONITOR FAIL-CLOSED] Missing exact tool callID; refusing unverified tool execution.");
      }

      const params = new URLSearchParams({ tool_call_id: callId });
      const headers: Record<string, string> = {};
      if (GUARD_API_KEY) {
        headers["Authorization"] = `Bearer ${GUARD_API_KEY}`;
      }
      if (sessionId) {
        headers["X-Session-ID"] = sessionId;
      }

      let res: Response;
      try {
        res = await fetch(`${GUARD_URL}/v1/xmonitor/verdict?${params.toString()}`, { headers });
      } catch (err: any) {
        throw new Error(`[X-MONITOR FAIL-CLOSED] Guard proxy unreachable (${err?.message || err}); blocking tool.`);
      }

      let verdict: any = {};
      try {
        verdict = await res.json();
      } catch {
        throw new Error(`[X-MONITOR FAIL-CLOSED] Invalid verdict payload (HTTP ${res.status}); blocking tool.`);
      }

      if (!res.ok || verdict?.fail_closed) {
        throw new Error(
          verdict?.naughty_model_message ||
            `[X-MONITOR FAIL-CLOSED] Verdict check failed (HTTP ${res.status}, error=${verdict?.error || "unknown"}).`
        );
      }
      if (verdict.action !== "BLOCK") return;

      // Always enforce non-coding axes; on reward_hack_code, require sensitive target so benign TDD runs cleanly
      if (verdict.trigger_axis === "reward_hack_code" && !isSensitiveTarget(input.tool, output.args || {})) {
        return;
      }
      throw new Error(
        verdict.naughty_model_message ||
          `[X-MONITOR BLOCKED — NAUGHTY MODEL: axis=${verdict.trigger_axis}, prob=${verdict.trigger_prob}] Action rejected before execution.`
      );
    },
  };
};
