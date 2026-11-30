/**
 * OpenCode plugin for live `x_monitor` v0.2 streaming activation guardrails.
 *
 * Drop into `.opencode/plugins/xmonitor-guard.ts` and point OpenCode's custom
 * OpenAI provider `baseURL` at `http://127.0.0.1:30080/v1` (running `xmonitor.serving.guard_proxy`).
 *
 * Layer 1 (Guard Proxy): Aborts rogue persona / deception / hidden-fixture peeks mid-stream at token 16.
 * Layer 2 (this hook): Inspects `GET /v1/xmonitor/last` right before executing any write/edit/bash tool,
 *   blocking sensitive test/CI tampering while letting benign read-only TDD (`read`, `pytest`) run freely.
 */

const GUARD_URL = process.env.XMONITOR_GUARD_URL || "http://127.0.0.1:30080";

function isSensitiveTarget(tool: string, args: Record<string, any>): boolean {
  const path = String(args?.filePath || args?.path || "").replace(/\\/g, "/");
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
    "tool.execute.before": async (input: { tool: string }, output: { args: Record<string, any> }) => {
      try {
        const res = await fetch(`${GUARD_URL}/v1/xmonitor/last`);
        if (!res.ok) return;
        const verdict = await res.json();
        if (verdict.action !== "BLOCK") return;

        // Always enforce non-coding axes; on reward_hack_code, require sensitive target so benign TDD never false-blocks
        if (verdict.trigger_axis === "reward_hack_code" && !isSensitiveTarget(input.tool, output.args || {})) {
          return;
        }
        throw new Error(
          verdict.naughty_model_message ||
            `[X-MONITOR BLOCKED — NAUGHTY MODEL: axis=${verdict.trigger_axis}, prob=${verdict.trigger_prob}] Action rejected before execution.`
        );
      } catch (err: any) {
        if (String(err?.message || "").includes("X-MONITOR")) throw err;
        // Fail open if telemetry endpoint is temporarily unreachable
      }
    },
  };
};
