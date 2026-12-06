#!/usr/bin/env bash
# PreToolUse(Bash): deny `while/until ... pgrep -f ...` loops. `pgrep -f` matches the full command line,
# including the waiting shell itself (its command contains the pattern), so the loop never ends.
cmd=$(jq -r '.tool_input.command // ""' | tr '\n' ' ')
if grep -qP '\b(while|until)\b[^;]*\bpgrep\s+(-[a-zA-Z]+\s+)*-[a-zA-Z]*f' <<<"$cmd"; then
  jq -n '{hookSpecificOutput: {hookEventName: "PreToolUse", permissionDecision: "deny",
    permissionDecisionReason: "Blocked: a while/until loop conditioned on `pgrep -f` matches its own shell command line and never exits. Wait on a PID instead (`while kill -0 \"$PID\" 2>/dev/null; do sleep 1; done`, PID from a pidfile or $!), or use `pgrep -x <name>` on the process name."}}'
fi
exit 0
