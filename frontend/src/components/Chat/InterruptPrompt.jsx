import { useLangGraphInterruptState, useLangGraphSendCommand } from "@assistant-ui/react-langgraph";
import { bashApprovalRequest, bashDecision } from "../../utils/approvals";
import { cn } from "@/lib/utils";
import { ghostButton, inkButton } from "../assistant-ui/elements/surfaces";

/**
 * Approve/Reject for the L2T bash confirm (GUARD_TIER_MODE=local). HumanInTheLoopMiddleware
 * reviews (MCP tools) are answered on the tool card instead; other interrupts show nothing.
 */
export default function InterruptPrompt() {
  const request = bashApprovalRequest(useLangGraphInterruptState());
  const sendCommand = useLangGraphSendCommand();
  if (!request) return null;
  const answer = (approve) => sendCommand({ resume: bashDecision(approve) });
  return (
    <div role="alertdialog" aria-label="Approval needed" className="my-2 space-y-2 rounded-lg border border-border/60 p-3 text-sm">
      <p>The agent wants to run this command. {request.reason}</p>
      <pre className="overflow-x-auto rounded-md bg-foreground/[0.04] p-2 text-xs">{request.command}</pre>
      <div className="flex gap-2">
        <button type="button" className={cn(inkButton, "rounded-full px-3 py-1")} onClick={() => answer(true)}>
          Allow
        </button>
        <button type="button" className={cn(ghostButton, "px-3 py-1")} onClick={() => answer(false)}>
          Deny
        </button>
      </div>
    </div>
  );
}
