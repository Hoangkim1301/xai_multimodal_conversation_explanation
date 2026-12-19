/**
 * Helpers for tool approvals (docs/adr/0012). A HumanInTheLoopMiddleware review reaches a tool-call
 * part as `part.approval`; the L2T bash confirm is a plain interrupt `{ type: "approval_request" }`.
 */

/** True while a tool-call part waits for the user's Allow/Deny. */
export function isPendingApproval(approval) {
  return Boolean(approval) && approval.approved === undefined && !approval.resolution;
}

/** The L2T confirm request in a LangGraph interrupt state, or null for any other interrupt. */
export function bashApprovalRequest(interrupt) {
  const value = interrupt?.value;
  return value && typeof value === "object" && value.type === "approval_request" ? value : null;
}

/** Resume value L2T expects: `{ decision: "approve" | "reject" }`. */
export function bashDecision(approve) {
  return { decision: approve ? "approve" : "reject" };
}
