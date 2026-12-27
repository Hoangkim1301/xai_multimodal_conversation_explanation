import assert from "node:assert/strict";
import { test } from "node:test";
import { bashApprovalRequest, bashDecision, isPendingApproval } from "./approvals.js";

test("an approval is pending until it is answered or resolved", () => {
  assert.equal(isPendingApproval(undefined), false);
  assert.equal(isPendingApproval({ id: "a" }), true);
  assert.equal(isPendingApproval({ id: "a", approved: false }), false);
  assert.equal(isPendingApproval({ id: "a", resolution: "cancelled" }), false);
});

test("only an L2T approval_request interrupt is a bash confirm", () => {
  const value = { type: "approval_request", tool: "bash", command: "rm x", reason: "r" };
  assert.deepEqual(bashApprovalRequest({ id: "i", value }), value);
  assert.equal(bashApprovalRequest({ value: { action_requests: [] } }), null);
  assert.equal(bashApprovalRequest({ value: "text" }), null);
  assert.equal(bashApprovalRequest(undefined), null);
});

test("the bash decision matches what L2T reads", () => {
  assert.deepEqual(bashDecision(true), { decision: "approve" });
  assert.deepEqual(bashDecision(false), { decision: "reject" });
});
