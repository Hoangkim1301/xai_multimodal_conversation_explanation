# Notes by authors — for EasyChair submission field

Paste the following into the "Notes by authors" field of the EasyChair submission
(track: Late-breaking work and demos):

---

The demo will be presented **live on the authors' laptop** running the full three-service
application inside Docker (frontend, agent server, backend), with a **pre-recorded video** of
the identical flow as fallback in case of venue network restrictions. The LLM agent runs against
a pre-configured private OpenAI-compatible endpoint (or, on a university GPU host, against a
locally served tool-calling model), so no public API access is required on-site.

Demo flow (approx. 8 minutes, audience may operate the browser):
1. Upload a tabular black-box classifier (.pkl) with its training data and metadata through the
   web interface; ask for a prediction on a named instance; inspect the SHAP-based local
   explanation and the global feature importance visualization.
2. Ask "why was the other class not predicted?" (contrastive explanation) and "what would need
   to change to get the other prediction?" (counterfactual via DiCE); ask a what-if question
   ("what if the blood pressure were 140?"), which the agent resolves through a prediction on
   the modified instance.
3. Upload a second model (text sentiment) and a third (MNIST convolutional network) in the same
   session; explain a text instance with follow-up "why?" context handling; attach a digit image
   and inspect the Grad-CAM overlay projected onto the original image.
4. Ask a question that is ambiguous across two models of the same modality and observe the
   agent's clarification request; attempt a prompt injection in the chat and observe the refusal
   without any tool execution.

No pre-recorded traces are substituted for live turns; the pre-recorded video exists only as a
contingency for connectivity.

---
