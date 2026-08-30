import { Client } from "@langchain/langgraph-sdk";

/**
 * Singleton LangGraph SDK client. Production builds use the same-origin
 * Nginx proxy; local development keeps the direct localhost fallback.
 *
 * FastAPI is reached through services/api.js. The build-time URL keeps the
 * LangGraph SDK on the same origin in the Docker deployment so SSE requests
 * do not depend on a browser-visible container hostname.
 */
const LANGGRAPH_API_URL =
  import.meta.env.VITE_LANGGRAPH_API_URL || "http://localhost:8123";
const RESOLVED_LANGGRAPH_API_URL = LANGGRAPH_API_URL.startsWith("/")
  ? `${window.location.origin}${LANGGRAPH_API_URL}`
  : LANGGRAPH_API_URL;

export const client = new Client({
  apiUrl: RESOLVED_LANGGRAPH_API_URL,
});
