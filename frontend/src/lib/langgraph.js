import { Client } from "@langchain/langgraph-sdk";

/**
 * Singleton LangGraph SDK client pointing at LangGraph Server (port 8123).
 * This is NOT the FastAPI backend (port 8000).
 *
 * Direct browser → LangGraph Server connection — does not go through the
 * Vite proxy. FastAPI at port 8000 is reached via services/api.js for
 * upload and health checks only.
 */
export const client = new Client({
  apiUrl: "http://localhost:8123",
});
