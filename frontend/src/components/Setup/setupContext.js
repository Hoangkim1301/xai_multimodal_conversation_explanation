import { createContext, useContext } from "react";

/** Whether an LLM connection is saved. Provided by SetupGate. */
export const SetupContext = createContext({ configured: true });

export function useSetup() {
  return useContext(SetupContext);
}
