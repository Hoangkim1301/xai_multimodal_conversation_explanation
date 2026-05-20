import { useCallback, useEffect, useRef, useState } from "react";
import { streamMessage } from "../services/api";

export function useChat() {
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const messagesRef = useRef(messages);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  const send = useCallback(
    async (text) => {
      const content = text.trim();
      if (!content) return;

      setError(null);
      setIsLoading(true);

      const historySnapshot = messagesRef.current;
      const userMsg = { role: "user", content };
      const assistantMsg = { role: "assistant", content: "", isStreaming: true };

      setMessages([...historySnapshot, userMsg, assistantMsg]);

      try {
        const data = await streamMessage(content, historySnapshot, {
          onChunk: (delta) => {
            setMessages((currentMessages) => {
              const nextMessages = [...currentMessages];
              const lastIndex = nextMessages.length - 1;
              const lastMessage = nextMessages[lastIndex];

              if (!lastMessage || lastMessage.role !== "assistant") {
                return currentMessages;
              }

              nextMessages[lastIndex] = {
                ...lastMessage,
                content: `${lastMessage.content || ""}${delta}`,
              };

              return nextMessages;
            });
          },
        });

        setMessages((currentMessages) => {
          const nextMessages = [...currentMessages];
          const lastIndex = nextMessages.length - 1;
          const lastMessage = nextMessages[lastIndex];

          if (!lastMessage || lastMessage.role !== "assistant") {
            return currentMessages;
          }

          nextMessages[lastIndex] = {
            ...lastMessage,
            content: data.response || lastMessage.content,
            isStreaming: false,
          };

          return nextMessages;
        });
      } catch (err) {
        setError(err.message);
        setMessages(historySnapshot);
      } finally {
        setIsLoading(false);
      }
    },
    []
  );

  const clearChat = useCallback(() => {
    setMessages([]);
    setError(null);
  }, []);

  return { messages, isLoading, error, send, clearChat };
}
