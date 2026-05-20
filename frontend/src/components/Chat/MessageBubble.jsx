export default function MessageBubble({ message }) {
  const isUser = message.role === "user";
  const isStreaming = message.role === "assistant" && message.isStreaming;

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"} mb-4`}>
      <div
        className={`max-w-[70%] px-4 py-3 rounded-2xl ${
          isUser
            ? "bg-blue-600 text-white rounded-br-md"
            : "bg-gray-100 text-gray-800 rounded-bl-md"
        }`}
      >
        {message.content ? (
          <p className="text-sm whitespace-pre-wrap break-words">
            {message.content}
            {isStreaming && <span className="ml-1 inline-block animate-pulse">|</span>}
          </p>
        ) : isStreaming ? (
          <div className="flex gap-1 py-1">
            <span className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" />
            <span className="w-2 h-2 bg-gray-400 rounded-full animate-bounce [animation-delay:0.1s]" />
            <span className="w-2 h-2 bg-gray-400 rounded-full animate-bounce [animation-delay:0.2s]" />
          </div>
        ) : (
          <p className="text-sm whitespace-pre-wrap break-words">{message.content}</p>
        )}
      </div>
    </div>
  );
}
