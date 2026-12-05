import { MessagePrimitive } from "@assistant-ui/react";
import { BranchPicker, UserActionBar, UserMessage } from "@assistant-ui/react-ui";

function UserMessageImage({ image }) {
  if (!image) return null;
  return (
    <img
      src={image}
      alt="Uploaded attachment"
      className="mb-2 max-h-60 max-w-xs rounded-lg border border-gray-200 object-contain shadow-sm dark:border-gray-700"
    />
  );
}

/**
 * Renders user messages including any image content parts in the chat history.
 */
export default function ChatUserMessage() {
  return (
    <UserMessage.Root>
      {/* Images render inline via UserMessageImage; the attachment tile would be empty. */}
      <MessagePrimitive.If hasContent>
        <UserActionBar />
        <UserMessage.Content components={{ Image: UserMessageImage }} />
      </MessagePrimitive.If>
      <BranchPicker />
    </UserMessage.Root>
  );
}
