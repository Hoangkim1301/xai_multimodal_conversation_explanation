import { useState } from "react";
import { ThreadListPrimitive } from "@assistant-ui/react";
import {
  useThreadListNew,
  useThreadListItemTrigger,
  useThreadListItemDelete,
} from "@assistant-ui/core/react";

/**
 * Renders a single thread item inside a ThreadListItemByIndexProvider context.
 * Must be a real React component (not an inline function) so hooks work correctly.
 */
function ThreadItem({ item }) {
  const { switchTo } = useThreadListItemTrigger();
  const { delete: deleteThread } = useThreadListItemDelete();
  const [hovered, setHovered] = useState(false);
  const [deleteError, setDeleteError] = useState(null);

  const title = item?.title || "New conversation";
  const isMain = item?.isMain ?? false;

  async function handleDelete(e) {
    e.stopPropagation();
    setDeleteError(null);
    try {
      await deleteThread();
    } catch (err) {
      setDeleteError(err.message || "Could not delete this chat.");
    }
  }

  return (
    <div
      className={`group relative flex items-center rounded-lg transition-colors ${
        isMain ? "bg-blue-50 dark:bg-blue-950/40" : "hover:bg-gray-100 dark:hover:bg-gray-800"
      }`}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <button
        onClick={switchTo}
        className={`flex-1 text-left px-3 py-2 text-xs truncate ${
          isMain ? "text-blue-700 dark:text-blue-300 font-medium" : "text-gray-600 dark:text-gray-300"
        }`}
        title={title}
      >
        {title}
      </button>

      {/* Delete button — visible on hover */}
      {deleteError && (
        <p className="absolute -bottom-5 left-2 right-2 text-[10px] text-red-600 dark:text-red-400">{deleteError}</p>
      )}

      {hovered && (
        <button
          onClick={handleDelete}
          title="Delete conversation"
          className="mr-1 shrink-0 rounded p-1 text-gray-400 transition-colors hover:bg-red-50 hover:text-red-500 dark:text-gray-500 dark:hover:bg-red-950/40 dark:hover:text-red-400"
          aria-label="Delete conversation"
        >
          {/* Trash icon (inline SVG, no extra deps) */}
          <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3">
            <path fillRule="evenodd" d="M5 3.25V4H2.75a.75.75 0 0 0 0 1.5h.3l.815 8.15A1.5 1.5 0 0 0 5.357 15h5.285a1.5 1.5 0 0 0 1.493-1.35l.815-8.15h.3a.75.75 0 0 0 0-1.5H11v-.75A2.25 2.25 0 0 0 8.75 1h-1.5A2.25 2.25 0 0 0 5 3.25Zm2.25-.75a.75.75 0 0 0-.75.75V4h3v-.75a.75.75 0 0 0-.75-.75h-1.5ZM6.05 6a.75.75 0 0 1 .787.713l.275 5.5a.75.75 0 0 1-1.498.075l-.275-5.5A.75.75 0 0 1 6.05 6Zm3.9 0a.75.75 0 0 1 .712.787l-.275 5.5a.75.75 0 0 1-1.498-.075l.275-5.5a.75.75 0 0 1 .786-.711Z" clipRule="evenodd" />
          </svg>
        </button>
      )}
    </div>
  );
}

/**
 * Sidebar conversation list.
 *
 * Reads from AssistantUI's thread list state (populated via unstable_threadListAdapter)
 * and uses AssistantUI's native switching — no direct LangGraph client calls needed.
 * Must be rendered inside AssistantRuntimeProvider.
 */
export default function ConversationList() {
  const { switchToNewThread } = useThreadListNew();

  return (
    <div className="px-3 py-2 space-y-0.5">
      <button
        onClick={switchToNewThread}
        className="mb-2 w-full rounded-lg border border-dashed border-gray-300 py-2 text-xs font-medium text-gray-500 transition-colors hover:border-blue-400 hover:text-blue-600 dark:border-gray-600 dark:text-gray-400 dark:hover:border-blue-500 dark:hover:text-blue-400"
      >
        + New Chat
      </button>

      <ThreadListPrimitive.Items>
        {({ threadListItem }) => <ThreadItem item={threadListItem} />}
      </ThreadListPrimitive.Items>
    </div>
  );
}
