import { ThreadListItemPrimitive, ThreadListPrimitive } from "@assistant-ui/react";

function ThreadItem() {
  return (
    <ThreadListItemPrimitive.Root className="group flex items-center rounded-lg text-gray-600 hover:bg-gray-100 data-[active=true]:bg-blue-50 data-[active=true]:font-medium data-[active=true]:text-blue-700 dark:text-gray-300 dark:hover:bg-gray-800 dark:data-[active=true]:bg-blue-950/40 dark:data-[active=true]:text-blue-300">
      <ThreadListItemPrimitive.Trigger className="flex-1 truncate px-3 py-2 text-left text-xs">
        <ThreadListItemPrimitive.Title fallback="New conversation" />
      </ThreadListItemPrimitive.Trigger>
      <ThreadListItemPrimitive.Delete
        aria-label="Delete conversation"
        title="Delete conversation"
        className="mr-1 hidden shrink-0 rounded p-1 text-xs text-gray-400 hover:bg-red-50 hover:text-red-500 group-hover:block dark:hover:bg-red-950/40"
      >
        ✕
      </ThreadListItemPrimitive.Delete>
    </ThreadListItemPrimitive.Root>
  );
}

/** Sidebar conversation list. Must be rendered inside AssistantRuntimeProvider. */
export default function ConversationList() {
  return (
    <div className="space-y-0.5 px-3 py-2">
      <ThreadListPrimitive.New className="mb-2 w-full rounded-lg border border-dashed border-gray-300 py-2 text-xs font-medium text-gray-500 hover:border-blue-400 hover:text-blue-600 dark:border-gray-600 dark:text-gray-400 dark:hover:border-blue-500 dark:hover:text-blue-400">
        + New Chat
      </ThreadListPrimitive.New>
      <ThreadListPrimitive.Items>{() => <ThreadItem />}</ThreadListPrimitive.Items>
    </div>
  );
}
