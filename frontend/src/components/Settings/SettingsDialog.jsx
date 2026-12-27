import { Dialog } from "radix-ui";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../ui/tabs";

/**
 * The one settings window: sections on the left, the chosen one on the right.
 * `tabs` is a list of `{ id, label, icon, heading, disabled, content }`.
 * Enabled tabs stay mounted while hidden, so a half-filled form survives a tab change.
 */
export default function SettingsDialog({ tabs, tab, onTabChange, onClose }) {
  return (
    <Dialog.Root
      open
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40" />
        <Dialog.Content
          aria-describedby={undefined}
          onEscapeKeyDown={(event) => {
            if (event.target.dataset?.keepsEscape !== undefined) event.preventDefault();
          }}
          // Focus the window itself, not the first tab or button, which would show a ring.
          onOpenAutoFocus={(event) => {
            event.preventDefault();
            event.currentTarget.focus();
          }}
          className="fixed left-1/2 top-1/2 z-50 flex h-[min(40rem,85vh)] w-[calc(100%-2rem)] max-w-3xl -translate-x-1/2 -translate-y-1/2 overflow-hidden rounded-xl border border-border bg-card shadow-xl focus:outline-hidden"
        >
          <Tabs
            orientation="vertical"
            value={tab}
            onValueChange={onTabChange}
            className="min-h-0 min-w-0 flex-1 gap-0"
          >
            <div className="w-36 shrink-0 border-r border-border/50 bg-muted/40 p-3 sm:w-48">
              <Dialog.Title className="px-2 pt-1 pb-3 text-sm font-bold text-foreground">
                Settings
              </Dialog.Title>
              <TabsList className="w-full items-stretch gap-0.5 bg-transparent p-0">
                {tabs.map(({ id, label, icon: Icon, disabled }) => (
                  <TabsTrigger
                    key={id}
                    value={id}
                    disabled={disabled}
                    className="h-8 flex-none data-[state=active]:bg-muted dark:data-[state=active]:border-transparent dark:data-[state=active]:bg-muted"
                  >
                    <Icon aria-hidden="true" />
                    {label}
                  </TabsTrigger>
                ))}
              </TabsList>
            </div>
            {tabs
              .filter((item) => !item.disabled)
              .map((item) => (
                <TabsContent
                  key={item.id}
                  value={item.id}
                  forceMount
                  className="min-w-0 overflow-y-auto px-6 pt-4 pb-6 data-[state=inactive]:hidden"
                >
                  <h3 className="mb-5 pr-8 text-base font-semibold text-foreground">
                    {item.heading ?? item.label}
                  </h3>
                  {item.content}
                </TabsContent>
              ))}
          </Tabs>
          <Dialog.Close
            className="absolute top-3 right-4 rounded-md px-1.5 text-lg leading-7 text-muted-foreground/70 hover:bg-muted hover:text-foreground"
            aria-label="Close"
          >
            ×
          </Dialog.Close>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
