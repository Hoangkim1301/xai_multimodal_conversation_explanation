/** One setting: name and explanation on the left, its control on the right. */
export default function SettingRow({ label, description, children }) {
  return (
    <div className="flex items-center justify-between gap-4 py-4 first:pt-0">
      <div className="min-w-0">
        <p className="text-sm text-foreground">{label}</p>
        {description && <p className="mt-0.5 text-xs text-muted-foreground">{description}</p>}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}
