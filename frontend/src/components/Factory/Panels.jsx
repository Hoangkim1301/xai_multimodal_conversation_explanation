export function Stat({ label, value, note, alert }) {
  return (
    <div className="rounded-xl border border-border bg-card p-4">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div
        className={`mt-1 text-2xl font-semibold ${alert ? "text-red-600 dark:text-red-400" : "text-foreground"}`}
      >
        {value}
      </div>
      {note && <div className="mt-0.5 text-[11px] text-muted-foreground">{note}</div>}
    </div>
  );
}

export function Panel({ title, note, children }) {
  return (
    <section className="rounded-xl border border-border bg-card p-4">
      <h3 className="text-sm font-semibold text-foreground">{title}</h3>
      {note && <p className="mt-0.5 text-[11px] text-muted-foreground">{note}</p>}
      <div className="mt-3">{children}</div>
    </section>
  );
}

export function Status({ state }) {
  if (state.error) {
    return (
      <p role="alert" className="rounded-xl border border-border bg-card p-4 text-sm">
        {state.error}
      </p>
    );
  }
  return state.data ? null : <p className="text-sm text-muted-foreground">Loading…</p>;
}
