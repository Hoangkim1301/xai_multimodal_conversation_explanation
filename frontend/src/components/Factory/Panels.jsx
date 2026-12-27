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

/** A titled part of a page, without a box: pages stay calm when only controls have borders. */
export function Section({ title, note, children }) {
  return (
    <section className="rounded-lg bg-card p-5">
      <h3 className="text-base font-semibold text-foreground">{title}</h3>
      {note && <p className="mt-0.5 text-xs text-muted-foreground">{note}</p>}
      <div className="mt-4">{children}</div>
    </section>
  );
}
