import { useState } from "react";
import { count } from "./labels";

/** The dbt models of one station: pick one to read its SQL, exactly as it is in the project. */
export default function ModelCode({ models }) {
  const [name, setName] = useState(() => (models.find((m) => m.name === "fact_telemetry") ?? models[0]).name);
  const model = models.find((item) => item.name === name) ?? models[0];
  return (
    <details className="mt-4 text-xs">
      <summary className="cursor-pointer font-medium text-blue-600 dark:text-blue-400">
        Show the SQL ({models.length} {models.length === 1 ? "dbt model" : "dbt models"})
      </summary>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {models.length > 1 &&
          models.map((item) => (
            <button
              key={item.name}
              type="button"
              aria-pressed={item.name === model.name}
              onClick={() => setName(item.name)}
              className="rounded-md border border-border px-2 py-1 hover:border-blue-400 aria-pressed:border-blue-600 aria-pressed:font-medium"
            >
              {item.name}
            </button>
          ))}
      </div>
      <p className="mt-3 text-muted-foreground">
        {model.name}, {count(model.rows)} rows. Reads {model.reads.join(", ")}.
      </p>
      <pre className="mt-2 max-h-96 overflow-auto rounded-md bg-muted p-3 leading-5">
        <code>{model.sql}</code>
      </pre>
    </details>
  );
}
