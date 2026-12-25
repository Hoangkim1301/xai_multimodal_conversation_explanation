import { getAlerts } from "./factoryApi";
import { Panel, Status } from "./Panels";
import useFetch from "./useFetch";
import Vocab from "./Vocab";

function Count({ label, value, bad }) {
  return (
    <span className={bad ? "font-semibold text-red-600 dark:text-red-400" : undefined}>
      {label}: {value}
    </span>
  );
}

/** What went from batch scoring through RabbitMQ to the consumer, and what is stuck on the way. */
export default function AlertsPanel({ reloads }) {
  const state = useFetch(getAlerts, String(reloads));
  const data = state.data;
  return (
    <Panel
      title="Alerts received"
      note="Scoring sends one message per machine and day through RabbitMQ. A separate consumer records it."
    >
      {!data ? (
        <Status state={state} />
      ) : (
        <>
          <p className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
            <Count label="Consumer" value={data.consumer_alive ? "running" : "not running"} bad={!data.consumer_alive} />
            <Count label="Not sent yet" value={data.outbox?.pending ?? "-"} bad={data.outbox?.pending > 0} />
            <Count label="Waiting in queue" value={data.queue?.waiting ?? "-"} />
            <Count label="Dead-lettered" value={data.queue?.dead ?? "-"} bad={data.queue?.dead > 0} />
            <Count label="Received in total" value={data.total} />
          </p>
          {data.outbox?.last_error && (
            <p role="alert" className="mb-2 text-xs text-red-600 dark:text-red-400">
              Last send failed: {data.outbox.last_error}
            </p>
          )}
          {data.alerts.length === 0 ? (
            <p className="text-xs text-muted-foreground">No alert received yet.</p>
          ) : (
            <div className="max-h-64 overflow-y-auto">
              <Vocab
                node={{
                  $type: "Table",
                  sortable: true,
                  columns: [
                    { label: "Day" },
                    { label: "Machine", align: "end" },
                    { label: "First flagged" },
                    { label: "Readings flagged", align: "end" },
                    { label: "Highest probability", align: "end" },
                  ],
                  rows: data.alerts.map((alert) => [
                    alert.alert_date,
                    alert.machine_id,
                    alert.first_feature_time.slice(11, 16),
                    alert.readings,
                    `${(100 * alert.failure_probability).toFixed(1)}%`,
                  ]),
                }}
              />
            </div>
          )}
        </>
      )}
    </Panel>
  );
}
