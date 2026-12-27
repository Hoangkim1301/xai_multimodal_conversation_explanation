// assistant-ui's generative UI vocabulary, drawn from specs the app builds itself (no model).
import { defaultGenerativeUILibrary, renderGenerativeUI } from "@assistant-ui/generative-ui/react";
import "../../genui/genui.css";

// The vocabulary spreads chart x labels edge to edge; equal slots put each under its column.
const LABEL_SLOTS =
  "[&_[data-aui=chart-xlabels]]:min-w-0 [&_[data-aui=chart-xlabels]>*]:min-w-0 " +
  "[&_[data-aui=chart-xlabels]>*]:flex-1 [&_[data-aui=chart-xlabels]>*]:whitespace-nowrap " +
  "[&_[data-aui=chart-xlabels]>*]:text-center";
// Many columns: keep every fourth label, so the rest do not run into each other.
const FEWER_LABELS = "[&_[data-aui=chart-xlabels]>*:not(:nth-child(4n+1))]:invisible";

/** One vocabulary node (`{ $type, ...props }`). `style` can set the `--chart-n` series colors. */
export default function Vocab({ node, style }) {
  const crowded = node.series?.[0]?.data.length > 8;
  return (
    <div className={`genui-root ${LABEL_SLOTS} ${crowded ? FEWER_LABELS : ""}`} style={style}>
      {renderGenerativeUI(node, defaultGenerativeUILibrary)}
    </div>
  );
}

/** A short status. `tone` is "danger" or "success"; the text must say it too. */
export function Badge({ value, tone }) {
  return (
    <span className="genui-root inline-flex">
      {renderGenerativeUI({ $type: "Badge", value, variant: tone }, defaultGenerativeUILibrary)}
    </span>
  );
}
