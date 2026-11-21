import { makeMarkdownText } from "@assistant-ui/react-ui";
import remarkGfm from "remark-gfm";

/** Wide tables scroll inside their own box instead of widening the whole thread. */
function ScrollableTable({ className, ...props }) {
  return (
    <div className="my-4 max-w-full overflow-x-auto">
      <table className={`aui-md-table ${className ?? ""}`.trim()} {...props} />
    </div>
  );
}

// AssistantUI's styled markdown (aui-md-* classes, copy button on code blocks).
// Its rules come from @assistant-ui/react-ui/styles/markdown.css, imported in index.css.
const MarkdownText = makeMarkdownText({
  remarkPlugins: [remarkGfm],
  components: { table: ScrollableTable },
});

export default MarkdownText;
