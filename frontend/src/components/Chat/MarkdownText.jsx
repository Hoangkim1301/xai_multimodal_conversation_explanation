import { MarkdownTextPrimitive } from "@assistant-ui/react-markdown";
import remarkGfm from "remark-gfm";

const remarkPlugins = [remarkGfm];

/** Wide tables scroll inside their own box instead of widening the whole thread. */
const components = {
  table: (props) => (
    <div className="max-w-full overflow-x-auto">
      <table {...props} />
    </div>
  ),
};

export default function MarkdownText() {
  return (
    <MarkdownTextPrimitive
      remarkPlugins={remarkPlugins}
      components={components}
      className="prose prose-sm max-w-none dark:prose-invert"
    />
  );
}
