import { getPreprocessingNotice } from "../../utils/preprocessingNotice";

export default function PreprocessingNotice({ result, visualization = false }) {
  const info = result?.preprocessing_applied;
  if (!info) return null;

  const message = getPreprocessingNotice({
    ...info,
    visualization_space: result.visualization_space,
  }, { visualization });
  if (!message) return null;

  return (
    <div
      role="status"
      className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-800 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200"
    >
      <span className="font-semibold">Image preprocessing:</span> {message}
    </div>
  );
}
