function formatSize(size) {
  if (!size || size.width == null || size.height == null) return null;
  return `${size.width}×${size.height}`;
}

function hasPadding(padding) {
  return ["left", "top", "right", "bottom"].some((side) => Number(padding?.[side]) > 0);
}

export function getPreprocessingNotice(info, { visualization = false } = {}) {
  if (!info) return null;

  const original = formatSize(info.original_size);
  const target = formatSize(info.model_input_size);
  const content = formatSize(info.resized_content_size);
  const paddingApplied = hasPadding(info.padding);
  const actions = [];

  if (info.color_conversion_applied) {
    const colorMode = info.color_mode === "grayscale" ? "grayscale" : "RGB";
    actions.push(`converted to ${colorMode}`);
  }
  if (info.resize_applied) {
    if (original && content && original !== content) {
      actions.push(`resized from ${original} to ${content}`);
    } else if (target) {
      actions.push(`resized to ${target}`);
    }
  }
  if (paddingApplied && target) {
    const paddingWord = info.resize_mode === "letterbox" ? "letterbox-padded" : "padded";
    actions.push(`${paddingWord} to ${target}`);
  }
  if (info.normalization_applied) actions.push("normalized for model inference");

  if (actions.length === 0) {
    return target
      ? `Image already matches the model input size (${target}); no resize or padding was applied.`
      : "Image was used without resize or padding.";
  }

  const projection = !visualization
    ? ""
    : info.visualization_space === "original"
      ? " The explanation is projected back onto the original image size."
      : " The explanation is shown in model-input space.";
  return `Input image adapted for this model: ${actions.join(", then ")}.${projection}`;
}
