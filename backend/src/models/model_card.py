"""Read classifier metadata declared in a Markdown model card."""

import re

import yaml

MODEL_CARD_MAX_BYTES = 1024 * 1024


def split_model_card(card: str) -> tuple[dict, str]:
    if len(card.encode("utf-8")) > MODEL_CARD_MAX_BYTES:
        raise ValueError("Model card exceeds 1 MiB")
    if not card.strip() or "\x00" in card:
        raise ValueError("Model card must contain Markdown text")
    lines = card.splitlines()
    if lines[0].rstrip() != "---":
        return {}, card
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].rstrip() == "---")
        # BaseLoader keeps labels such as "yes" and "001" as literal strings.
        fields = yaml.load("\n".join(lines[1:end]), Loader=yaml.BaseLoader)  # noqa: S506
    except (StopIteration, yaml.YAMLError, RecursionError) as exc:
        raise ValueError("Invalid model card YAML front matter") from exc
    if fields is not None and not isinstance(fields, dict):
        raise ValueError("Model card front matter must be a YAML mapping")
    return fields or {}, "\n".join(lines[end + 1 :])


_LABELS = {
    "name": "name",
    "model name": "name",
    "model_name": "name",
    "algorithm": "algorithm",
    "model type": "algorithm",
    "architecture": "algorithm",
    "description": "description",
    "model description": "description",
    "training notes": "training_notes",
    "training_notes": "training_notes",
    "dataset": "dataset_name",
    "dataset name": "dataset_name",
    "dataset_name": "dataset_name",
    "classes": "target_classes",
    "target classes": "target_classes",
    "target_classes": "target_classes",
    "features": "feature_specs",
    "feature specs": "feature_specs",
    "feature_specs": "feature_specs",
}


def _markdown_fields(body: str) -> dict:
    fields = {}
    section = None
    fence = ""
    for line in body.splitlines():
        line = line.strip()
        if fence:
            if line.startswith(fence) and not line.strip(fence[0]):
                fence = ""
            continue
        if match := re.match(r"^(`{3,}|~{3,})", line):
            fence = match[1]
            continue
        if heading := re.match(r"^(#{1,6})\s+(.+)", line):
            title = heading[2].strip(" #")
            section = _LABELS.get(title.lower())
            if len(heading[1]) == 1 and not section:
                name = re.sub(r"^model card\s*(?:for\s+|:\s*)", "", title, flags=re.I)
                if name.lower() != "model card":
                    fields.setdefault("name", [name])
                section = "intro"
            continue
        label, colon, value = line.removeprefix("- ").removeprefix("* ").partition(":")
        if line.startswith("|"):
            columns = line.strip("|").split("|")
            if len(columns) == 2:
                label, value = columns
                colon = ":"
        key = _LABELS.get(label.strip("* ").lower())
        if key and colon:
            fields[key] = [value.removeprefix("**").strip()]
            section = None
        elif section and line:
            fields.setdefault(section, []).append(line)
        elif section == "intro" and fields.get("intro"):
            section = None

    for key, lines in fields.items():
        if key in {"target_classes", "feature_specs"}:
            fields[key] = ", ".join(line.removeprefix("- ") for line in lines)
        else:
            fields[key] = "\n".join(lines).strip()
    if "description" not in fields and fields.get("intro"):
        fields["description"] = fields["intro"]
    return fields


def extract_card_metadata(card: str) -> dict:
    header, body = split_model_card(card)
    fields = _markdown_fields(body)
    for key, value in header.items():
        if isinstance(key, str) and key.lower() in _LABELS and isinstance(value, str | list):
            fields[_LABELS[key.lower()]] = value

    dataset = header.get("dataset")
    if isinstance(dataset, dict):
        if isinstance(dataset.get("name"), str):
            fields["dataset_name"] = dataset["name"]
        for key in ("feature_specs", "target_classes"):
            if key in dataset:
                fields[key] = dataset[key]
    index = header.get("model-index")
    if "name" not in header and "model_name" not in header and isinstance(index, list) and index:
        entry = index[0]
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            fields["name"] = entry["name"]
    if not fields.get("dataset_name") and header.get("datasets"):
        datasets = header["datasets"]
        if isinstance(datasets, str):
            fields["dataset_name"] = datasets
        elif isinstance(datasets, list):
            fields["dataset_name"] = ", ".join(
                dict.fromkeys(d for d in datasets if isinstance(d, str))
            )

    result = {
        key: value.strip()
        for key in ("name", "algorithm", "description", "training_notes")
        if isinstance(value := fields.get(key), str) and value.strip()
    }
    data = {}
    if isinstance(name := fields.get("dataset_name"), str) and name.strip():
        data["name"] = name.strip()
    for key in ("target_classes", "feature_specs"):
        items = fields.get(key)
        if isinstance(items, str):
            items = items.split(",")
        if not isinstance(items, list):
            continue
        values = []
        length = 0
        for item in items:
            if key == "feature_specs":
                if isinstance(item, str):
                    name, _, dtype = item.partition(":")
                elif isinstance(item, dict):
                    name, dtype = item.get("name"), item.get("dtype")
                else:
                    continue
                if not isinstance(name, str) or (dtype is not None and not isinstance(dtype, str)):
                    continue
                length += len(name) + len(dtype or "")
                if length > MODEL_CARD_MAX_BYTES:
                    raise ValueError("Expanded feature specifications exceed 1 MiB")
                if name.strip():
                    values.append({"name": name.strip(), "dtype": (dtype or "float").strip()})
            elif isinstance(item, str):
                length += len(item)
                if length > MODEL_CARD_MAX_BYTES:
                    raise ValueError("Expanded target classes exceed 1 MiB")
                if item.strip():
                    values.append(item.strip())
        if values:
            data[key] = values
    if data:
        result["dataset"] = data
    return result
