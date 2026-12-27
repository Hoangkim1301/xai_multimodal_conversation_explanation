"""Open the report in Power BI Desktop with the export folder of this machine filled in.

The local copy in data/powerbi/ is not committed: it holds a local path and, after a refresh,
the data.
Usage: python powerbi/open_report.py
"""

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from factory_pipeline import config

PLACEHOLDER = "C:\\path\\to\\data_pipeline\\data\\export"


def prepare() -> Path:
    target = config.DATA_DIR / "powerbi"
    for part in ("Factory.Report", "Factory.SemanticModel"):  # pages removed here must go there too
        shutil.rmtree(target / part, ignore_errors=True)
    shutil.copytree(
        HERE, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.py", "__pycache__")
    )
    expressions = target / "Factory.SemanticModel" / "definition" / "expressions.tmdl"
    text = expressions.read_text(encoding="utf-8")
    text = text.replace(PLACEHOLDER, str(config.EXPORT_DIR))
    expressions.write_text(text, encoding="utf-8", newline="\r\n")
    return target / "Factory.pbip"


if __name__ == "__main__":
    project = prepare()
    print(f"Open {project} and press Refresh once: a project holds no data.")
    os.startfile(project)
