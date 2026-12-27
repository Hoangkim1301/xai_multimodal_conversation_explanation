"""Train the sample models that the standalone image ships, at image build time.

Reuses the benchmark training scripts, so no model file is committed to the repository and the
models are pickled by the same scikit-learn that loads them.

    python build_samples.py <directory with the two training scripts> <output directory>
"""

import importlib.util
import sys
import tempfile
from pathlib import Path


def _load(scripts: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def main(scripts: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as raw:
        tabular = _load(scripts, "train_tabular")
        tabular.HERE = out
        tabular.RAW_DIR = Path(raw)
        tabular.run_dataset(tabular.load_penguins())  # CC0

    text = _load(scripts, "train_text")
    text.ROOT = out
    text.MODELS = {"banking77": text.MODELS["banking77"]}  # CC BY 4.0
    text.main()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
