import io
import os
import pickle
import zipfile
from pathlib import Path

import joblib
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.models import loader
from src.models.scan import UnsafePickleError, is_denied, scan_torch_archive


class _WritesMarker:
    """Pickles to a call that would create `marker` if it ran on load."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        code = f"open({str(self.marker)!r}, 'w').write('ran')"
        return (eval, (code,))


class _RunsOsSystem:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f'echo ran > "{self.marker}"',))


def _tree():
    return DecisionTreeClassifier(max_depth=2).fit([[0, 0], [1, 1], [0, 1], [1, 0]], [0, 1, 1, 0])


def test_benign_joblib_model_loads(tmp_path):
    path = tmp_path / "model.pkl"
    joblib.dump(_tree(), path)

    record = loader.load_model(path)

    assert record.model_type == "classifier"


def test_benign_plain_pickle_model_loads(tmp_path):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(_tree()))

    assert loader.load_model(path).model_type == "classifier"


@pytest.mark.parametrize("protocol", [0, 2, 4, 5])
def test_os_system_payload_is_refused_and_does_not_run(tmp_path, protocol):
    marker = tmp_path / "marker.txt"
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(_RunsOsSystem(marker), protocol=protocol))

    with pytest.raises(UnsafePickleError):
        loader.load_model(path)

    assert not marker.exists()


def test_eval_payload_is_refused_and_does_not_run(tmp_path):
    marker = tmp_path / "marker.txt"
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(_WritesMarker(marker)))

    with pytest.raises(UnsafePickleError):
        loader.load_model(path)

    assert not marker.exists()


def test_joblib_dumped_payload_is_refused_and_does_not_run(tmp_path):
    marker = tmp_path / "marker.txt"
    path = tmp_path / "evil.pkl"
    joblib.dump({"model": _tree(), "extra": _RunsOsSystem(marker)}, path)

    with pytest.raises(UnsafePickleError):
        loader.load_model(path)

    assert not marker.exists()


def test_torch_archive_with_denied_global_is_refused(tmp_path):
    marker = tmp_path / "marker.txt"
    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("model/data.pkl", pickle.dumps(_RunsOsSystem(marker), protocol=4))

    with pytest.raises(UnsafePickleError):
        scan_torch_archive(path)


def test_torch_archive_with_clean_pickle_passes(tmp_path):
    path = tmp_path / "ok.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("model/data.pkl", pickle.dumps({"a": [1, 2, 3]}, protocol=4))
        archive.writestr("model/code/x.py", "print('not scanned')")

    scan_torch_archive(path)


def test_non_zip_pt_file_is_refused(tmp_path):
    path = tmp_path / "bad.pt"
    path.write_bytes(io.BytesIO(b"not a zip").getvalue())

    with pytest.raises(UnsafePickleError):
        scan_torch_archive(path)


@pytest.mark.parametrize(
    ("module", "name", "denied"),
    [
        ("os", "system", True),
        ("posix", "system", True),
        ("subprocess", "Popen", True),
        ("builtins", "eval", True),
        ("builtins", "set", False),
        ("numpy.f2py.crackfortran", "x", True),
        ("sklearn.tree._classes", "DecisionTreeClassifier", False),
        ("numpy.core.multiarray", "_reconstruct", False),
        ("numpy", "ndarray", False),
        ("src.xai.test_models", "TinyCNN", False),
    ],
)
def test_is_denied(module, name, denied):
    assert is_denied(module, name) is denied
