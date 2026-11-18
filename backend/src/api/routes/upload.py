import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.api.schemas import TrainingDataUploadResponse, UploadInspectionResponse, UploadResponse
from src.api.upload_helpers import copy_upload_file
from src.config.settings import settings
from src.models import loader
from src.models import metadata as meta_module
from src.models.inspection import inspect_model
from src.models.metadata import MODEL_CARD_MAX_BYTES, ModelMetadata

router = APIRouter()

_ALLOWED_EXTENSIONS = {".pkl", ".pt"}


@router.post("/upload/inspect", response_model=UploadInspectionResponse)
async def inspect_uploaded_model(file: UploadFile = File(...)) -> UploadInspectionResponse:  # noqa: B008
    """Inspect a model artifact without registering or persisting it."""
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=422, detail="Only .pkl and .pt files are accepted")

    safe_name = Path(filename).name
    if not safe_name or safe_name != Path(safe_name).name or ".." in safe_name:
        raise HTTPException(status_code=422, detail="Invalid filename")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240 — bounded request-scoped setup; async storage is separate.
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".inspection-",
            suffix=suffix,
            dir=upload_dir,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
        await copy_upload_file(
            file,
            temp_path,
            max_bytes,
            f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB",
        )

        inspection = inspect_model(temp_path)
        return UploadInspectionResponse(
            filename=safe_name,
            model_type=inspection.model_type,
            framework=inspection.framework,
            modality=inspection.modality,
            fields={
                name: {
                    "value": field.value,
                    "source": field.source,
                    "confidence": field.confidence,
                }
                for name, field in inspection.fields.items()
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to inspect model: {exc}") from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@router.post("/upload", response_model=UploadResponse)
async def upload_model(
    file: UploadFile = File(...),  # noqa: B008
    metadata: str = Form(...),  # JSON string from MetadataForm
    model_card: UploadFile | None = File(None),  # noqa: B008
) -> UploadResponse:
    """Upload a model artifact and its dataset/model metadata.

    Security note: pickle/joblib artifacts execute arbitrary Python on load.
    Only upload files you trust.
    """
    # --- Validate extension ---
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail="Only .pkl and .pt files are accepted",
        )

    # --- Sanitise filename — no path traversal ---
    safe_name = Path(filename).name
    if not safe_name or safe_name != Path(safe_name).name or ".." in safe_name:
        raise HTTPException(status_code=422, detail="Invalid filename")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    try:
        model_metadata = ModelMetadata.model_validate_json(metadata)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid metadata: {exc}") from exc

    if model_card is not None:
        if Path(model_card.filename or "").suffix.lower() != ".md":
            raise HTTPException(422, "Model card must be a Markdown (.md) file")
        raw = await model_card.read(MODEL_CARD_MAX_BYTES + 1)
        if len(raw) > MODEL_CARD_MAX_BYTES:
            raise HTTPException(422, "Model card exceeds 1 MiB")
        try:
            model_metadata.model_card = ModelMetadata.validate_model_card(raw.decode("utf-8-sig"))
        except UnicodeDecodeError as exc:
            raise HTTPException(422, "Model card must be UTF-8") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    # Auto-name: use filename stem if user left name empty
    if not model_metadata.name:
        model_metadata.name = Path(safe_name).stem

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240 — bounded request-scoped setup; async storage is separate.
    temp_path: Path | None = None
    dest = upload_dir / safe_name
    promoted = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".upload-",
            suffix=suffix,
            dir=upload_dir,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
        await copy_upload_file(
            file,
            temp_path,
            max_bytes,
            f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB",
        )
        record = loader.load_model(temp_path)
        loader.apply_metadata_hints(record, model_metadata, source_name=safe_name)
        if record.modality == "image" and not (
            isinstance(record.preprocessing, dict) and record.preprocessing.get("size")
        ):
            raise HTTPException(
                status_code=422,
                detail=(
                    "Image preprocessing contract is required for image models. "
                    "Provide the target size. Color mode and normalization are optional."
                ),
            )
        temp_path.replace(dest)
        temp_path = None
        promoted = True
        record.path = dest.resolve()
    except Exception as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        if promoted:
            dest.unlink(missing_ok=True)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=422, detail=f"Failed to load model: {exc}") from exc

    meta_module.store(record.model_id, model_metadata)
    loader.register(record)

    return UploadResponse(
        model_id=record.model_id,
        name=model_metadata.name,
        model_type=record.model_type,
        framework=record.framework,
        n_classes=record.n_classes,
        classes=record.classes,
        feature_names=[f.name for f in model_metadata.dataset.feature_specs],
    )


# ---------------------------------------------------------------------------
# Training data upload
# ---------------------------------------------------------------------------

_ALLOWED_CSV_EXTENSIONS = {".csv", ".txt"}


@router.post("/upload/training-data", response_model=TrainingDataUploadResponse)
async def upload_training_data(
    model_id: str = Form(...),
    file: UploadFile = File(...),  # noqa: B008
) -> TrainingDataUploadResponse:
    """Upload training data (CSV) associated with a registered model.

    The CSV is stored alongside the model. Feature statistics (mean, std)
    are computed and stored in the model's metadata.
    """
    # --- Validate model exists ---
    record = loader.get_by_id(model_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")

    # --- Validate extension ---
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_CSV_EXTENSIONS:
        raise HTTPException(status_code=422, detail="Only CSV files are accepted")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240 — bounded request-scoped setup; async storage is separate.
    temp_path: Path | None = None
    dest = upload_dir / f"{model_id}_training.csv"
    import pandas as pd

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".training-",
            suffix=suffix,
            dir=upload_dir,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
        await copy_upload_file(
            file,
            temp_path,
            max_bytes,
            f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB",
        )
        df = pd.read_csv(temp_path)
    except Exception as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=422, detail=f"Failed to parse CSV: {exc}") from exc

    try:
        n_samples = len(df)

        # Compute mean/std per numeric column
        feature_stats: dict[str, dict[str, float]] = {}
        for col in df.select_dtypes(include="number").columns:
            feature_stats[col] = {
                "mean": round(float(df[col].mean()), 4),
                "std": round(float(df[col].std()), 4),
            }

        temp_path.replace(dest)
        temp_path = None

        # Update metadata with feature_mean/feature_std
        model_meta = meta_module.get(model_id)
        if model_meta is not None:
            for fspec in model_meta.dataset.feature_specs:
                if fspec.name in feature_stats:
                    fspec.feature_mean = feature_stats[fspec.name]["mean"]
                    fspec.feature_std = feature_stats[fspec.name]["std"]

        # Associate training data path with model
        loader.set_training_data(model_id, dest)

        return TrainingDataUploadResponse(
            model_id=model_id,
            training_data_path=str(dest),
            n_samples=n_samples,
            feature_stats=feature_stats,
        )
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
