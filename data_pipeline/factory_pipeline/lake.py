"""The data lake: Parquet files in a local folder or in an S3 compatible bucket."""

import os

import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import fs

from factory_pipeline import config


def filesystem(uri: str) -> tuple[fs.FileSystem, str]:
    """Return the filesystem and base path for a lake URI."""
    if not uri.startswith("s3://"):
        return fs.LocalFileSystem(), uri.rstrip("/")
    endpoint = os.environ.get("S3_ENDPOINT") or None
    scheme = "https" if os.environ.get("S3_USE_SSL", "true").lower() == "true" else "http"
    s3 = fs.S3FileSystem(
        access_key=os.environ.get("S3_ACCESS_KEY") or None,
        secret_key=os.environ.get("S3_SECRET_KEY") or None,
        endpoint_override=endpoint,
        scheme=scheme,
        region=os.environ.get("AWS_REGION", "eu-central-1"),
        allow_bucket_creation=True,
    )
    return s3, uri[len("s3://") :].rstrip("/")


def write_partition(table: pa.Table, name: str, load_date: str, uri: str | None = None) -> None:
    """Replace one `raw/<name>/load_date=<date>/` partition. Re-running gives the same result."""
    filesystem_, base = filesystem(uri or config.LAKE_URI)
    folder = f"{base}/raw/{name}/load_date={load_date}"
    filesystem_.create_dir(folder, recursive=True)
    path = f"{folder}/part-0.parquet"
    if table.num_rows == 0:
        if filesystem_.get_file_info(path).type != fs.FileType.NotFound:
            filesystem_.delete_file(path)
        return
    pq.write_table(table, path, filesystem=filesystem_)
