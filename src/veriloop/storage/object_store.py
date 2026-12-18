"""MinIO S3-compatible object storage with local filesystem fallback."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from veriloop.config import Settings
from veriloop.logging_setup import get_logger

logger = get_logger("veriloop.object_store")


class ObjectStore:
    """Stores raw uploaded datasets, seed snapshots, and source documents."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.bucket = settings.minio_bucket
        self.local_dir = Path(settings.local_object_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self._client: Any = None
        self.backend_name = "local-fs"

        if not settings.is_local_mode:
            try:
                from minio import Minio

                client = Minio(
                    settings.minio_endpoint,
                    access_key=settings.minio_access_key,
                    secret_key=settings.minio_secret_key,
                    secure=settings.minio_secure,
                )
                if not client.bucket_exists(self.bucket):
                    client.make_bucket(self.bucket)
                self._client = client
                self.backend_name = "minio"
                logger.info(
                    "minio_connected",
                    endpoint=settings.minio_endpoint,
                    bucket=self.bucket,
                )
            except Exception as exc:
                logger.warning("minio_unavailable_fallback_local", error=str(exc))

    def put_bytes(
        self,
        object_name: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        safe_name = object_name.replace("\\", "/").lstrip("/")
        if self._client is not None:
            try:
                self._client.put_object(
                    self.bucket,
                    safe_name,
                    io.BytesIO(data),
                    length=len(data),
                    content_type=content_type,
                )
                return f"s3://{self.bucket}/{safe_name}"
            except Exception as exc:
                logger.warning("minio_put_failed", key=safe_name, error=str(exc))
        target = self.local_dir / safe_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return str(target)

    def list_objects(self) -> list[str]:
        if self._client is not None:
            try:
                return [obj.object_name for obj in self._client.list_objects(self.bucket, recursive=True)]
            except Exception:
                pass
        return [
            str(p.relative_to(self.local_dir)).replace("\\", "/")
            for p in self.local_dir.rglob("*")
            if p.is_file()
        ]

    def health(self) -> dict[str, Any]:
        ok = True
        if self._client is not None:
            try:
                ok = bool(self._client.bucket_exists(self.bucket))
            except Exception:
                ok = False
        return {"backend": self.backend_name, "bucket": self.bucket, "ok": ok}
