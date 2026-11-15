from __future__ import annotations

from qdb import _qdb
from qdb.library import Library
from qdb.options import LibraryOptions, OutputFormat


class Arctic:
    """Connection to a storage location holding QDB libraries.

    Supported URIs:

    * ``lmdb:///path/to/dir`` (optionally ``?map_size=10GB``) - local LMDB database
    * ``file:///path/to/dir`` - one file per object in a local directory
    * ``mem://`` - in-memory, per ``Arctic`` instance (tests, scratch work)
    * ``s3://bucket/prefix?region=...&endpoint=...`` - S3 or S3-compatible
    * ``r2://bucket/prefix?account_id=...`` - Cloudflare R2 (``jurisdiction=eu``/``fedramp``
      optional); credentials from ``access_key_id``/``secret_access_key`` or the
      ``R2_ACCESS_KEY_ID``/``R2_SECRET_ACCESS_KEY`` environment variables
    * ``azure://container/prefix?account=...`` - Azure Blob Storage
    * ``gs://bucket/prefix`` - Google Cloud Storage

    Cloud URIs also take ``read_concurrency=N``: segment fetches kept in flight (default 64).
    Cloud and ``file://`` URIs take ``read_memory=SIZE`` (default ``1GB``): memory reads may
    hold beyond their results (downloads in flight, and chunks of streaming reads).

    Cloud credentials can come from the URI or the provider's standard environment
    variables (``AWS_*``, ``AZURE_*``, ``GOOGLE_*``; for R2 ``R2_ACCOUNT_ID``,
    ``R2_ACCESS_KEY_ID``, ``R2_SECRET_ACCESS_KEY``, ``R2_JURISDICTION``).
    """

    def __init__(self, uri: str, output_format: OutputFormat | str = OutputFormat.PANDAS):
        self._inner = _qdb.Arctic(uri)
        self._output_format = OutputFormat.resolve(output_format, OutputFormat.PANDAS)

    def __repr__(self) -> str:
        return f"Arctic(uri={self.uri!r})"

    @property
    def uri(self) -> str:
        return self._inner.uri

    def _wrap(self, inner: _qdb.Library, output_format: OutputFormat | str | None) -> Library:
        fmt = OutputFormat.resolve(output_format, self._output_format)
        return Library(inner, self.uri, fmt)

    def create_library(
        self,
        name: str,
        library_options: LibraryOptions | None = None,
        output_format: OutputFormat | str | None = None,
    ) -> Library:
        """Create a library. Raises :class:`qdb.exceptions.LibraryExists` if it exists."""
        opts = library_options or LibraryOptions()
        inner = self._inner.create_library(
            name,
            rows_per_segment=opts.rows_per_segment,
            columns_per_segment=opts.columns_per_segment,
            compression=opts.compression,
        )
        return self._wrap(inner, output_format)

    def get_library(
        self,
        name: str,
        create_if_missing: bool = False,
        library_options: LibraryOptions | None = None,
        output_format: OutputFormat | str | None = None,
    ) -> Library:
        """Open a library, optionally creating it (with ``library_options``) if missing."""
        if create_if_missing:
            opts = library_options or LibraryOptions()
            inner = self._inner.get_or_create_library(
                name,
                rows_per_segment=opts.rows_per_segment,
                columns_per_segment=opts.columns_per_segment,
                compression=opts.compression,
            )
        else:
            inner = self._inner.get_library(name)
        return self._wrap(inner, output_format)

    def __getitem__(self, name: str) -> Library:
        return self.get_library(name)

    def __contains__(self, name: str) -> bool:
        return self.has_library(name)

    def has_library(self, name: str) -> bool:
        return self._inner.has_library(name)

    def list_libraries(self) -> list[str]:
        return self._inner.list_libraries()

    def delete_library(self, name: str) -> None:
        """Delete a library and all its data. Missing libraries are ignored."""
        self._inner.delete_library(name)
