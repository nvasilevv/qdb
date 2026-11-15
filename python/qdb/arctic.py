from __future__ import annotations

from typing import Any

from qdb import _qdb
from qdb._credentials import credential_callback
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
      optional)
    * ``azure://container/prefix?account=...`` - Azure Blob Storage
    * ``gs://bucket/prefix`` - Google Cloud Storage

    Cloud URIs also take ``read_concurrency=N``: segment fetches kept in flight (default 64).

    Keep credentials out of the URI. Cloud backends read the provider's standard environment
    variables (``AWS_*``, ``AZURE_*``, ``GOOGLE_*``; for R2 ``R2_ACCOUNT_ID``,
    ``R2_ACCESS_KEY_ID``, ``R2_SECRET_ACCESS_KEY``, ``R2_JURISDICTION``).

    For S3, ``credentials`` supplies credentials that are renewed while the connection is
    open. Pass a ``boto3.Session`` (or any object whose ``get_credentials()`` returns
    botocore credentials) to use everything boto3 supports: profiles, SSO, assumed roles,
    ``credential_process``::

        ac = qdb.Arctic("s3://bucket/prefix?region=us-east-1", credentials=boto3.Session())

    or a callable returning ``(access_key, secret_key, session_token, expiry)``, where
    ``session_token`` may be ``None`` and ``expiry`` is a timezone-aware ``datetime`` or
    ``None``. The result is kept and the source is asked again five minutes before the
    expiry (before every request when the expiry is ``None``), from an engine thread.

    Without ``credentials``, temporary keys in ``AWS_ACCESS_KEY_ID`` /
    ``AWS_SECRET_ACCESS_KEY`` / ``AWS_SESSION_TOKEN`` are read once and never renewed:
    requests fail with ``ExpiredToken`` once the session token expires.
    """

    def __init__(
        self,
        uri: str,
        output_format: OutputFormat | str = OutputFormat.PANDAS,
        credentials: Any = None,
    ):
        callback = None if credentials is None else credential_callback(credentials)
        self._inner = _qdb.Arctic(uri, callback)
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
