"""Exceptions raised by QDB. All derive from :class:`QdbException`."""

from qdb._qdb import (
    ConcurrentModification,
    CorruptData,
    InvalidInput,
    LibraryExists,
    LibraryNotFound,
    QdbException,
    SchemaMismatch,
    SnapshotExists,
    SnapshotNotFound,
    StorageException,
    SymbolNotFound,
    UnsortedIndex,
    UnsupportedFormat,
    VersionNotFound,
)

__all__ = [
    "ConcurrentModification",
    "CorruptData",
    "InvalidInput",
    "LibraryExists",
    "LibraryNotFound",
    "QdbException",
    "SchemaMismatch",
    "SnapshotExists",
    "SnapshotNotFound",
    "StorageException",
    "SymbolNotFound",
    "UnsortedIndex",
    "UnsupportedFormat",
    "VersionNotFound",
]
