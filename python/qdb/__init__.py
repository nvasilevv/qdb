"""QDB: a serverless, versioned, Arrow-native DataFrame database with a Rust engine.

>>> import qdb, pandas as pd
>>> ac = qdb.Arctic("lmdb:///tmp/qdb")
>>> lib = ac.get_library("research", create_if_missing=True)
>>> lib.write("prices", pd.DataFrame({"close": [1.0, 2.0]}))
>>> lib.read("prices").data
"""

from qdb import exceptions
from qdb._qdb import FORMAT_VERSION
from qdb._qdb import __version__ as __version__
from qdb.arctic import Arctic
from qdb.library import Library, SymbolDescription, VersionedItem, VersionInfo
from qdb.options import LibraryOptions, OutputFormat
from qdb.query import QueryBuilder, where

__all__ = [
    "FORMAT_VERSION",
    "Arctic",
    "Library",
    "LibraryOptions",
    "OutputFormat",
    "QueryBuilder",
    "SymbolDescription",
    "VersionInfo",
    "VersionedItem",
    "exceptions",
    "where",
]
