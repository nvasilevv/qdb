# QDB

A serverless, versioned DataFrame database for Python research workflows, with a Rust engine
and Arrow-native storage.

- **Serverless**: the Python client reads and writes storage directly. Point it at a local
  directory (LMDB or plain files), S3 (or anything S3-compatible), Cloudflare R2, Azure Blob
  Storage or Google Cloud Storage.
- **Versioned**: every write creates an immutable version. Read any past version by number,
  by timestamp or through a named snapshot.
- **Arrow-native**: data is stored as Arrow IPC segments. Write and read **pandas**,
  **Polars** or **pyarrow** objects, mixed freely.
- **Built for timeseries**: a sorted timestamp index enables fast `date_range` reads,
  `append` and `update`.
- **Cross-platform**: Linux and Windows wheels, Python 3.11+, NumPy 2. macOS builds from the sdist
  (needs a Rust toolchain) but is not tested in CI.

QDB's data model and Python API are modelled on [ArcticDB](https://github.com/man-group/ArcticDB)
5.0 (Apache 2.0). It is an independent implementation with its own storage format; it does not
read ArcticDB libraries.

## Quick start

```python
import pandas as pd
import polars as pl
import qdb

ac = qdb.Arctic("lmdb:///data/qdb")            # or "s3://bucket/prefix?region=eu-west-1"
lib = ac.get_library("research", create_if_missing=True)

prices = pd.DataFrame(
    {"close": [101.2, 102.5, 101.9]},
    index=pd.date_range("2024-01-01", periods=3, name="date"),
)
lib.write("AAPL", prices, metadata={"source": "vendor-x"})
lib.append("AAPL", pd.DataFrame({"close": [103.0]},
                                index=pd.DatetimeIndex(["2024-01-04"], name="date")))

lib.read("AAPL").data                                  # pandas DataFrame
lib.read("AAPL", output_format="polars").data          # Polars DataFrame
lib.read("AAPL", output_format="pyarrow").data         # pyarrow Table
lib.read("AAPL", date_range=("2024-01-02", None), columns=["close"]).data
lib.read("AAPL", as_of=0).data                         # first version

# Lazy queries with the full Polars API, streamed from storage one row slice at a time.
lib.scan("AAPL").filter(pl.col("date") >= pd.Timestamp("2024-01-02")).select(
    pl.col("close").mean()).collect()

# Polars and Arrow data are written directly, without pandas.
df = pl.DataFrame({"ts": pl.datetime_range(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05"),
                                           "1d", eager=True, time_unit="ns"),
                   "v": [1, 2, 3, 4, 5]})
lib.write("signal", df, index_column="ts")

lib.snapshot("2024-01-close")
lib.list_versions("AAPL")
```

## API overview

| `Arctic` | `Library` |
|---|---|
| `Arctic(uri, output_format="pandas")` | `write`, `append`, `update`, `write_metadata` |
| `create_library`, `get_library(create_if_missing=)` | `read`, `head`, `tail`, `scan`, `read_metadata`, `get_description` |
| `list_libraries`, `has_library`, `delete_library` | `list_symbols`, `has_symbol`, `list_versions` |
| `ac["name"]` | `delete(symbol, versions=)`, `prune_previous_versions` |
| | `snapshot`, `list_snapshots`, `delete_snapshot` |
| `QueryBuilder`, `where` | `read(symbol, query_builder=q)` |

Queries run in the engine with an ArcticDB-style `QueryBuilder`: filters, `apply`,
`groupby(...).agg(...)`, `resample(...).agg(...)`, `head`/`tail`/`row_range`/`date_range`
(see [docs/QUERY.md](docs/QUERY.md)):

```python
q = qdb.QueryBuilder()
q = q[q["qty"] > 100].groupby("ticker").agg({"qty": "sum", "avg_px": ("price", "mean")})
lib.read("trades", query_builder=q).data
```

For what `QueryBuilder` does not cover (joins, window functions, sorting), `lib.scan(symbol)`
returns a Polars `LazyFrame` over the same streaming read (Polars >= 1.39).

Storage URIs:

| URI | Backend |
|---|---|
| `lmdb:///path[?map_size=10GB]` | LMDB in a local directory |
| `file:///path` | One file per object in a local directory |
| `mem://` | In-memory (tests) |
| `s3://bucket[/prefix]?region=..&endpoint=..&allow_http=true` | S3 / S3-compatible |
| `r2://bucket[/prefix]?account_id=..[&jurisdiction=eu]` | Cloudflare R2 |
| `azure://container[/prefix]?account=..` | Azure Blob Storage |
| `gs://bucket[/prefix]` | Google Cloud Storage |

Cloud URIs also accept `read_concurrency=N`: how many segment fetches a read keeps in flight
(default 64). Raise it when reading from far away, where each request is a slow round trip.

Cloud and `file://` URIs also accept `read_memory=SIZE` (default `1GB`): how much memory reads
through that `Arctic` may hold beyond their results. Segment downloads in flight share half of
it, so large segments wait for room instead of all arriving at once. Streaming reads (`scan` and
`QueryBuilder` queries) hold two chunks of decoded row slices, each sized to a quarter of it.
Lower it on small machines, e.g. `s3://bucket/prefix?region=us-east-1&read_memory=512MB`.
On object stores, a read of a few columns of a large segment (1 MB or more) fetches only the
byte ranges of those columns.

### Credentials

Keep credentials out of the URI: it ends up in logs, `repr`s and bug reports. Cloud backends
read each provider's standard environment variables. For R2, create an R2 API token in the
Cloudflare dashboard and set `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`
(`R2_JURISDICTION` for EU or FedRAMP buckets):

```python
ac = qdb.Arctic("r2://research-data/qdb")  # account and keys from R2_* environment variables
```

For S3, pass `credentials=` to use credentials that are renewed while the connection is open.
A `boto3.Session` brings everything boto3 supports (profiles in `~/.aws`, SSO, assumed roles,
`credential_process`); boto3 is not a dependency of QDB:

```python
import boto3

ac = qdb.Arctic("s3://research-data/qdb?region=us-east-1", credentials=boto3.Session())
```

`credentials` can also be a callable returning `(access_key, secret_key, session_token,
expiry)`, with `session_token` possibly `None` and `expiry` a timezone-aware `datetime` or
`None`. QDB keeps what it is given and asks again five minutes before the expiry (before every
request when the expiry is `None`), from an engine thread.

Without `credentials=`, keys in `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` /
`AWS_SESSION_TOKEN` are **read once and never renewed**: with temporary keys, every request
fails with `ExpiredToken` once the session token expires, even if the variables are updated.
Use `credentials=` for long jobs, with a session that can renew (a profile, SSO, an assumed
role): a session that itself finds static keys, in those variables or in
`~/.aws/credentials`, is asked once and is just as static.

Without those variables QDB uses a web identity token, container credentials (ECS, EKS Pod
Identity, AWS CloudShell) or the EC2 instance metadata service, all renewed. `~/.aws/config`
and `~/.aws/credentials` are not read.

The URI parameters `access_key_id`, `secret_access_key` and `session_token` still work for
existing callers; they cannot be combined with `credentials=`. Session tokens, access key
ids and signatures are removed from error messages.

## Development

Requirements: a stable Rust toolchain and Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install maturin ".[dev]"
maturin develop --profile dev     # build the extension into the venv
pytest                            # Python tests (mem, lmdb and file backends)
cargo test                        # Rust tests
cargo clippy --workspace --all-targets -- -D warnings && cargo fmt --all --check
ruff check python tests && ruff format --check python tests
```

To test S3 and R2 locally without AWS or Cloudflare accounts, run the capability suite or wrap
`pytest` / `cargo test` with `benchmarks/local_s3.py` (uses `versitygw` if installed, else the
`moto` emulator in `ci/s3_emulator.py`):

```bash
python benchmarks/s3_capabilities.py              # verify QDB capabilities on s3:// and r2://
python benchmarks/local_s3.py -- pytest -k "s3 or r2"
```

See `benchmarks/README.md` and `.github/workflows/ci.yml` for details.

Docs: [architecture](docs/ARCHITECTURE.md), [on-disk format](docs/FORMAT.md),
[roadmap](docs/ROADMAP.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in QDB by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.
