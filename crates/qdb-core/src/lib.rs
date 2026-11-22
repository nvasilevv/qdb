//! QDB: a serverless, versioned, Arrow-native dataframe store.
//!
//! Data is organised as `Arctic` (a storage location) → `Library` → symbol → versions.
//! Every write creates an immutable version; data is split into row slices and column
//! groups stored as Arrow IPC segments. See `docs/ARCHITECTURE.md` and `docs/FORMAT.md`.

mod arctic;
mod codec;
mod columnar;
mod error;
mod frame;
mod keys;
mod library;
mod model;
mod partial;
mod query;

pub use arctic::Arctic;
pub use error::{QdbError, Result};
pub use frame::InputTable;
pub use library::{
    AsOf, Description, DirectPlanOrFallback, DirectRead, Library, PreparedRead, ReadOptions,
    ReadResult, RowRange, Scan, SnapshotInfo, SnapshotOptions, StreamingDirectPlan, UpdateOptions,
    VersionListing, WriteOptions,
};
pub use model::{Compression, FORMAT_VERSION, LibraryOptions, VersionRecord};
pub use qdb_storage as storage;
pub use query::QueryResult;
