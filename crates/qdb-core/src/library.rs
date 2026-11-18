use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use futures::{StreamExt, TryStreamExt};
use qdb_storage::{PutMode, ReadReservation, Storage, StorageError};

use crate::codec;
use crate::error::{QdbError, Result};
use crate::frame::{self, Frame, InputTable};
use crate::keys::{self, LibraryKeys};
use crate::model::{
    BASE_FORMAT_VERSION, IndexRecord, LibraryOptions, PARQUET_INDEX_FORMAT_VERSION,
    SegmentEncoding, SegmentEntry, SnapshotRecord, VersionRecord, WINDOWED_INDEX_FORMAT_VERSION,
    check_format, from_json, to_json,
};
use crate::partial;

const IO_CONCURRENCY: usize = 16;
const MAX_COMMIT_ATTEMPTS: usize = 32;
/// Bytes of segments per write transaction on stores with batched writes. Moderate batches
/// keep the disk streaming while later segments encode; 8-64 MB measured within noise.
const BATCH_WRITE_BYTES: usize = 32 << 20;
/// Segments fetched per `get_many` on reads.
const FETCH_BATCH: usize = 64;
/// Minimum row slices per fetch of a [`Library::scan`]; the next chunk is prefetched. Stores
/// with a higher [`Storage::read_concurrency`] fetch more slices per chunk.
const SCAN_CHUNK: usize = 4;
/// IPC segments smaller than this are decoded on the calling task rather than the blocking
/// pool.
const INLINE_DECODE_BYTES: usize = 256 << 10;
/// On stores that prefer range reads, IPC segments at least this large are read as byte
/// ranges of the columns needed (two round trips: the head, then the columns) rather than
/// whole, when those columns are at most [`RANGE_READ_MAX_SHARE`] of the segment.
const RANGE_READ_MIN_BYTES: u64 = 1 << 20;
const RANGE_READ_MAX_SHARE: f64 = 0.5;

/// Which version of a symbol to read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum AsOf {
    #[default]
    Latest,
    Version(u64),
    Snapshot(String),
    /// The latest version created at or before this time (ns since the Unix epoch).
    Timestamp(i64),
}

impl std::fmt::Display for AsOf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AsOf::Latest => write!(f, "latest"),
            AsOf::Version(v) => write!(f, "version {v}"),
            AsOf::Snapshot(s) => write!(f, "snapshot '{s}'"),
            AsOf::Timestamp(t) => write!(f, "timestamp {t}ns"),
        }
    }
}

/// Rows to read. Negative positions count from the end, as in Python slicing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowRange {
    Range {
        start: Option<i64>,
        end: Option<i64>,
    },
    /// First `n` rows; negative `n` means all but the last `-n`.
    Head(i64),
    /// Last `n` rows; negative `n` means all but the first `-n`.
    Tail(i64),
}

impl RowRange {
    /// Absolute `[start, end)` rows for a symbol of `total` rows.
    pub(crate) fn resolve(self, total: u64) -> (u64, u64) {
        let total_i = i64::try_from(total).unwrap_or(i64::MAX);
        let clamp = |v: i64| -> u64 {
            let v = if v < 0 { total_i.saturating_add(v) } else { v };
            v.clamp(0, total_i) as u64
        };
        let (start, end) = match self {
            RowRange::Range { start, end } => (clamp(start.unwrap_or(0)), end.map_or(total, clamp)),
            RowRange::Head(n) => (0, clamp(n)),
            RowRange::Tail(n) if n >= 0 => (total.saturating_sub(n as u64), total),
            RowRange::Tail(n) => (clamp(n.saturating_neg()), total),
        };
        (start, end.max(start))
    }
}

#[derive(Debug, Clone, Default)]
pub struct WriteOptions {
    /// Name of a timestamp column to use as the sorted timeseries index.
    pub index_column: Option<String>,
    pub metadata: Option<Vec<u8>>,
    pub normalization: Option<String>,
    pub prune_previous_versions: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UpdateOptions {
    /// Inclusive range (ns) to replace. Defaults to the span of the new data.
    pub date_range: Option<(i64, i64)>,
    /// Create the symbol if it does not exist.
    pub upsert: bool,
    /// Index column for data passed to update. Must match the stored one if given.
    pub index_column: Option<String>,
    pub metadata: Option<Vec<u8>>,
    pub normalization: Option<String>,
    pub prune_previous_versions: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ReadOptions {
    pub as_of: AsOf,
    /// Columns to return, in order. The index column is always included.
    pub columns: Option<Vec<String>>,
    /// Inclusive range (ns) on the timeseries index.
    pub date_range: Option<(i64, i64)>,
    pub row_range: Option<RowRange>,
    /// Allow the result to view storage memory (LMDB) instead of copying it out. Such a
    /// result pins storage resources: copy what you keep and drop it promptly, or call
    /// [`ReadResult::into_owned`].
    pub allow_views: bool,
}

#[derive(Debug, Clone)]
pub struct ReadResult {
    pub version: VersionRecord,
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    /// Absolute position of the first returned row within the version.
    pub first_row: u64,
    /// Address ranges of storage memory the batches may view (only with
    /// [`ReadOptions::allow_views`] on stores whose values pin storage), sorted by start.
    pub view_ranges: Vec<std::ops::Range<usize>>,
}

impl ReadResult {
    pub fn num_rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// Copy out any columns that still view storage memory.
    pub fn into_owned(mut self) -> Result<Self> {
        if self.view_ranges.is_empty() {
            return Ok(self);
        }
        let ranges = std::mem::take(&mut self.view_ranges);
        self.batches = self
            .batches
            .into_iter()
            .map(|b| codec::copy_aliased_any(b, &ranges))
            .collect::<Result<_>>()?;
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub struct Description {
    pub version: VersionRecord,
    pub schema: SchemaRef,
    pub num_rows: u64,
    pub num_row_slices: usize,
    pub num_column_groups: usize,
    pub index_start: Option<i64>,
    pub index_end: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionListing {
    pub symbol: String,
    pub version: u64,
    pub created_ns: i64,
    pub snapshots: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SnapshotOptions {
    pub metadata: Option<Vec<u8>>,
    /// Symbols to include; defaults to every symbol.
    pub symbols: Option<Vec<String>>,
    pub skip_symbols: Vec<String>,
    /// Pin specific versions instead of the latest.
    pub versions: HashMap<String, u64>,
}

#[derive(Debug, Clone)]
pub struct SnapshotInfo {
    pub name: String,
    pub created_ns: i64,
    pub metadata: Option<Vec<u8>>,
    pub symbols: Vec<(String, u64)>,
}

/// A namespace of versioned symbols.
#[derive(Debug, Clone)]
pub struct Library {
    storage: Arc<dyn Storage>,
    name: String,
    keys: LibraryKeys,
    options: LibraryOptions,
}

/// Objects to create atomically with a version record. On stores with batched writes this
/// includes the last data segments, so a small write commits in a single transaction.
struct PendingIndex {
    key: String,
    bytes: bytes::Bytes,
    unflushed: Vec<(String, bytes::Bytes, PutMode)>,
}

/// Segments written (or queued) by [`Library::write_segments`].
struct WrittenSegments {
    segments: Vec<SegmentEntry>,
    /// Encoded segments not yet stored; they go into the commit transaction.
    unflushed: Vec<(String, bytes::Bytes, PutMode)>,
}

impl WrittenSegments {
    fn keys(&self) -> Vec<String> {
        self.segments.iter().map(|s| s.key.clone()).collect()
    }
}

/// What a new version written from segments records, besides the segments themselves.
struct Draft<'a> {
    base: Base,
    schema: &'a Schema,
    index_column: Option<String>,
    num_rows: u64,
    column_groups: Vec<Vec<usize>>,
    segments: Vec<SegmentEntry>,
    metadata: Option<Vec<u8>>,
    normalization: Option<String>,
    prune_previous_versions: bool,
}

enum Base {
    /// Plain write: take the next free version number.
    Any,
    /// Derived from this version (or from nothing): fail if someone else got there first.
    Exactly(Option<u64>),
}

/// Why [`Library::commit`] failed.
struct CommitError {
    error: QdbError,
    /// The version record was written and a later step failed: the version exists.
    committed: bool,
}

impl From<QdbError> for CommitError {
    fn from(error: QdbError) -> Self {
        Self {
            error,
            committed: false,
        }
    }
}

pub(crate) fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// Segments of one row slice, all groups.
fn row_slices(index: &IndexRecord) -> Vec<&[SegmentEntry]> {
    index
        .segments
        .chunk_by(|a, b| a.row_start == b.row_start)
        .collect()
}

/// A read resolved to a version and the row slices it touches, before any data is fetched.
pub(crate) struct ReadPlan {
    pub version: VersionRecord,
    pub index: IndexRecord,
    /// Full stored schema.
    stored: SchemaRef,
    /// Schema of the result: `fields` of `stored`, with its metadata.
    pub schema: SchemaRef,
    fields: Vec<usize>,
    /// Selected row slices, as ranges of `index.segments`.
    slices: Vec<std::ops::Range<usize>>,
    /// Requested rows `[start, end)`.
    pub rows: (u64, u64),
    date_range: Option<(i64, i64)>,
}

impl ReadPlan {
    fn slice(&self, i: usize) -> &[SegmentEntry] {
        &self.index.segments[self.slices[i].clone()]
    }

    /// Cut fetched slice `i` down to the requested rows and dates. Returns the batch (with
    /// `schema`) and the absolute position of its first row.
    fn trim(&self, i: usize, batch: RecordBatch) -> Result<(RecordBatch, u64)> {
        let s = &self.slice(i)[0];
        let (row_lo, row_hi) = self.rows;
        let lo = row_lo.max(s.row_start) - s.row_start;
        let hi = row_hi.min(s.row_end) - s.row_start;
        let mut batch = batch.slice(lo as usize, (hi - lo) as usize);
        let mut first = s.row_start + lo;
        if let Some((date_lo, date_hi)) = self.date_range
            && batch.num_rows() > 0
        {
            let ns = frame::index_ns(batch.column(0).as_ref())?;
            let a = ns.partition_point(|v| *v < date_lo);
            let b = ns.partition_point(|v| *v <= date_hi);
            batch = batch.slice(a, b.max(a) - a);
            first += a as u64;
        }
        Ok((frame::with_schema(&batch, &self.schema)?, first))
    }
}

/// Re-raise a panic from a spawned task; report a cancellation as an error.
pub(crate) fn join_error(e: tokio::task::JoinError) -> QdbError {
    match e.try_into_panic() {
        Ok(panic) => std::panic::resume_unwind(panic),
        Err(e) => QdbError::Storage(StorageError::Backend(e.to_string())),
    }
}

/// Row slices fetched for a [`ReadPlan`] and trimmed to it.
pub(crate) struct Fetched {
    /// The non-empty batches, in row order.
    pub batches: Vec<RecordBatch>,
    /// Absolute position of the first returned row.
    pub first_row: Option<u64>,
    /// Storage ranges the batches view (only when fetched with views).
    view_ranges: Vec<std::ops::Range<usize>>,
}

/// A streaming read from [`Library::scan`]: the selected row slices in order, fetched a
/// chunk of slices at a time while the next chunk is prefetched. Dropping it aborts the
/// prefetch; batches are always owned (no LMDB pinning).
///
/// A chunk holds as many slices as fit a quarter of the store's read memory budget once
/// decoded, up to a maximum: the scan holds two chunks (the one being consumed and the one
/// being fetched), and downloads in flight take the other half of the budget. Decoded sizes are
/// estimated from the schema until the first chunk arrives, then measured.
pub struct Scan {
    library: Library,
    plan: Arc<ReadPlan>,
    /// Most row slices per fetch.
    max_chunk: usize,
    /// Decoded bytes one chunk may hold.
    chunk_bytes: usize,
    /// Decoded bytes per row, estimated and then measured.
    row_bytes: f64,
    /// Next slice to fetch.
    next: usize,
    pending: Option<tokio::task::JoinHandle<Result<Fetched>>>,
    /// Batches of the current chunk not yet returned by [`Scan::next_batch`].
    ready: VecDeque<RecordBatch>,
}

/// Share of the read memory budget one scan chunk may hold (see [`Scan`]).
const CHUNK_SHARE: usize = 4;

/// Bytes of the rows `batches` hold (excluding unused parts of shared buffers).
fn decoded_bytes(batches: &[RecordBatch]) -> usize {
    batches
        .iter()
        .flat_map(|b| b.columns())
        .map(|c| c.to_data().get_slice_memory_size().unwrap_or(0))
        .sum()
}

impl Scan {
    pub(crate) fn new(library: Library, plan: ReadPlan, max_chunk: usize) -> Self {
        let memory = library
            .storage
            .read_budget()
            .map_or(qdb_storage::DEFAULT_READ_MEMORY, |b| b.bytes());
        let row_bytes = row_width(&plan.stored, plan.fields.iter().copied()) as f64;
        Scan {
            library,
            plan: Arc::new(plan),
            max_chunk: max_chunk.max(1),
            chunk_bytes: memory / CHUNK_SHARE,
            row_bytes,
            next: 0,
            pending: None,
            ready: VecDeque::new(),
        }
    }

    /// End of the chunk starting at `self.next`: at least one slice, then as many as fit
    /// `chunk_bytes`, up to `max_chunk`.
    fn chunk_end(&self) -> usize {
        let total = self.plan.slices.len();
        let mut end = self.next;
        let mut bytes = 0.0;
        while end < total && end - self.next < self.max_chunk {
            let s = &self.plan.slice(end)[0];
            let add = (s.row_end - s.row_start) as f64 * self.row_bytes;
            if end > self.next && bytes + add > self.chunk_bytes as f64 {
                break;
            }
            bytes += add;
            end += 1;
        }
        end
    }

    /// Measure the decoded size of a fetched chunk, for sizing the next ones.
    fn observe(&mut self, batches: &[RecordBatch]) {
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        if rows > 0 {
            self.row_bytes = (decoded_bytes(batches) as f64 / rows as f64).max(1.0);
        }
    }

    pub fn version(&self) -> &VersionRecord {
        &self.plan.version
    }

    /// Schema of every batch.
    pub fn schema(&self) -> &SchemaRef {
        &self.plan.schema
    }

    fn prefetch(&mut self) -> Option<tokio::task::JoinHandle<Result<Fetched>>> {
        let end = self.chunk_end();
        if self.next == end {
            return None;
        }
        let (library, plan, which) = (self.library.clone(), self.plan.clone(), self.next..end);
        self.next = end;
        Some(tokio::spawn(async move {
            library.fetch_planned(&plan, which, false).await
        }))
    }

    /// The next chunk of row slices (possibly with no batches if all were trimmed away), or
    /// `None` once the scan is exhausted. Must be called within a tokio runtime.
    pub(crate) async fn next_chunk(&mut self) -> Result<Option<Fetched>> {
        let Some(task) = self.pending.take().or_else(|| self.prefetch()) else {
            return Ok(None);
        };
        self.pending = self.prefetch();
        let fetched = task.await.map_err(join_error)??;
        self.observe(&fetched.batches);
        Ok(Some(fetched))
    }

    /// The next non-empty batch, or `None` once the scan is exhausted. Must be called
    /// within a tokio runtime (prefetches run as tasks on it).
    pub async fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            if let Some(batch) = self.ready.pop_front() {
                return Ok(Some(batch));
            }
            match self.next_chunk().await? {
                Some(fetched) => self.ready.extend(fetched.batches),
                None => return Ok(None),
            }
        }
    }
}

impl Drop for Scan {
    fn drop(&mut self) {
        if let Some(task) = &self.pending {
            task.abort();
        }
    }
}

/// One segment file to fetch and decode for [`Library::fetch_slices`], and the row slices
/// (whole file or windows of it) that use it. Each file is decoded once per read.
struct FileJob {
    key: String,
    cols: Vec<usize>,
    uses: Vec<FileUse>,
    /// Bytes the fetch will hold: the file's size (or, for range reads, the share of it the
    /// columns take), or an estimate for index objects written before sizes were recorded.
    estimate: usize,
    /// Read only the byte ranges of `cols` from this file of the given size.
    ranged: Option<u64>,
}

impl FileJob {
    /// The job for `segment` of `group`, a row slice of `rows` rows.
    fn new(segment: &SegmentEntry, group: &GroupRead, rows: usize) -> Self {
        let ranged = segment.size.filter(|&size| {
            group.range_share.is_some()
                && segment.encoding == SegmentEncoding::Ipc
                && size >= RANGE_READ_MIN_BYTES
        });
        let estimate = match (ranged, segment.size) {
            (Some(size), _) => {
                (size as f64 * group.range_share.unwrap_or(1.0)) as usize
                    + partial::HEAD_BYTES as usize
            }
            (None, Some(size)) => size as usize,
            (None, None) => {
                let file_rows = segment.offset.unwrap_or(0) as usize + rows;
                file_rows.saturating_mul(group.row_bytes)
            }
        };
        Self {
            key: segment.key.clone(),
            cols: group.cols.clone(),
            uses: Vec::new(),
            estimate,
            ranged,
        }
    }
}

/// What a fetch reads from the files of one column group, and what that costs.
struct GroupRead {
    /// The segment columns read, sorted.
    cols: Vec<usize>,
    /// Estimated bytes per row of a whole file, for index objects that do not record sizes.
    row_bytes: usize,
    /// When the columns can be read as byte ranges, the share of each file they take.
    range_share: Option<f64>,
}

/// Where the schema positions a fetch reads live in an index's segment files.
struct ColumnPlan {
    /// `(group, column within the segment)` of each requested position, in request order.
    located: Vec<(usize, usize)>,
    groups: BTreeMap<usize, GroupRead>,
}

impl ColumnPlan {
    /// `range_reads`: whether the store would rather read byte ranges of files than whole ones.
    fn new(
        index: &IndexRecord,
        schema: &Schema,
        fields: &[usize],
        range_reads: bool,
    ) -> Result<Self> {
        let has_index = index.index_column.is_some();
        let mut location: HashMap<usize, (usize, usize)> = HashMap::new();
        for (g, positions) in index.column_groups.iter().enumerate() {
            for (j, &p) in positions.iter().enumerate() {
                location.insert(p, (g, j + usize::from(has_index)));
            }
        }
        if has_index {
            // The index column is repeated in every segment; read it from group 0.
            location.insert(0, (0, 0));
        }
        let mut located = Vec::with_capacity(fields.len());
        let mut read: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &f in fields {
            let (g, col) = *location
                .get(&f)
                .ok_or_else(|| QdbError::corrupt("index", "column missing from layout"))?;
            located.push((g, col));
            read.entry(g).or_default().push(f);
        }
        let groups = read
            .into_iter()
            .map(|(g, read)| {
                let mut cols: Vec<usize> = read.iter().map(|f| location[f].1).collect();
                cols.sort_unstable();
                cols.dedup();
                let stored = index.column_groups.get(g).into_iter().flatten().copied();
                let file_fields: Vec<usize> =
                    has_index.then_some(0).into_iter().chain(stored).collect();
                let row_bytes = row_width(schema, file_fields.iter().copied());
                let range_share = range_reads
                    .then(|| row_width(schema, read.iter().copied()) as f64 / row_bytes as f64)
                    .filter(|share| {
                        *share <= RANGE_READ_MAX_SHARE
                            && file_fields
                                .iter()
                                .all(|&f| partial::laid_out(&schema.fields()[f]))
                    });
                let group = GroupRead {
                    cols,
                    row_bytes,
                    range_share,
                };
                (g, group)
            })
            .collect();
        Ok(Self { located, groups })
    }
}

/// The files to fetch for `slices`, one job per file and set of columns, each listing the
/// slices that use it.
fn file_jobs(slices: &[&[SegmentEntry]], columns: &ColumnPlan) -> Result<Vec<FileJob>> {
    let mut files: Vec<FileJob> = Vec::new();
    let mut by_file: HashMap<(String, Vec<usize>), usize> = HashMap::new();
    for (i, slice) in slices.iter().enumerate() {
        let rows = (slice[0].row_end - slice[0].row_start) as usize;
        for (&g, group) in &columns.groups {
            let segment = slice
                .iter()
                .find(|s| s.group == g)
                .ok_or_else(|| QdbError::corrupt(&slice[0].key, format!("missing group {g}")))?;
            let at = *by_file
                .entry((segment.key.clone(), group.cols.clone()))
                .or_insert_with(|| {
                    files.push(FileJob::new(segment, group, rows));
                    files.len() - 1
                });
            let window = segment.offset.map(|o| (o as usize, rows));
            files[at].uses.push((i, g, window));
        }
    }
    Ok(files)
}

/// What was fetched for a [`FileJob`].
enum Payload {
    /// The whole file, or `None` if it is missing.
    Whole(Option<bytes::Bytes>),
    /// The layout of an IPC file and the byte ranges of the columns needed.
    Ranges(partial::Layout, Vec<bytes::Bytes>),
}

/// A fetched file, with the read memory it reserved (released once it is decoded).
type FetchedFile = (FileJob, Payload, Option<ReadReservation>);

/// Fetch columns `cols` of the IPC segment `key` (of `size` bytes) as byte ranges: its head,
/// then the columns' spans. Segments this cannot read from ranges are fetched whole.
async fn fetch_ranges(
    storage: &dyn Storage,
    key: &str,
    cols: &[usize],
    size: u64,
) -> Result<Payload> {
    let mut want = partial::HEAD_BYTES.min(size);
    loop {
        let head_range = 0..want;
        let Some(head) = storage
            .get_ranges(key, std::slice::from_ref(&head_range))
            .await?
        else {
            return Ok(Payload::Whole(None));
        };
        match partial::parse_head(key, &head[0])? {
            partial::Head::Layout(layout) => {
                let spans = layout.spans(key, cols)?;
                let pieces = storage
                    .get_ranges(key, &spans)
                    .await?
                    .ok_or_else(|| QdbError::corrupt(key, "segment is missing"))?;
                return Ok(Payload::Ranges(layout, pieces));
            }
            partial::Head::NeedMore(n) if want < size => want = n.min(size),
            partial::Head::NeedMore(_) | partial::Head::Unsupported => {
                return Ok(Payload::Whole(storage.get(key).await?));
            }
        }
    }
}

/// Bytes assumed per value of a variable-width column when nothing better is known.
const ASSUMED_VALUE_BYTES: usize = 32;

/// Estimated bytes per value of a column of type `dt` once decoded.
fn value_width(dt: &DataType) -> usize {
    match dt {
        DataType::Null => 0,
        DataType::Boolean => 1,
        DataType::Utf8 | DataType::Binary => 4 + ASSUMED_VALUE_BYTES,
        DataType::LargeUtf8 | DataType::LargeBinary => 8 + ASSUMED_VALUE_BYTES,
        DataType::Utf8View | DataType::BinaryView => 16 + ASSUMED_VALUE_BYTES,
        DataType::FixedSizeBinary(n) => usize::try_from(*n).unwrap_or(0),
        DataType::Dictionary(key, _) => value_width(key),
        dt => dt.primitive_width().unwrap_or(ASSUMED_VALUE_BYTES),
    }
}

/// Estimated bytes per row of the schema positions `fields` once decoded.
fn row_width(schema: &Schema, fields: impl IntoIterator<Item = usize>) -> usize {
    fields
        .into_iter()
        .map(|f| value_width(schema.fields()[f].data_type()))
        .sum::<usize>()
        .max(1)
}

/// `(slice, group, window)`: one row slice's use of a file.
type FileUse = (usize, usize, Option<(usize, usize)>);

type Decoded = (usize, usize, Vec<usize>, RecordBatch);

/// How [`decode_file`] treats columns that view the fetched bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Views {
    /// Copy them out: the bytes pin storage (an LMDB transaction).
    Copy,
    /// Keep them, and return the bytes' address range so the caller can copy later.
    Keep,
    /// Copy them out only when they use a small part of the bytes (a projection or a small
    /// window), so the rest of the fetched object is freed rather than kept alive.
    Trim,
}

/// Decode one file for all its uses, handling views of the fetched bytes as `views` says.
async fn decode_file(
    item: Result<FetchedFile>,
    views: Views,
) -> Result<(Vec<Decoded>, Option<std::ops::Range<usize>>)> {
    let (job, payload, reservation) = item?;
    let FileJob {
        key, cols, uses, ..
    } = job;
    // A few bytes of Parquet can decode to megabytes, so Parquet never decodes inline.
    let small = match &payload {
        Payload::Whole(Some(bytes)) => {
            !codec::is_parquet(bytes) && bytes.len() < INLINE_DECODE_BYTES
        }
        Payload::Whole(None) => true,
        Payload::Ranges(_, pieces) => {
            pieces.iter().map(bytes::Bytes::len).sum::<usize>() < INLINE_DECODE_BYTES
        }
    };
    let decode = move || -> Result<(Vec<Decoded>, Option<std::ops::Range<usize>>)> {
        let (batch, input) = match payload {
            Payload::Whole(bytes) => {
                let bytes = bytes.ok_or_else(|| QdbError::corrupt(&key, "segment is missing"))?;
                codec::decode_view(&key, bytes, Some(cols.clone()))?
            }
            Payload::Ranges(layout, pieces) => layout.decode(&key, &cols, pieces)?,
        };
        let mut parts = uses
            .into_iter()
            .map(|(slice, group, window)| {
                let part = codec::apply_window(&key, &batch, window)?;
                Ok((slice, group, cols.clone(), part))
            })
            .collect::<Result<Vec<_>>>()?;
        drop(batch);
        let copy = match views {
            Views::Copy => true,
            Views::Keep => false,
            Views::Trim => {
                let batches: Vec<RecordBatch> = parts.iter().map(|p| p.3.clone()).collect();
                codec::copy_pays(&batches, &input)
            }
        };
        if copy {
            for part in &mut parts {
                part.3 = codec::copy_aliased(part.3.clone(), &input)?;
            }
        }
        // The fetched bytes are now freed, or kept as (part of) the decoded result.
        drop(reservation);
        Ok((parts, (views == Views::Keep).then_some(input)))
    };
    if small {
        decode()
    } else {
        tokio::task::spawn_blocking(decode)
            .await
            .map_err(|e| QdbError::Storage(StorageError::Backend(e.to_string())))?
    }
}

/// Entries for rows `from..to` of one row slice (all its groups), as windows of the same
/// segment files. `ns` holds the slice's index values.
fn windows(slice: &[SegmentEntry], from: usize, to: usize, ns: &[i64]) -> Vec<SegmentEntry> {
    slice
        .iter()
        .map(|s| SegmentEntry {
            key: s.key.clone(),
            row_start: 0,
            row_end: (to - from) as u64,
            group: s.group,
            index_start: Some(ns[from]),
            index_end: Some(ns[to - 1]),
            encoding: s.encoding,
            offset: Some(s.offset.unwrap_or(0) + from as u64),
            size: s.size,
        })
        .collect()
}

/// The stored rows of an update before and after the range it replaces. Index order puts
/// the slices entirely outside the range first and last, so each side stays in row order.
#[derive(Default)]
struct UpdateSplit {
    before: UpdateSide,
    after: UpdateSide,
}

/// Stored rows on one side of an update: row slices kept (whole or as windows of the same
/// files) and small leftovers to rewrite with the new rows.
#[derive(Default)]
struct UpdateSide {
    kept: Vec<Vec<SegmentEntry>>,
    rows: Vec<RecordBatch>,
}

/// The index range `[start, end]` an update replaces: `date_range`, which must contain the
/// new rows, or else the span of the new rows (an empty range when there are none).
fn update_range(frame: &Frame, date_range: Option<(i64, i64)>) -> Result<(i64, i64)> {
    let mut data_min = None;
    let mut data_max = None;
    for batch in &frame.batches {
        let ns = frame::index_ns(batch.column(0).as_ref())?;
        data_min = data_min.or(ns.first().copied());
        data_max = ns.last().copied().or(data_max);
    }
    match (date_range, data_min, data_max) {
        (Some((s, e)), _, _) if s > e => {
            Err(QdbError::invalid("date_range start is after its end"))
        }
        (Some((s, e)), lo, hi) => {
            if lo.is_some_and(|lo| lo < s) || hi.is_some_and(|hi| hi > e) {
                return Err(QdbError::invalid(
                    "update data has index values outside date_range",
                ));
            }
            Ok((s, e))
        }
        (None, Some(lo), Some(hi)) => Ok((lo, hi)),
        (None, _, _) => Ok((i64::MAX, i64::MIN)),
    }
}

/// Concatenate row slices, assigning consecutive row numbers.
fn renumber(slices: impl Iterator<Item = Vec<SegmentEntry>>) -> Vec<SegmentEntry> {
    let mut row = 0;
    let mut out = Vec::new();
    for slice in slices {
        let Some(first) = slice.first() else { continue };
        let len = first.row_end - first.row_start;
        for mut s in slice {
            s.row_start = row;
            s.row_end = row + len;
            out.push(s);
        }
        row += len;
    }
    out
}

impl Library {
    pub(crate) fn new(storage: Arc<dyn Storage>, name: String, options: LibraryOptions) -> Self {
        let keys = LibraryKeys::new(&name);
        Self {
            storage,
            name,
            keys,
            options,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn options(&self) -> &LibraryOptions {
        &self.options
    }

    // ---------------------------------------------------------------- object helpers

    async fn get_json<T: for<'de> serde::Deserialize<'de>>(&self, key: &str) -> Result<Option<T>> {
        match self.storage.get(key).await? {
            Some(bytes) => Ok(Some(from_json(key, &bytes)?)),
            None => Ok(None),
        }
    }

    async fn version_numbers(&self, symbol: &str) -> Result<Vec<u64>> {
        let keys = self
            .storage
            .list(&self.keys.versions_prefix(symbol))
            .await?;
        let mut versions: Vec<u64> = keys
            .iter()
            .filter_map(|k| keys::version_from_key(k))
            .collect();
        versions.sort_unstable();
        Ok(versions)
    }

    async fn load_version(&self, symbol: &str, version: u64) -> Result<Option<VersionRecord>> {
        let key = self.keys.version(symbol, version);
        let record: Option<VersionRecord> = self.get_json(&key).await?;
        if let Some(r) = &record {
            check_format(&key, r.format_version)?;
        }
        Ok(record)
    }

    async fn load_versions(&self, symbol: &str, versions: &[u64]) -> Result<Vec<VersionRecord>> {
        let keys: Vec<String> = versions
            .iter()
            .map(|v| self.keys.version(symbol, *v))
            .collect();
        let values = self.storage.get_many(&keys).await?;
        let mut records = Vec::with_capacity(values.len());
        for (key, value) in keys.iter().zip(values) {
            if let Some(bytes) = value {
                let record: VersionRecord = from_json(key, &bytes)?;
                check_format(key, record.format_version)?;
                records.push(record);
            }
        }
        Ok(records)
    }

    async fn latest(&self, symbol: &str) -> Result<Option<VersionRecord>> {
        // Walk backwards in case the newest version was deleted after listing.
        for v in self.version_numbers(symbol).await?.into_iter().rev() {
            if let Some(record) = self.load_version(symbol, v).await? {
                return Ok(Some(record));
            }
        }
        Ok(None)
    }

    /// The version record `as_of` refers to.
    pub(crate) async fn resolve(&self, symbol: &str, as_of: &AsOf) -> Result<VersionRecord> {
        let not_found = || QdbError::VersionNotFound {
            symbol: symbol.to_string(),
            as_of: as_of.to_string(),
        };
        match as_of {
            AsOf::Latest => self
                .latest(symbol)
                .await?
                .ok_or_else(|| QdbError::SymbolNotFound(symbol.to_string())),
            AsOf::Version(v) => self.load_version(symbol, *v).await?.ok_or_else(not_found),
            AsOf::Snapshot(name) => {
                let snapshot = self.load_snapshot(name).await?;
                snapshot
                    .versions
                    .into_iter()
                    .find(|r| r.symbol == symbol)
                    .ok_or_else(not_found)
            }
            AsOf::Timestamp(ts) => {
                let versions = self.version_numbers(symbol).await?;
                let records = self.load_versions(symbol, &versions).await?;
                records
                    .into_iter()
                    .filter(|r| r.created_ns <= *ts)
                    .max_by_key(|r| r.version)
                    .ok_or_else(not_found)
            }
        }
    }

    /// A version's index object and its decoded schema.
    pub(crate) async fn load_index(&self, key: &str) -> Result<(IndexRecord, SchemaRef)> {
        let index: IndexRecord = self
            .get_json(key)
            .await?
            .ok_or_else(|| QdbError::corrupt(key, "index object is missing"))?;
        check_format(key, index.format_version)?;
        let schema = codec::decode_schema(key, &index.schema)?;
        Ok((index, schema))
    }

    async fn load_snapshot(&self, name: &str) -> Result<SnapshotRecord> {
        let key = self.keys.snapshot(name);
        let record: SnapshotRecord = self
            .get_json(&key)
            .await?
            .ok_or_else(|| QdbError::SnapshotNotFound(name.to_string()))?;
        check_format(&key, record.format_version)?;
        Ok(record)
    }

    async fn all_snapshots(&self) -> Result<Vec<SnapshotRecord>> {
        let keys = self.storage.list(&self.keys.snapshots_prefix()).await?;
        let values = self.storage.get_many(&keys).await?;
        let mut records = Vec::with_capacity(values.len());
        for (key, value) in keys.iter().zip(values) {
            if let Some(bytes) = value {
                let record: SnapshotRecord = from_json(key, &bytes)?;
                check_format(key, record.format_version)?;
                records.push(record);
            }
        }
        Ok(records)
    }

    // ---------------------------------------------------------------- write path

    /// Encode and upload `frame` as segments starting at absolute row `row_offset`.
    async fn write_segments(
        &self,
        symbol: &str,
        frame: &Frame,
        groups: &[Vec<usize>],
        row_offset: u64,
    ) -> Result<WrittenSegments> {
        let fields: Vec<FieldRef> = frame.schema.fields().iter().cloned().collect();
        let schema = frame::bare_schema(fields.clone());
        let batches = frame
            .batches
            .iter()
            .map(|b| frame::with_schema(b, &schema))
            .collect::<Result<Vec<_>>>()?;
        let chunks = frame::row_chunks(&schema, &batches, self.options.rows_per_segment)?;

        let mut jobs = Vec::new();
        let mut row = row_offset;
        for chunk in chunks {
            let rows = chunk.num_rows() as u64;
            let (index_start, index_end) = if frame.has_index {
                let ns = frame::index_ns(chunk.column(0).as_ref())?;
                (ns.first().copied(), ns.last().copied())
            } else {
                (None, None)
            };
            for (group, positions) in groups.iter().enumerate() {
                let mut cols: Vec<usize> = Vec::with_capacity(positions.len() + 1);
                if frame.has_index {
                    cols.push(0);
                }
                cols.extend(positions);
                let mut segment_fields = Vec::with_capacity(cols.len());
                let mut arrays = Vec::with_capacity(cols.len());
                for &i in &cols {
                    let (field, array) = frame::physical(&fields[i], chunk.column(i))?;
                    segment_fields.push(field);
                    arrays.push(array);
                }
                let batch = RecordBatch::try_new_with_options(
                    frame::bare_schema(segment_fields),
                    arrays,
                    &RecordBatchOptions::new().with_row_count(Some(chunk.num_rows())),
                )?;
                let entry = SegmentEntry {
                    key: self.keys.new_data(symbol),
                    row_start: row,
                    row_end: row + rows,
                    group,
                    index_start,
                    index_end,
                    offset: None,
                    encoding: SegmentEncoding::Ipc,
                    size: None,
                };
                jobs.push((entry, batch));
            }
            row += rows;
        }

        let compression = self.options.compression;
        let storage = self.storage.clone();
        let batched = storage.prefers_batched_writes();
        let mut encoded = futures::stream::iter(jobs)
            .map(|(entry, batch)| {
                let storage = storage.clone();
                tokio::spawn(async move {
                    let (bytes, encoding) = codec::encode_segment(&batch, compression)?;
                    let entry = SegmentEntry {
                        encoding,
                        size: Some(bytes.len() as u64),
                        ..entry
                    };
                    if batched {
                        return Ok::<_, QdbError>((entry, Some(bytes)));
                    }
                    // A fresh random key: nothing to guard, and a plain write may be
                    // retried freely.
                    storage.put(&entry.key, bytes, PutMode::Overwrite).await?;
                    Ok((entry, None))
                })
            })
            .buffered(IO_CONCURRENCY);
        // Local transactional stores: segments are written in batches of ~32 MB.
        let mut written = Vec::new();
        let mut pending: Vec<(String, bytes::Bytes, PutMode)> = Vec::new();
        let mut pending_bytes = 0;
        while let Some(joined) = encoded.next().await {
            let (entry, bytes) =
                joined.map_err(|e| QdbError::Storage(StorageError::Backend(e.to_string())))??;
            if let Some(bytes) = bytes {
                pending_bytes += bytes.len();
                pending.push((entry.key.clone(), bytes, PutMode::Overwrite));
                if pending_bytes >= BATCH_WRITE_BYTES {
                    self.storage.put_many(std::mem::take(&mut pending)).await?;
                    pending_bytes = 0;
                }
            }
            written.push(entry);
        }
        Ok(WrittenSegments {
            segments: written,
            unflushed: pending,
        })
    }

    /// Write the index of a new version and commit it. `new_keys` are the objects written
    /// for it (the segments not shared with earlier versions), removed if no version is
    /// created. They are kept once the version record is written, whatever fails afterwards:
    /// deleting them would leave a version that cannot be read.
    async fn commit_segments(
        &self,
        symbol: &str,
        mut draft: Draft<'_>,
        mut new_keys: Vec<String>,
        unflushed: Vec<(String, bytes::Bytes, PutMode)>,
    ) -> Result<VersionRecord> {
        let index = self.put_index(symbol, &mut draft, unflushed).await?;
        new_keys.push(index.key.clone());
        let make = self.version_template(
            symbol,
            &index.key,
            draft.num_rows,
            draft.index_column,
            draft.metadata,
            draft.normalization,
        );
        let record = match self.commit(symbol, draft.base, Some(&index), make).await {
            Ok(record) => record,
            Err(CommitError { error, committed }) => {
                if !committed {
                    let _ = self.storage.delete_many(&new_keys).await;
                }
                return Err(error);
            }
        };
        if draft.prune_previous_versions {
            self.prune_previous_versions(symbol).await?;
        }
        Ok(record)
    }

    /// Serialize the index object of `draft` (taking its segments and column groups). It is
    /// written immediately on stores without batched writes, otherwise together with the
    /// version record in [`Library::commit`].
    async fn put_index(
        &self,
        symbol: &str,
        draft: &mut Draft<'_>,
        unflushed: Vec<(String, bytes::Bytes, PutMode)>,
    ) -> Result<PendingIndex> {
        let segments = std::mem::take(&mut draft.segments);
        let windowed = segments.iter().any(|s| s.offset.is_some());
        let parquet = segments
            .iter()
            .any(|s| s.encoding == SegmentEncoding::Parquet);
        let record = IndexRecord {
            format_version: if parquet {
                PARQUET_INDEX_FORMAT_VERSION
            } else if windowed {
                WINDOWED_INDEX_FORMAT_VERSION
            } else {
                BASE_FORMAT_VERSION
            },
            schema: codec::encode_schema(draft.schema)?,
            index_column: draft.index_column.clone(),
            num_rows: draft.num_rows,
            column_groups: std::mem::take(&mut draft.column_groups),
            segments,
        };
        let pending = PendingIndex {
            key: self.keys.new_index(symbol),
            bytes: to_json(&record),
            unflushed,
        };
        if !self.storage.prefers_batched_writes() {
            self.storage
                .put(&pending.key, pending.bytes.clone(), PutMode::Overwrite)
                .await?;
        }
        Ok(pending)
    }

    /// Atomically create the next version. `make` receives the version number. On stores
    /// with batched writes the index, version record and symbol entry go in one transaction.
    ///
    /// The version record is the commit point. It is created with
    /// [`PutMode::CreateIdempotent`]: the record names this writer's own index object (or
    /// carries its timestamp), so no other writer can produce the same bytes, and finding
    /// them in place means an earlier attempt of this very write went through.
    async fn commit(
        &self,
        symbol: &str,
        base: Base,
        index: Option<&PendingIndex>,
        make: impl Fn(u64) -> VersionRecord,
    ) -> Result<VersionRecord, CommitError> {
        let batched = self.storage.prefers_batched_writes();
        let symbol_entry = || {
            (
                self.keys.symbol(symbol),
                bytes::Bytes::from(symbol.to_string()),
                PutMode::Overwrite,
            )
        };
        for _ in 0..MAX_COMMIT_ATTEMPTS {
            let next = match base {
                Base::Any => self
                    .version_numbers(symbol)
                    .await?
                    .last()
                    .map_or(0, |v| v + 1),
                Base::Exactly(prev) => prev.map_or(0, |v| v + 1),
            };
            let record = make(next);
            let key = self.keys.version(symbol, next);
            let attempt = if batched {
                let mut items = Vec::new();
                if let Some(index) = index {
                    items.extend(index.unflushed.iter().cloned());
                    items.push((index.key.clone(), index.bytes.clone(), PutMode::Overwrite));
                }
                items.push((key, to_json(&record), PutMode::CreateIdempotent));
                items.push(symbol_entry());
                self.storage.put_many(items).await
            } else {
                self.storage
                    .put(&key, to_json(&record), PutMode::CreateIdempotent)
                    .await
            };
            match attempt {
                Ok(()) => {
                    if !batched {
                        let (k, v, mode) = symbol_entry();
                        self.storage
                            .put(&k, v, mode)
                            .await
                            .map_err(|e| CommitError {
                                error: e.into(),
                                committed: true,
                            })?;
                    }
                    return Ok(record);
                }
                // Index keys are fresh UUIDs, so a conflict is always the version record.
                Err(StorageError::AlreadyExists(_)) if matches!(base, Base::Any) => continue,
                Err(StorageError::AlreadyExists(_)) => {
                    return Err(QdbError::ConcurrentModification(format!(
                        "symbol '{symbol}' was modified while version {next} was being written"
                    ))
                    .into());
                }
                Err(e) => return Err(QdbError::from(e).into()),
            }
        }
        Err(QdbError::ConcurrentModification(format!(
            "could not allocate a version for '{symbol}' after {MAX_COMMIT_ATTEMPTS} attempts"
        ))
        .into())
    }

    fn version_template(
        &self,
        symbol: &str,
        index_key: &str,
        num_rows: u64,
        index_column: Option<String>,
        metadata: Option<Vec<u8>>,
        normalization: Option<String>,
    ) -> impl Fn(u64) -> VersionRecord {
        let symbol = symbol.to_string();
        let index_key = index_key.to_string();
        move |version| VersionRecord {
            format_version: BASE_FORMAT_VERSION,
            symbol: symbol.clone(),
            version,
            created_ns: now_ns(),
            index_key: index_key.clone(),
            num_rows,
            index_column: index_column.clone(),
            metadata: metadata.clone(),
            normalization: normalization.clone(),
        }
    }

    /// Write `data` as a new version, replacing the previous contents.
    pub async fn write(
        &self,
        symbol: &str,
        data: InputTable,
        options: WriteOptions,
    ) -> Result<VersionRecord> {
        keys::validate_name("symbol", symbol)?;
        let frame = frame::normalize(data, options.index_column.as_deref())?;
        let groups = frame::column_groups(
            frame.schema.fields().len(),
            frame.has_index,
            self.options.columns_per_segment,
        );
        let written = self.write_segments(symbol, &frame, &groups, 0).await?;
        let new_keys = written.keys();
        let draft = Draft {
            base: Base::Any,
            schema: &frame.schema,
            index_column: options.index_column,
            num_rows: frame.num_rows as u64,
            column_groups: groups,
            segments: written.segments,
            metadata: options.metadata,
            normalization: options.normalization,
            prune_previous_versions: options.prune_previous_versions,
        };
        self.commit_segments(symbol, draft, new_keys, written.unflushed)
            .await
    }

    /// Add rows to the end of a symbol, creating it if needed.
    pub async fn append(
        &self,
        symbol: &str,
        data: InputTable,
        options: WriteOptions,
    ) -> Result<VersionRecord> {
        keys::validate_name("symbol", symbol)?;
        let Some(prev) = self.latest(symbol).await? else {
            return self.write(symbol, data, options).await;
        };
        let (index, schema) = self.load_index(&prev.index_key).await?;
        let index_column = options.index_column.clone().or(prev.index_column.clone());
        if index_column != prev.index_column {
            return Err(QdbError::SchemaMismatch(format!(
                "symbol '{symbol}' has index column {:?}, got {:?}",
                prev.index_column, index_column
            )));
        }
        let frame = frame::normalize(data, index_column.as_deref())?;
        let (schema, frame) = frame::reconcile(&schema, frame)?;
        if frame.has_index {
            let stored_end = index.segments.last().and_then(|s| s.index_end);
            let new_start = match frame.batches.first() {
                Some(b) => frame::index_ns(b.column(0).as_ref())?.first().copied(),
                None => None,
            };
            if let (Some(end), Some(start)) = (stored_end, new_start)
                && start < end
            {
                return Err(QdbError::UnsortedIndex(format!(
                    "appended data starts at {start}ns, before the stored data ends ({end}ns)"
                )));
            }
        }
        let written = self
            .write_segments(symbol, &frame, &index.column_groups, index.num_rows)
            .await?;
        let new_keys = written.keys();
        let mut segments = index.segments;
        segments.extend(written.segments);
        let draft = Draft {
            base: Base::Exactly(Some(prev.version)),
            schema: &schema,
            index_column,
            num_rows: index.num_rows + frame.num_rows as u64,
            column_groups: index.column_groups,
            segments,
            metadata: options.metadata,
            normalization: prev.normalization.or(options.normalization),
            prune_previous_versions: options.prune_previous_versions,
        };
        self.commit_segments(symbol, draft, new_keys, written.unflushed)
            .await
    }

    /// Replace the rows of a timeseries symbol within a date range with `data`.
    pub async fn update(
        &self,
        symbol: &str,
        data: InputTable,
        options: UpdateOptions,
    ) -> Result<VersionRecord> {
        keys::validate_name("symbol", symbol)?;
        match self.latest(symbol).await? {
            Some(prev) => self.update_existing(symbol, prev, data, options).await,
            None if options.upsert => {
                let index_column = options.index_column.clone().ok_or_else(|| {
                    QdbError::invalid("update with upsert on a new symbol needs index_column")
                })?;
                self.write(
                    symbol,
                    data,
                    WriteOptions {
                        index_column: Some(index_column),
                        metadata: options.metadata,
                        normalization: options.normalization,
                        prune_previous_versions: false,
                    },
                )
                .await
            }
            None => Err(QdbError::SymbolNotFound(symbol.to_string())),
        }
    }

    async fn update_existing(
        &self,
        symbol: &str,
        prev: VersionRecord,
        data: InputTable,
        options: UpdateOptions,
    ) -> Result<VersionRecord> {
        let Some(index_column) = prev.index_column.clone() else {
            return Err(QdbError::invalid(format!(
                "update requires a timeseries index, but '{symbol}' has none"
            )));
        };
        if options
            .index_column
            .as_ref()
            .is_some_and(|c| *c != index_column)
        {
            return Err(QdbError::SchemaMismatch(format!(
                "symbol '{symbol}' is indexed by '{index_column}'"
            )));
        }
        let (index, schema) = self.load_index(&prev.index_key).await?;
        let frame = frame::normalize(data, Some(&index_column))?;
        let (schema, frame) = frame::reconcile(&schema, frame)?;
        let range = update_range(&frame, options.date_range)?;

        // Untouched rows are kept in place; only the new rows (and small leftovers of the
        // stored ones) are written.
        let bare = frame::bare_schema(schema.fields().iter().cloned());
        let split = self.split_for_update(&index, &schema, &bare, range).await?;
        let mut middle = split.before.rows;
        for batch in &frame.batches {
            middle.push(frame::with_schema(batch, &bare)?);
        }
        middle.extend(split.after.rows);
        let data = Frame {
            num_rows: middle.iter().map(RecordBatch::num_rows).sum(),
            batches: middle,
            schema: bare,
            has_index: true,
        };
        let written = self
            .write_segments(symbol, &data, &index.column_groups, 0)
            .await?;
        let new_keys = written.keys();
        let data_slices = written
            .segments
            .chunk_by(|a, b| a.row_start == b.row_start)
            .map(<[SegmentEntry]>::to_vec);
        let segments = renumber(
            split
                .before
                .kept
                .into_iter()
                .chain(data_slices)
                .chain(split.after.kept),
        );
        let draft = Draft {
            base: Base::Exactly(Some(prev.version)),
            schema: &schema,
            index_column: Some(index_column),
            num_rows: segments.last().map_or(0, |s| s.row_end),
            column_groups: index.column_groups,
            segments,
            metadata: options.metadata,
            normalization: prev.normalization.or(options.normalization),
            prune_previous_versions: options.prune_previous_versions,
        };
        self.commit_segments(symbol, draft, new_keys, written.unflushed)
            .await
    }

    /// Split the stored row slices around the index range `[start, end]` an update replaces.
    /// Slices entirely outside it are kept. Overlapping slices keep their untouched rows as
    /// windows of the same segment files (only the index column is read to find them), except
    /// leftovers smaller than an eighth of a segment, which are read (with schema `bare`) to
    /// be rewritten with the new rows: that bounds fragmentation from repeated small updates.
    async fn split_for_update(
        &self,
        index: &IndexRecord,
        schema: &SchemaRef,
        bare: &SchemaRef,
        (start, end): (i64, i64),
    ) -> Result<UpdateSplit> {
        let small_window = (self.options.rows_per_segment / 8).max(1);
        let all_fields: Vec<usize> = (0..schema.fields().len()).collect();
        let mut split = UpdateSplit::default();
        for slice in row_slices(index) {
            let first = &slice[0];
            if first.index_end.is_some_and(|hi| hi < start) {
                split.before.kept.push(slice.to_vec());
                continue;
            }
            if first.index_start.is_some_and(|lo| lo > end) {
                split.after.kept.push(slice.to_vec());
                continue;
            }
            let idx = self.fetch_slice(index, schema, slice, &[0]).await?;
            let ns = frame::index_ns(idx.column(0).as_ref())?;
            let small = |from: usize, to: usize| from < to && to - from < small_window;
            let parts = [
                (0, ns.partition_point(|v| *v < start), &mut split.before),
                (
                    ns.partition_point(|v| *v <= end),
                    ns.len(),
                    &mut split.after,
                ),
            ];
            let full = if parts.iter().any(|(from, to, _)| small(*from, *to)) {
                let batch = self.fetch_slice(index, schema, slice, &all_fields).await?;
                Some(frame::with_schema(&batch, bare)?)
            } else {
                None
            };
            for (from, to, side) in parts {
                if from == to {
                    continue;
                }
                match &full {
                    Some(batch) if small(from, to) => side.rows.push(batch.slice(from, to - from)),
                    _ => side.kept.push(windows(slice, from, to, &ns)),
                }
            }
        }
        Ok(split)
    }

    /// Create a new version with the same data and new metadata.
    pub async fn write_metadata(
        &self,
        symbol: &str,
        metadata: Option<Vec<u8>>,
    ) -> Result<VersionRecord> {
        let prev = self
            .latest(symbol)
            .await?
            .ok_or_else(|| QdbError::SymbolNotFound(symbol.to_string()))?;
        let make = self.version_template(
            symbol,
            &prev.index_key,
            prev.num_rows,
            prev.index_column.clone(),
            metadata,
            prev.normalization.clone(),
        );
        self.commit(symbol, Base::Exactly(Some(prev.version)), None, make)
            .await
            .map_err(|e| e.error)
    }

    // ---------------------------------------------------------------- read path

    /// Fetch one row slice, returning the schema positions in `fields`, in that order.
    async fn fetch_slice(
        &self,
        index: &IndexRecord,
        schema: &SchemaRef,
        slice: &[SegmentEntry],
        fields: &[usize],
    ) -> Result<RecordBatch> {
        let (mut batches, _) = self
            .fetch_slices(index, schema, &[slice], fields, false)
            .await?;
        Ok(batches.pop().expect("one batch per slice"))
    }

    /// Fetch row slices, returning for each the schema positions in `fields`, in order.
    ///
    /// Segments are fetched in groups with one `get_many` each (one LMDB transaction) and
    /// decoded in parallel; small segments are decoded inline to avoid a thread hop.
    async fn fetch_slices(
        &self,
        index: &IndexRecord,
        schema: &SchemaRef,
        slices: &[&[SegmentEntry]],
        fields: &[usize],
        views: bool,
    ) -> Result<(Vec<RecordBatch>, Vec<std::ops::Range<usize>>)> {
        let range_reads = !self.storage.values_pin_storage() && self.storage.prefers_range_reads();
        let columns = ColumnPlan::new(index, schema, fields, range_reads)?;
        let files = file_jobs(slices, &columns)?;
        let decoded = self.fetch_files(files, views).await?;
        let mut ranges: Vec<std::ops::Range<usize>> =
            decoded.iter().filter_map(|(_, r)| r.clone()).collect();
        ranges.sort_by_key(|r| r.start);

        let mut arrays: HashMap<(usize, usize, usize), arrow_array::ArrayRef> = HashMap::new();
        for (slice, group, cols, batch) in decoded.into_iter().flat_map(|(parts, _)| parts) {
            for (k, col) in cols.into_iter().enumerate() {
                arrays.insert((slice, group, col), batch.column(k).clone());
            }
        }

        let out_fields: Vec<FieldRef> =
            fields.iter().map(|&f| schema.fields()[f].clone()).collect();
        let out_schema = frame::bare_schema(out_fields.clone());
        let batches = slices
            .iter()
            .enumerate()
            .map(|(i, slice)| {
                let rows = (slice[0].row_end - slice[0].row_start) as usize;
                let slice_arrays = columns
                    .located
                    .iter()
                    .zip(&out_fields)
                    .map(|(&(g, col), field)| {
                        let array = arrays.get(&(i, g, col)).cloned().ok_or_else(|| {
                            QdbError::corrupt(&slice[0].key, "decoded column missing")
                        })?;
                        // Older segments may hold a column as Null before its type was known.
                        if array.data_type() == field.data_type() {
                            Ok(array)
                        } else {
                            Ok(arrow_cast::cast(&array, field.data_type())?)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(RecordBatch::try_new_with_options(
                    out_schema.clone(),
                    slice_arrays,
                    &RecordBatchOptions::new().with_row_count(Some(rows)),
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((batches, ranges))
    }

    /// Fetch and decode `files`.
    ///
    /// LMDB: zero-copy batched fetches in one transaction each, one batch prefetched.
    /// Other stores: independent fetches, as many in flight as the store asks for.
    /// Fetches and decodes complete in any order (results are keyed by slice and group),
    /// so a slow request holds only its own slot: an ordered pipeline would stall every
    /// other slot behind it once they finished.
    async fn fetch_files(
        &self,
        files: Vec<FileJob>,
        views: bool,
    ) -> Result<Vec<(Vec<Decoded>, Option<std::ops::Range<usize>>)>> {
        let pinned = self.storage.values_pin_storage();
        let view_mode = match (pinned, views) {
            (true, false) => Views::Copy,
            (true, true) => Views::Keep,
            (false, _) => Views::Trim,
        };
        // View-mode results keep every fetched value pinned until the read returns. A second
        // transaction opened while one is held can wait behind a map resize, while that
        // resize waits for the held one, so view-mode reads fetch everything in a single
        // transaction.
        let (batch_size, in_flight) = if pinned && views {
            (files.len().max(1), 1)
        } else if pinned {
            (FETCH_BATCH, 2)
        } else {
            (1, self.storage.read_concurrency())
        };
        let decode_concurrency = std::thread::available_parallelism().map_or(4, |n| n.get() * 2);
        let mut batches: Vec<Vec<FileJob>> = Vec::new();
        for file in files {
            match batches.last_mut() {
                Some(b) if b.len() < batch_size => b.push(file),
                _ => batches.push(vec![file]),
            }
        }
        // Fetched objects count against the store's read memory budget until decoded. Values
        // that pin storage (LMDB) are views of a memory map, not fresh memory.
        let budget = if pinned {
            None
        } else {
            self.storage.read_budget().cloned()
        };
        let fetches = batches.into_iter().map(|batch| {
            let storage = self.storage.clone();
            let budget = budget.clone();
            async move {
                let mut reservation = match &budget {
                    Some(b) => Some(b.reserve(batch.iter().map(|j| j.estimate).sum()).await),
                    None => None,
                };
                let payloads = match batch.as_slice() {
                    [job] if job.ranged.is_some() => {
                        let size = job.ranged.unwrap_or_default();
                        vec![fetch_ranges(storage.as_ref(), &job.key, &job.cols, size).await?]
                    }
                    _ => {
                        let keys: Vec<String> = batch.iter().map(|j| j.key.clone()).collect();
                        let values = storage.get_many(&keys).await?;
                        values.into_iter().map(Payload::Whole).collect()
                    }
                };
                let files: Vec<FetchedFile> = batch
                    .into_iter()
                    .zip(payloads)
                    .map(|(job, payload)| (job, payload, reservation.take()))
                    .collect();
                Ok::<_, QdbError>(futures::stream::iter(
                    files.into_iter().map(Ok::<_, QdbError>),
                ))
            }
        });
        futures::stream::iter(fetches)
            .buffer_unordered(in_flight)
            .try_flatten()
            .map(move |item: Result<FetchedFile>| decode_file(item, view_mode))
            .buffer_unordered(decode_concurrency)
            .try_collect()
            .await
    }

    /// Resolve a read to its version, columns and the row slices it touches.
    pub(crate) async fn plan(&self, symbol: &str, options: &ReadOptions) -> Result<ReadPlan> {
        let version = self.resolve(symbol, &options.as_of).await?;
        let (index, schema) = self.load_index(&version.index_key).await?;
        self.make_plan(symbol, version, index, schema, options)
    }

    /// [`Self::plan`] for a version already resolved (`options.as_of` is ignored).
    pub(crate) fn make_plan(
        &self,
        symbol: &str,
        version: VersionRecord,
        index: IndexRecord,
        schema: SchemaRef,
        options: &ReadOptions,
    ) -> Result<ReadPlan> {
        let has_index = index.index_column.is_some();

        let fields: Vec<usize> = match &options.columns {
            None => (0..schema.fields().len()).collect(),
            Some(columns) => {
                let mut fields = if has_index { vec![0] } else { vec![] };
                for name in columns {
                    let pos = schema.index_of(name).map_err(|_| {
                        QdbError::invalid(format!("column '{name}' does not exist in '{symbol}'"))
                    })?;
                    if !fields.contains(&pos) {
                        fields.push(pos);
                    }
                }
                fields
            }
        };
        if options.date_range.is_some() && !has_index {
            return Err(QdbError::invalid(format!(
                "date_range requires a timeseries index, but '{symbol}' has none"
            )));
        }
        let rows = options
            .row_range
            .map_or((0, index.num_rows), |r| r.resolve(index.num_rows));
        let (date_lo, date_hi) = options.date_range.unwrap_or((i64::MIN, i64::MAX));

        let mut slices = Vec::new();
        let mut at = 0;
        for slice in row_slices(&index) {
            let s = &slice[0];
            if s.row_end > rows.0
                && s.row_start < rows.1
                && s.index_end.is_none_or(|e| e >= date_lo)
                && s.index_start.is_none_or(|b| b <= date_hi)
            {
                slices.push(at..at + slice.len());
            }
            at += slice.len();
        }
        let out_schema = Arc::new(Schema::new_with_metadata(
            fields
                .iter()
                .map(|&f| schema.fields()[f].clone())
                .collect::<Vec<_>>(),
            schema.metadata().clone(),
        ));
        Ok(ReadPlan {
            version,
            index,
            stored: schema,
            schema: out_schema,
            fields,
            slices,
            rows,
            date_range: options.date_range,
        })
    }

    /// Fetch the planned row slices `which` (positions in the plan's selection), trimmed to
    /// the planned rows and dates.
    pub(crate) async fn fetch_planned(
        &self,
        plan: &ReadPlan,
        which: std::ops::Range<usize>,
        views: bool,
    ) -> Result<Fetched> {
        let selected: Vec<&[SegmentEntry]> = which.clone().map(|i| plan.slice(i)).collect();
        let (batches, view_ranges) = self
            .fetch_slices(&plan.index, &plan.stored, &selected, &plan.fields, views)
            .await?;
        let mut out = Vec::with_capacity(batches.len());
        let mut first_row = None;
        for (i, batch) in which.zip(batches) {
            let (batch, row) = plan.trim(i, batch)?;
            if batch.num_rows() > 0 {
                first_row.get_or_insert(row);
                out.push(batch);
            }
        }
        Ok(Fetched {
            batches: out,
            first_row,
            view_ranges,
        })
    }

    /// Read a symbol: the selected rows and columns of one version, fetched in parallel.
    pub async fn read(&self, symbol: &str, options: ReadOptions) -> Result<ReadResult> {
        let plan = self.plan(symbol, &options).await?;
        let fetched = self
            .fetch_planned(&plan, 0..plan.slices.len(), options.allow_views)
            .await?;
        Ok(ReadResult {
            first_row: fetched.first_row.unwrap_or(plan.rows.0),
            version: plan.version,
            schema: plan.schema,
            batches: fetched.batches,
            view_ranges: fetched.view_ranges,
        })
    }

    /// Stream a read one row slice at a time, prefetching the next few. Takes the same
    /// options as [`Library::read`]; `allow_views` is ignored (batches are always owned).
    pub async fn scan(&self, symbol: &str, options: ReadOptions) -> Result<Scan> {
        let plan = self.plan(symbol, &options).await?;
        Ok(Scan::new(self.clone(), plan, self.scan_chunk()))
    }

    /// Row slices per [`Library::scan`] chunk: enough that a chunk and its prefetched
    /// successor keep a good share of the store's read concurrency busy, while holding few
    /// slices in memory on local stores. A scan holds two chunks of decoded slices at once.
    fn scan_chunk(&self) -> usize {
        SCAN_CHUNK.max(self.storage.read_concurrency() / 4)
    }

    pub async fn read_metadata(&self, symbol: &str, as_of: &AsOf) -> Result<VersionRecord> {
        self.resolve(symbol, as_of).await
    }

    pub async fn get_description(&self, symbol: &str, as_of: &AsOf) -> Result<Description> {
        let version = self.resolve(symbol, as_of).await?;
        let (index, schema) = self.load_index(&version.index_key).await?;
        let slices = row_slices(&index);
        Ok(Description {
            num_rows: index.num_rows,
            num_row_slices: slices.len(),
            num_column_groups: index.column_groups.len(),
            index_start: index.segments.first().and_then(|s| s.index_start),
            index_end: index.segments.last().and_then(|s| s.index_end),
            schema,
            version,
        })
    }

    // ---------------------------------------------------------------- listing

    pub async fn list_symbols(&self) -> Result<Vec<String>> {
        let keys = self.storage.list(&self.keys.symbols_prefix()).await?;
        let mut symbols: Vec<String> = keys.iter().filter_map(|k| keys::name_from_key(k)).collect();
        symbols.sort();
        Ok(symbols)
    }

    pub async fn has_symbol(&self, symbol: &str) -> Result<bool> {
        Ok(!self.version_numbers(symbol).await?.is_empty())
    }

    /// Live versions, newest first, for one symbol or all of them.
    pub async fn list_versions(&self, symbol: Option<&str>) -> Result<Vec<VersionListing>> {
        let symbols = match symbol {
            Some(s) => vec![s.to_string()],
            None => self.list_symbols().await?,
        };
        let snapshots = self.all_snapshots().await?;
        let mut out = Vec::new();
        for symbol in symbols {
            let numbers = self.version_numbers(&symbol).await?;
            for record in self
                .load_versions(&symbol, &numbers)
                .await?
                .into_iter()
                .rev()
            {
                let in_snapshots = snapshots
                    .iter()
                    .filter(|s| {
                        s.versions
                            .iter()
                            .any(|v| v.symbol == symbol && v.version == record.version)
                    })
                    .map(|s| s.name.clone())
                    .collect();
                out.push(VersionListing {
                    symbol: symbol.clone(),
                    version: record.version,
                    created_ns: record.created_ns,
                    snapshots: in_snapshots,
                });
            }
        }
        Ok(out)
    }

    // ---------------------------------------------------------------- deletion

    /// Every object key reachable from these versions.
    async fn reachable(&self, records: &[VersionRecord]) -> Result<HashSet<String>> {
        let index_keys: HashSet<&str> = records.iter().map(|r| r.index_key.as_str()).collect();
        let mut out = HashSet::new();
        for key in index_keys {
            match self.load_index(key).await {
                Ok((index, _)) => {
                    out.insert(key.to_string());
                    out.extend(index.segments.into_iter().map(|s| s.key));
                }
                Err(QdbError::Corrupt { .. }) => {
                    out.insert(key.to_string());
                }
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// Delete version records and any data no longer reachable from live versions or snapshots.
    async fn remove_versions(&self, symbol: &str, removed: Vec<VersionRecord>) -> Result<()> {
        if removed.is_empty() {
            return Ok(());
        }
        let removed_numbers: HashSet<u64> = removed.iter().map(|r| r.version).collect();
        let remaining_numbers: Vec<u64> = self
            .version_numbers(symbol)
            .await?
            .into_iter()
            .filter(|v| !removed_numbers.contains(v))
            .collect();
        let mut retained = self.load_versions(symbol, &remaining_numbers).await?;
        for snapshot in self.all_snapshots().await? {
            retained.extend(snapshot.versions.into_iter().filter(|v| v.symbol == symbol));
        }
        // Work out the garbage before deleting anything: if a retained index cannot be read
        // (for example one written by a newer QDB), nothing is removed.
        let garbage = self.unreachable(&removed, &retained).await?;
        let version_keys: Vec<String> = removed
            .iter()
            .map(|r| self.keys.version(symbol, r.version))
            .collect();
        self.storage.delete_many(&version_keys).await?;
        if self.version_numbers(symbol).await?.is_empty() {
            self.storage.delete(&self.keys.symbol(symbol)).await?;
        }
        self.storage.delete_many(&garbage).await?;
        Ok(())
    }

    /// Keys reachable from `removed` but not from `retained`, sorted.
    async fn unreachable(
        &self,
        removed: &[VersionRecord],
        retained: &[VersionRecord],
    ) -> Result<Vec<String>> {
        let keep = self.reachable(retained).await?;
        let mut garbage: Vec<String> = self
            .reachable(removed)
            .await?
            .into_iter()
            .filter(|k| !keep.contains(k))
            .collect();
        garbage.sort();
        Ok(garbage)
    }

    /// Delete a symbol (all live versions). Versions captured in snapshots stay readable
    /// through those snapshots.
    pub async fn delete(&self, symbol: &str) -> Result<()> {
        let numbers = self.version_numbers(symbol).await?;
        if numbers.is_empty() {
            return Err(QdbError::SymbolNotFound(symbol.to_string()));
        }
        self.storage.delete(&self.keys.symbol(symbol)).await?;
        let records = self.load_versions(symbol, &numbers).await?;
        self.remove_versions(symbol, records).await
    }

    pub async fn delete_versions(&self, symbol: &str, versions: &[u64]) -> Result<()> {
        let mut records = Vec::with_capacity(versions.len());
        for &v in versions {
            records.push(self.load_version(symbol, v).await?.ok_or_else(|| {
                QdbError::VersionNotFound {
                    symbol: symbol.to_string(),
                    as_of: AsOf::Version(v).to_string(),
                }
            })?);
        }
        self.remove_versions(symbol, records).await
    }

    /// Delete every version except the latest.
    pub async fn prune_previous_versions(&self, symbol: &str) -> Result<()> {
        let numbers = self.version_numbers(symbol).await?;
        let Some((_, older)) = numbers.split_last() else {
            return Err(QdbError::SymbolNotFound(symbol.to_string()));
        };
        let records = self.load_versions(symbol, older).await?;
        self.remove_versions(symbol, records).await
    }

    // ---------------------------------------------------------------- snapshots

    pub async fn snapshot(&self, name: &str, options: SnapshotOptions) -> Result<()> {
        keys::validate_name("snapshot", name)?;
        let mut symbols = match options.symbols {
            Some(s) => s,
            None => self.list_symbols().await?,
        };
        symbols.retain(|s| !options.skip_symbols.contains(s));
        let mut versions = Vec::with_capacity(symbols.len());
        for symbol in &symbols {
            let record = match options.versions.get(symbol) {
                Some(&v) => Some(self.resolve(symbol, &AsOf::Version(v)).await?),
                None => self.latest(symbol).await?,
            };
            match record {
                Some(r) => versions.push(r),
                None if options.versions.contains_key(symbol) => {
                    return Err(QdbError::SymbolNotFound(symbol.clone()));
                }
                None => {}
            }
        }
        let record = SnapshotRecord {
            format_version: BASE_FORMAT_VERSION,
            name: name.to_string(),
            created_ns: now_ns(),
            metadata: options.metadata,
            versions,
        };
        match self
            .storage
            .put(
                &self.keys.snapshot(name),
                to_json(&record),
                // The record carries its creation time, so identical bytes in place are
                // this write's own earlier attempt.
                PutMode::CreateIdempotent,
            )
            .await
        {
            Ok(()) => Ok(()),
            Err(StorageError::AlreadyExists(_)) => Err(QdbError::SnapshotExists(name.to_string())),
            Err(e) => Err(e.into()),
        }
    }

    pub async fn list_snapshots(&self) -> Result<Vec<SnapshotInfo>> {
        let mut out: Vec<SnapshotInfo> = self
            .all_snapshots()
            .await?
            .into_iter()
            .map(|s| SnapshotInfo {
                symbols: s
                    .versions
                    .iter()
                    .map(|v| (v.symbol.clone(), v.version))
                    .collect(),
                name: s.name,
                created_ns: s.created_ns,
                metadata: s.metadata,
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    pub async fn delete_snapshot(&self, name: &str) -> Result<()> {
        let snapshot = self.load_snapshot(name).await?;
        let others: Vec<SnapshotRecord> = self
            .all_snapshots()
            .await?
            .into_iter()
            .filter(|s| s.name != name)
            .collect();
        let symbols: HashSet<&str> = snapshot
            .versions
            .iter()
            .map(|v| v.symbol.as_str())
            .collect();
        // Work out the garbage first so a failure leaves the snapshot in place.
        let mut garbage = Vec::new();
        for symbol in symbols {
            let removed: Vec<VersionRecord> = snapshot
                .versions
                .iter()
                .filter(|v| v.symbol == symbol)
                .cloned()
                .collect();
            let numbers = self.version_numbers(symbol).await?;
            let mut retained = self.load_versions(symbol, &numbers).await?;
            for other in &others {
                retained.extend(
                    other
                        .versions
                        .iter()
                        .filter(|v| v.symbol == symbol)
                        .cloned(),
                );
            }
            garbage.extend(self.unreachable(&removed, &retained).await?);
        }
        self.storage.delete(&self.keys.snapshot(name)).await?;
        self.storage.delete_many(&garbage).await?;
        Ok(())
    }
}
