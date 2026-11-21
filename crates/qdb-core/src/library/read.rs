use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use futures::{StreamExt, TryStreamExt};
use qdb_storage::{ReadReservation, Storage, StorageError};

use crate::codec;
use crate::error::{QdbError, Result};
use crate::frame;
use crate::model::{IndexRecord, SegmentEncoding, SegmentEntry, VersionRecord};
use crate::partial;

use super::{AsOf, Description, Library, ReadOptions, ReadResult, join_error, row_slices};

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
/// Share of the read memory budget one scan chunk may hold (see [`Scan`]).
const CHUNK_SHARE: usize = 4;
/// Bytes assumed per value of a variable-width column when nothing better is known.
const ASSUMED_VALUE_BYTES: usize = 32;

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

impl Library {
    /// Fetch one row slice, returning the schema positions in `fields`, in that order.
    pub(super) async fn fetch_slice(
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
}
