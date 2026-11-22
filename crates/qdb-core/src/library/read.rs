use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use futures::{StreamExt, TryStreamExt};
use qdb_storage::{ReadReservation, Storage, StorageError};

use crate::codec;
use crate::columnar;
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

/// Evaluator for a filter pushed into per-segment decode.
pub(crate) type MaskEval = Arc<dyn Fn(&RecordBatch) -> Result<BooleanArray> + Send + Sync>;

/// A leading filter pushed into per-segment decode (single column group, no row/date trim).
#[derive(Clone)]
pub(crate) struct SliceFilter {
    /// Stored schema positions read by the filter.
    pub filter_fields: Vec<usize>,
    /// Stored schema positions that may stay dictionary-encoded while evaluating the filter.
    pub dict_fields: Vec<usize>,
    /// Evaluates the filter on a batch holding the filter columns, returning a keep mask.
    pub eval_mask: MaskEval,
}

/// A read resolved to a version and the row slices it touches, before any data is fetched.
pub(crate) struct ReadPlan {
    pub version: VersionRecord,
    pub index: IndexRecord,
    /// Full stored schema.
    stored: SchemaRef,
    /// Schema of the result: `fields` of `stored`, with its metadata.
    pub schema: SchemaRef,
    pub fields: Vec<usize>,
    /// Selected row slices, as ranges of `index.segments`.
    pub slices: Vec<std::ops::Range<usize>>,
    /// Requested rows `[start, end)`.
    pub rows: (u64, u64),
    date_range: Option<(i64, i64)>,
    /// Stored schema positions that may stay dictionary-encoded (`Dictionary(Int32, Utf8)`)
    /// when decoded from Parquet (used by group-by queries).
    pub dict_fields: Vec<usize>,
    /// Optional leading filter pushed into segment decode.
    pub slice_filter: Option<SliceFilter>,
}

impl ReadPlan {
    fn slice(&self, i: usize) -> &[SegmentEntry] {
        &self.index.segments[self.slices[i].clone()]
    }

    /// Cut fetched slice `i` down to the requested rows and dates. Returns the batch (with
    /// `schema`) and the absolute position of its first row.
    fn trim(&self, i: usize, batch: RecordBatch) -> Result<(RecordBatch, u64)> {
        let s = &self.slice(i)[0];
        if self.slice_filter.is_some() {
            let schema =
                if self.dict_fields.is_empty() || batch.schema().fields() == self.schema.fields() {
                    self.schema.clone()
                } else {
                    batch.schema()
                };
            return Ok((frame::with_schema(&batch, &schema)?, s.row_start));
        }
        let (row_lo, row_hi) = self.rows;
        let lo = row_lo.max(s.row_start) - s.row_start;
        let hi = row_hi.min(s.row_end) - s.row_start;
        let mut batch = batch.slice(lo as usize, (hi - lo) as usize);
        let mut first = s.row_start + lo;
        if let Some((date_lo, date_hi)) = self.date_range
            && batch.num_rows() > 0
        {
            let ns = frame::index_values(batch.column(0).as_ref())?;
            let a = ns.partition_point(|v| *v < date_lo);
            let b = ns.partition_point(|v| *v <= date_hi);
            batch = batch.slice(a, b.max(a) - a);
            first += a as u64;
        }
        let schema =
            if self.dict_fields.is_empty() || batch.schema().fields() == self.schema.fields() {
                self.schema.clone()
            } else {
                batch.schema()
            };
        Ok((frame::with_schema(&batch, &schema)?, first))
    }
}

/// Row slices fetched for a [`ReadPlan`] and trimmed to it.
pub(crate) struct Fetched {
    /// The non-empty batches, in row order.
    pub batches: Vec<RecordBatch>,
    /// Absolute position of the first returned row.
    pub first_row: Option<u64>,
    /// Storage ranges the batches view (only when fetched with views).
    pub view_ranges: Vec<std::ops::Range<usize>>,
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
    /// Whether chunks may keep zero-copy views of pinned storage (internal query use only;
    /// disables concurrent prefetch so at most one LMDB read transaction is open at a time).
    views: bool,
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
        Self::new_with_views(library, plan, max_chunk, false)
    }

    pub(crate) fn new_with_views(
        library: Library,
        plan: ReadPlan,
        max_chunk: usize,
        views: bool,
    ) -> Self {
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
            views,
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
        if self.views {
            let end = self.chunk_end();
            if self.next == end {
                return Ok(None);
            }
            let which = self.next..end;
            self.next = end;
            let fetched = self.library.fetch_planned(&self.plan, which, true).await?;
            self.observe(&fetched.batches);
            return Ok(Some(fetched));
        }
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

/// Segment-local filter pushed into [`decode_file`].
#[derive(Clone)]
struct GroupFilter {
    /// Segment column positions read by the filter, sorted.
    filter_cols: Vec<usize>,
    /// Target Arrow types for `filter_cols`.
    filter_targets: Vec<DataType>,
    /// Positions inside `filter_cols` that may stay dictionary-encoded during evaluation.
    filter_dict_positions: Vec<usize>,
    eval_mask: MaskEval,
}

/// A pinned zero-copy plan for decoding non-null fixed-width `QDB4` columnar segments directly
/// into caller-owned output buffers (e.g. a pyarrow pool buffer), avoiding intermediate
/// allocations, page faults, and redundant copies.
pub struct DirectRead {
    version: VersionRecord,
    schema: SchemaRef,
    first_row: u64,
    total_rows: usize,
    /// Width in bytes of each output column (same length as `schema.fields()`).
    widths: Vec<usize>,
    /// Per-slice pinned segment bytes, parsed headers, and per-group row windows.
    slices: Vec<DirectSlice>,
    /// For each output column `pos`: `(group_pos_in_slice, segment_col_idx)`.
    col_map: Vec<(usize, usize)>,
}

struct DirectSlice {
    /// Output row offset where this slice writes.
    out_row: usize,
    /// Number of output rows written by this slice across every group.
    rows: usize,
    /// Pinned `(key, bytes, header, win_first)` per needed group (same order as `col_map`'s group_pos).
    groups: Vec<(String, bytes::Bytes, columnar::Header, usize)>,
}

/// Wrapper for passing disjoint raw destination slices across scoped worker threads.
#[derive(Clone, Copy)]
struct RawDest(*mut u8);

// SAFETY: callers guarantee every `(slice, col)` writes to a strictly disjoint byte range inside
// its column buffer, and `decode_into` joins every scoped thread before returning.
unsafe impl Send for RawDest {}
unsafe impl Sync for RawDest {}

impl DirectRead {
    pub fn version(&self) -> &VersionRecord {
        &self.version
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub fn first_row(&self) -> u64 {
        self.first_row
    }

    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// Decode every output column directly into caller-provided destination buffers `dests` (which
    /// may be uninitialized, e.g. from `pyarrow.allocate_buffer`).
    ///
    /// `dests[col]` must be `(ptr, byte_len)` with `byte_len == self.total_rows() * self.widths()[col]`
    /// (or `(null, 0)` when `self.total_rows() == 0`).
    ///
    /// # Safety
    /// Each `dests[col]` must point to a valid, uniquely owned, writable buffer of at least
    /// `dests[col].1` bytes for the duration of this call, and buffers for distinct columns must
    /// not overlap.
    pub unsafe fn decode_into(&self, dests: &[(*mut u8, usize)]) -> Result<()> {
        if dests.len() != self.widths.len() {
            return Err(QdbError::invalid("DirectRead destination count mismatch"));
        }
        if self.total_rows == 0 {
            return Ok(());
        }
        for (col, (&(ptr, len), &w)) in dests.iter().zip(&self.widths).enumerate() {
            if len != self.total_rows * w || (len > 0 && ptr.is_null()) {
                return Err(QdbError::invalid(format!(
                    "DirectRead destination {col} length or pointer invalid"
                )));
            }
        }
        let raw_dests: Vec<RawDest> = dests.iter().map(|&(p, _)| RawDest(p)).collect();
        // Build flat `(slice_idx, out_col)` work units so both tall (many slices) and wide (many
        // columns) reads parallelize evenly across cores.
        let mut units: Vec<(usize, usize)> =
            Vec::with_capacity(self.slices.len() * self.widths.len());
        for (s_idx, slice) in self.slices.iter().enumerate() {
            if slice.rows == 0 {
                continue;
            }
            for col in 0..self.widths.len() {
                units.push((s_idx, col));
            }
        }
        if units.is_empty() {
            return Ok(());
        }
        let total_bytes: usize = self.widths.iter().sum::<usize>() * self.total_rows;
        let run_unit = |s_idx: usize, col: usize| -> Result<()> {
            let slice = &self.slices[s_idx];
            let (g_pos, seg_col) = self.col_map[col];
            let (ref key, ref bytes, ref header, win_first) = slice.groups[g_pos];
            let entry = header.columns[seg_col];
            let field = header.schema.field(seg_col);
            let payload =
                &bytes[entry.offset as usize..entry.offset as usize + entry.length as usize];
            let width = self.widths[col];
            let byte_off = slice.out_row * width;
            let byte_len = slice.rows * width;
            let RawDest(base) = raw_dests[col];
            // SAFETY: distinct `(s_idx, col)` map to strictly disjoint `[byte_off..byte_off+byte_len)`
            // within column `col`'s buffer, bounded by `self.total_rows * width`, and `MaybeUninit<u8>`
            // permits writing directly into uninitialized memory without UB.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(byte_off).cast::<std::mem::MaybeUninit<u8>>(),
                    byte_len,
                )
            };
            let ok = columnar::decode_fixed_column_into(
                key,
                entry,
                field,
                payload,
                header.num_rows,
                (win_first, slice.rows),
                dst,
            )?;
            if !ok {
                return Err(QdbError::corrupt(key, "unexpected non-direct column"));
            }
            Ok(())
        };

        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(units.len());
        if workers <= 1 || total_bytes <= INLINE_DECODE_BYTES {
            for &(s_idx, col) in &units {
                run_unit(s_idx, col)?;
            }
            return Ok(());
        }

        let per = units.len().div_ceil(workers);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for chunk in units.chunks(per) {
                handles.push(s.spawn(move || -> Result<()> {
                    for &(s_idx, col) in chunk {
                        run_unit(s_idx, col)?;
                    }
                    Ok(())
                }));
            }
            let mut first_err: Option<QdbError> = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(p) => std::panic::resume_unwind(p),
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        })
    }
}

/// One segment file to fetch and decode for [`Library::fetch_slices`], and the row slices
/// (whole file or windows of it) that use it. Each file is decoded once per read.
struct FileJob {
    key: String,
    cols: Vec<usize>,
    target_types: Vec<DataType>,
    dict_positions: Vec<usize>,
    filter: Option<GroupFilter>,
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
                && size >= RANGE_READ_MIN_BYTES
                && match segment.encoding {
                    SegmentEncoding::Columnar => true,
                    SegmentEncoding::Ipc => group.ipc_laid_out,
                    SegmentEncoding::Parquet => false,
                }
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
            target_types: group.target_types.clone(),
            dict_positions: group.dict_positions.clone(),
            filter: group.filter.clone(),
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
    /// Target Arrow type for each column in `cols`.
    target_types: Vec<DataType>,
    /// Positions in `cols` that may stay dictionary-encoded when decoded from Parquet.
    dict_positions: Vec<usize>,
    /// Optional leading filter pushed into per-segment decode (only when all columns live in
    /// this single group).
    filter: Option<GroupFilter>,
    /// Estimated bytes per row of a whole file, for index objects that do not record sizes.
    row_bytes: usize,
    /// When the columns can be read as byte ranges, the share of each file they take.
    range_share: Option<f64>,
    /// Whether all fields in this group have fixed IPC buffer counts (`partial::laid_out`).
    ipc_laid_out: bool,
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
        dict_fields: &[usize],
        slice_filter: Option<&SliceFilter>,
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
        let single_group = read.len() == 1;
        let groups = read
            .into_iter()
            .map(|(g, read)| {
                let mut pairs: Vec<(usize, usize)> =
                    read.iter().map(|&f| (location[&f].1, f)).collect();
                pairs.sort_unstable_by_key(|&(col, _)| col);
                pairs.dedup_by_key(|p| p.0);
                let cols: Vec<usize> = pairs.iter().map(|&(col, _)| col).collect();
                let target_types: Vec<DataType> = pairs
                    .iter()
                    .map(|&(_, f)| schema.fields()[f].data_type().clone())
                    .collect();
                let dict_positions: Vec<usize> = pairs
                    .iter()
                    .enumerate()
                    .filter_map(|(pos, &(_, f))| dict_fields.contains(&f).then_some(pos))
                    .collect();
                let filter = if let Some(sf) = slice_filter {
                    if !single_group {
                        return Err(QdbError::invalid(
                            "pushed slice filter requires a single column group",
                        ));
                    }
                    Some(build_group_filter(g, sf, &location, schema).ok_or_else(|| {
                        QdbError::invalid("pushed slice filter columns missing from group")
                    })?)
                } else {
                    None
                };
                let stored = index.column_groups.get(g).into_iter().flatten().copied();
                let file_fields: Vec<usize> =
                    has_index.then_some(0).into_iter().chain(stored).collect();
                let row_bytes = row_width(schema, file_fields.iter().copied());
                let ipc_laid_out = file_fields
                    .iter()
                    .all(|&f| partial::laid_out(&schema.fields()[f]));
                let range_share = range_reads
                    .then(|| row_width(schema, read.iter().copied()) as f64 / row_bytes as f64)
                    .filter(|share| *share <= RANGE_READ_MAX_SHARE);
                let group = GroupRead {
                    cols,
                    target_types,
                    dict_positions,
                    filter,
                    row_bytes,
                    range_share,
                    ipc_laid_out,
                };
                Ok((g, group))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok(Self { located, groups })
    }
}

/// Map a [`SliceFilter`]'s schema positions into segment column positions for group `g`.
fn build_group_filter(
    g: usize,
    sf: &SliceFilter,
    location: &HashMap<usize, (usize, usize)>,
    schema: &Schema,
) -> Option<GroupFilter> {
    let mut fpairs: Vec<(usize, usize)> = Vec::with_capacity(sf.filter_fields.len());
    for &f in &sf.filter_fields {
        let &(fg, fcol) = location.get(&f)?;
        if fg != g {
            return None;
        }
        fpairs.push((fcol, f));
    }
    fpairs.sort_unstable_by_key(|&(col, _)| col);
    fpairs.dedup_by_key(|p| p.0);
    if fpairs.is_empty() {
        return None;
    }
    let filter_cols: Vec<usize> = fpairs.iter().map(|&(col, _)| col).collect();
    let filter_targets: Vec<DataType> = fpairs
        .iter()
        .map(|&(_, f)| schema.fields()[f].data_type().clone())
        .collect();
    let filter_dict_positions: Vec<usize> = fpairs
        .iter()
        .enumerate()
        .filter_map(|(pos, &(_, f))| sf.dict_fields.contains(&f).then_some(pos))
        .collect();
    Some(GroupFilter {
        filter_cols,
        filter_targets,
        filter_dict_positions,
        eval_mask: sf.eval_mask.clone(),
    })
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
            partial::Head::NeedMore(n)
                if head[0].len() == want as usize && n > want && want < size =>
            {
                want = n.min(size);
            }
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

/// Cast columns of `batch` to `target_types` in parallel on the worker thread, leaving
/// requested dictionary columns intact.
fn cast_decoded_batch(
    batch: RecordBatch,
    target_types: &[DataType],
    dict_positions: &[usize],
) -> Result<RecordBatch> {
    let mut needs_cast = false;
    for (k, (col, want)) in batch.columns().iter().zip(target_types).enumerate() {
        let keep_dict =
            dict_positions.contains(&k) && matches!(col.data_type(), DataType::Dictionary(..));
        if !keep_dict && col.data_type() != want {
            needs_cast = true;
            break;
        }
    }
    if !needs_cast {
        return Ok(batch);
    }
    let schema = batch.schema();
    let mut fields = Vec::with_capacity(batch.num_columns());
    let mut columns = Vec::with_capacity(batch.num_columns());
    for (k, (col, want)) in batch.columns().iter().zip(target_types).enumerate() {
        let keep_dict =
            dict_positions.contains(&k) && matches!(col.data_type(), DataType::Dictionary(..));
        let arr: ArrayRef = if keep_dict || col.data_type() == want {
            col.clone()
        } else {
            arrow_cast::cast(col, want)?
        };
        fields.push(Arc::new(Field::new(
            schema.field(k).name(),
            arr.data_type().clone(),
            true,
        )));
        columns.push(arr);
    }
    Ok(RecordBatch::try_new_with_options(
        Arc::new(Schema::new(fields)),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// Filter a decoded IPC batch on the worker thread, casting schema-evolved `Null` columns
/// before evaluation and any narrowed `Utf8`/`Binary` columns only for surviving rows.
fn filter_ipc_batch(
    batch: RecordBatch,
    target_types: &[DataType],
    dict_positions: &[usize],
    eval_mask: &(dyn Fn(&RecordBatch) -> Result<BooleanArray> + Sync),
) -> Result<RecordBatch> {
    // Cast only Null-typed (pre-evolution) columns before filter evaluation; `expr` handles
    // narrowed Utf8/Binary directly so we only widen surviving rows.
    let eval_batch = if batch
        .columns()
        .iter()
        .zip(target_types)
        .any(|(c, w)| c.data_type() == &DataType::Null && w != &DataType::Null)
    {
        cast_decoded_batch(batch, target_types, dict_positions)?
    } else {
        batch
    };
    let mask = eval_mask(&eval_batch)?;
    let kept = mask.true_count();
    if kept == 0 {
        let fields: Vec<FieldRef> = eval_batch
            .schema()
            .fields()
            .iter()
            .zip(target_types)
            .map(|(f, dt)| Arc::new(Field::new(f.name(), dt.clone(), true)))
            .collect();
        return Ok(RecordBatch::new_empty(Arc::new(Schema::new(fields))));
    }
    let filtered = if kept == eval_batch.num_rows() {
        eval_batch
    } else {
        arrow_select::filter::filter_record_batch(&eval_batch, &mask)?
    };
    cast_decoded_batch(filtered, target_types, dict_positions)
}

/// Decode one file for all its uses, handling views of the fetched bytes as `views` says.
async fn decode_file(
    item: Result<FetchedFile>,
    views: Views,
) -> Result<(Vec<Decoded>, Option<std::ops::Range<usize>>)> {
    let (job, payload, reservation) = item?;
    let FileJob {
        key,
        cols,
        target_types,
        dict_positions,
        filter,
        uses,
        ..
    } = job;
    // A few bytes of Parquet or a large QDB4 segment can decode to megabytes, and pushed filters
    // run CPU work, so those always decode on the blocking pool. Small IPC segments and tiny QDB4
    // segments (<= 4096 rows) decode inline to avoid a thread hop.
    let small = filter.is_none()
        && match &payload {
            Payload::Whole(Some(bytes)) => {
                if codec::is_parquet(bytes) {
                    false
                } else if let Some(n) = codec::columnar_num_rows(bytes) {
                    n <= 4096 && bytes.len() < INLINE_DECODE_BYTES
                } else {
                    bytes.len() < INLINE_DECODE_BYTES
                }
            }
            Payload::Whole(None) => true,
            Payload::Ranges(partial::Layout::Columnar(h), pieces) => {
                h.num_rows <= 4096
                    && pieces.iter().map(bytes::Bytes::len).sum::<usize>() < INLINE_DECODE_BYTES
            }
            Payload::Ranges(partial::Layout::Ipc(_), pieces) => {
                pieces.iter().map(bytes::Bytes::len).sum::<usize>() < INLINE_DECODE_BYTES
            }
        };
    let decode = move || -> Result<(Vec<Decoded>, Option<std::ops::Range<usize>>)> {
        // Two-phase late materialization on Parquet or QDB4 columnar segments when a leading
        // filter is pushed down.
        if let (Some(gf), Payload::Whole(Some(bytes))) = (&filter, &payload)
            && (codec::is_parquet(bytes) || codec::is_columnar(bytes))
        {
            let is_col = codec::is_columnar(bytes);
            let parts = uses
                .into_iter()
                .map(|(slice, group, window)| {
                    let part = if is_col {
                        codec::decode_columnar_filtered(
                            &key,
                            bytes,
                            &cols,
                            &target_types,
                            &dict_positions,
                            window,
                            &gf.filter_cols,
                            &gf.filter_targets,
                            &gf.filter_dict_positions,
                            gf.eval_mask.as_ref(),
                        )?
                    } else {
                        codec::decode_parquet_filtered(
                            &key,
                            bytes.clone(),
                            &cols,
                            &target_types,
                            &dict_positions,
                            window,
                            &gf.filter_cols,
                            &gf.filter_targets,
                            &gf.filter_dict_positions,
                            gf.eval_mask.as_ref(),
                        )?
                    };
                    Ok((slice, group, cols.clone(), part))
                })
                .collect::<Result<Vec<_>>>()?;
            drop(reservation);
            return Ok((parts, None));
        }

        let hints = codec::DecodeHints {
            target_types: Some(&target_types),
            dict_positions: &dict_positions,
        };
        let single_window = (uses.len() == 1).then(|| uses[0].2).flatten();
        let (batch, input, window_applied) = match payload {
            Payload::Whole(bytes) => {
                let bytes = bytes.ok_or_else(|| QdbError::corrupt(&key, "segment is missing"))?;
                let col_win = codec::is_columnar(&bytes)
                    .then_some(single_window)
                    .flatten();
                let (b, inp) =
                    codec::decode_view_windowed(&key, bytes, Some(cols.clone()), &hints, col_win)?;
                (b, inp, col_win.is_some())
            }
            Payload::Ranges(layout, pieces) => {
                let col_win = matches!(layout, partial::Layout::Columnar(_))
                    .then_some(single_window)
                    .flatten();
                let (b, inp) = layout.decode_with(&key, &cols, pieces, &hints, col_win)?;
                (b, inp, col_win.is_some())
            }
        };
        let mut parts = uses
            .into_iter()
            .map(|(slice, group, window)| {
                let part = if window_applied {
                    batch.clone()
                } else {
                    codec::apply_window(&key, &batch, window)?
                };
                let part = match &filter {
                    Some(gf) => filter_ipc_batch(
                        part,
                        &target_types,
                        &dict_positions,
                        gf.eval_mask.as_ref(),
                    )?,
                    None => cast_decoded_batch(part, &target_types, &dict_positions)?,
                };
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
            .fetch_slices(index, schema, &[slice], fields, false, &[], None)
            .await?;
        Ok(batches.pop().expect("one batch per slice"))
    }

    /// Fetch row slices, returning for each the schema positions in `fields`, in order.
    ///
    /// Segments are fetched in groups with one `get_many` each (one LMDB transaction) and
    /// decoded in parallel; small segments are decoded inline to avoid a thread hop.
    #[allow(clippy::too_many_arguments)]
    async fn fetch_slices(
        &self,
        index: &IndexRecord,
        schema: &SchemaRef,
        slices: &[&[SegmentEntry]],
        fields: &[usize],
        views: bool,
        dict_fields: &[usize],
        slice_filter: Option<&SliceFilter>,
    ) -> Result<(Vec<RecordBatch>, Vec<std::ops::Range<usize>>)> {
        let range_reads = !self.storage.values_pin_storage() && self.storage.prefers_range_reads();
        let columns = ColumnPlan::new(
            index,
            schema,
            fields,
            range_reads,
            dict_fields,
            slice_filter,
        )?;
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
        let base_schema = frame::bare_schema(out_fields.clone());
        let batches = slices
            .iter()
            .enumerate()
            .map(|(i, slice)| {
                let default_rows = (slice[0].row_end - slice[0].row_start) as usize;
                let mut schema_differs = false;
                let slice_arrays = columns
                    .located
                    .iter()
                    .zip(&out_fields)
                    .map(|(&(g, col), field)| {
                        let array = arrays.get(&(i, g, col)).cloned().ok_or_else(|| {
                            QdbError::corrupt(&slice[0].key, "decoded column missing")
                        })?;
                        if array.data_type() != field.data_type() {
                            if matches!(array.data_type(), DataType::Dictionary(..))
                                && !dict_fields.is_empty()
                            {
                                schema_differs = true;
                                Ok(array)
                            } else {
                                Ok(arrow_cast::cast(&array, field.data_type())?)
                            }
                        } else {
                            Ok(array)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let rows = slice_arrays.first().map_or(default_rows, |a| a.len());
                let batch_schema = if schema_differs {
                    let fields: Vec<FieldRef> = out_fields
                        .iter()
                        .zip(&slice_arrays)
                        .map(|(f, a)| {
                            if a.data_type() == f.data_type() {
                                f.clone()
                            } else {
                                Arc::new(f.as_ref().clone().with_data_type(a.data_type().clone()))
                            }
                        })
                        .collect();
                    frame::bare_schema(fields)
                } else {
                    base_schema.clone()
                };
                Ok(RecordBatch::try_new_with_options(
                    batch_schema,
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
        self.make_plan_with(symbol, version, index, schema, options, true)
    }

    /// Like [`Self::make_plan`], optionally omitting the timeseries index column when a query
    /// (such as a `groupby`) does not reference or trim by it.
    pub(crate) fn make_plan_with(
        &self,
        symbol: &str,
        version: VersionRecord,
        index: IndexRecord,
        schema: SchemaRef,
        options: &ReadOptions,
        include_index: bool,
    ) -> Result<ReadPlan> {
        let has_index = index.index_column.is_some();

        let fields: Vec<usize> = match &options.columns {
            None => (0..schema.fields().len()).collect(),
            Some(columns) => {
                let mut fields = if has_index && (include_index || options.date_range.is_some()) {
                    vec![0]
                } else {
                    vec![]
                };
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
            dict_fields: Vec::new(),
            slice_filter: None,
        })
    }

    /// Fused parallel decode + partial aggregation for single-group aggregations on pinned
    /// stores (LMDB). Fetches all segment views in one transaction and fans out across warm Tokio
    /// blocking tasks so each decoded segment folds directly into its local aggregator while hot
    /// in L2 cache (no intermediate `Vec<RecordBatch>`, no `std::thread::scope` thread spawns).
    /// Returns `Ok(false)` when the fast path does not apply.
    pub(crate) async fn fuse_aggregate(
        &self,
        plan: &Arc<ReadPlan>,
        agg: &mut crate::query::agg::Aggregator,
    ) -> Result<bool> {
        const MAX_FUSED_SLICES: usize = 64;
        if !self.storage.values_pin_storage()
            || plan.slices.is_empty()
            || plan.slices.len() > MAX_FUSED_SLICES
            || plan.slice_filter.is_some()
        {
            return Ok(false);
        }
        let columns = ColumnPlan::new(
            &plan.index,
            &plan.stored,
            &plan.fields,
            false,
            &plan.dict_fields,
            None,
        )?;
        if columns.groups.len() != 1 {
            return Ok(false);
        }
        let (&g, group) = columns.groups.iter().next().expect("single group");
        let order: Vec<usize> = columns
            .located
            .iter()
            .map(|&(_, col)| {
                group
                    .cols
                    .binary_search(&col)
                    .expect("located column is in group.cols")
            })
            .collect();
        let identity_order = order.iter().enumerate().all(|(i, &p)| i == p);

        let n_slices = plan.slices.len();
        let mut keys = Vec::with_capacity(n_slices);
        let mut windows = Vec::with_capacity(n_slices);
        for i in 0..n_slices {
            let slice = plan.slice(i);
            let rows = (slice[0].row_end - slice[0].row_start) as usize;
            let seg = slice
                .iter()
                .find(|s| s.group == g)
                .ok_or_else(|| QdbError::corrupt(&slice[0].key, format!("missing group {g}")))?;
            keys.push(seg.key.clone());
            windows.push(seg.offset.map(|o| (o as usize, rows)));
        }
        let values = self.storage.get_many(&keys).await?;
        let mut items = Vec::with_capacity(n_slices);
        for ((i, (key, val)), window) in keys.into_iter().zip(values).enumerate().zip(windows) {
            let bytes = val.ok_or_else(|| QdbError::corrupt(&key, "segment is missing"))?;
            items.push((i, key, bytes, window));
        }

        let cols = Arc::new(group.cols.clone());
        let target_types = Arc::new(group.target_types.clone());
        let dict_positions = Arc::new(group.dict_positions.clone());
        let order = Arc::new(order);
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(n_slices);
        let per = n_slices.div_ceil(workers);

        let mut handles = Vec::with_capacity(workers);
        let mut rest = items;
        while !rest.is_empty() {
            let tail = rest.split_off(per.min(rest.len()));
            let chunk = std::mem::replace(&mut rest, tail);
            let plan = plan.clone();
            let cols = cols.clone();
            let target_types = target_types.clone();
            let dict_positions = dict_positions.clone();
            let order = order.clone();
            let mut partial = agg.fresh();
            handles.push(tokio::task::spawn_blocking(move || -> Result<_> {
                let hints = codec::DecodeHints {
                    target_types: Some(&target_types),
                    dict_positions: &dict_positions,
                };
                for (slice_idx, key, bytes, window) in chunk {
                    let col_win = codec::is_columnar(&bytes).then_some(window).flatten();
                    let (decoded, _) = codec::decode_view_windowed(
                        &key,
                        bytes,
                        Some((*cols).clone()),
                        &hints,
                        col_win,
                    )?;
                    let windowed = if col_win.is_some() {
                        decoded
                    } else {
                        let w = codec::apply_window(&key, &decoded, window)?;
                        drop(decoded);
                        w
                    };
                    let casted = cast_decoded_batch(windowed, &target_types, &dict_positions)?;
                    let ordered = if identity_order {
                        casted
                    } else {
                        casted.project(&order)?
                    };
                    let (trimmed, _) = plan.trim(slice_idx, ordered)?;
                    if trimmed.num_rows() > 0 {
                        partial.update(&trimmed)?;
                    }
                }
                Ok(partial)
            }));
        }
        // Join every spawned task even if an earlier one fails so no detached blocking worker
        // remains alive holding an LMDB read transaction.
        let mut partials = Vec::with_capacity(handles.len());
        let mut first_err: Option<QdbError> = None;
        for handle in handles {
            match handle.await.map_err(join_error) {
                Ok(Ok(partial)) => {
                    if first_err.is_none() {
                        partials.push(partial);
                    }
                }
                Ok(Err(e)) | Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        if !partials.is_empty() {
            // Merge on the blocking pool so high-cardinality hash remaps never block async workers.
            let mut dst = agg.fresh();
            std::mem::swap(agg, &mut dst);
            let merged = tokio::task::spawn_blocking(move || -> Result<_> {
                for partial in partials {
                    dst.merge(partial)?;
                }
                Ok(dst)
            })
            .await
            .map_err(join_error)??;
            *agg = merged;
        }
        Ok(true)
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
            .fetch_slices(
                &plan.index,
                &plan.stored,
                &selected,
                &plan.fields,
                views,
                &plan.dict_fields,
                plan.slice_filter.as_ref(),
            )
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

    /// Prepare a zero-copy direct-decode plan for fixed-width non-null `QDB4` segments on pinned
    /// stores (LMDB). Returns `Ok(None)` when the fast path does not apply (non-LMDB store,
    /// non-columnar/nullable/variable-width columns, or schema-evolved segments).
    /// Try to prepare a [`DirectRead`] when `accept_schema(&version, &schema)` accepts the plan
    /// and every touched segment is a non-null fixed-width `QDB4` columnar segment on a
    /// storage-pinning backend (LMDB). Checking `accept_schema` before fetching segments prevents
    /// wasted `get_many` / header-parse work when the caller's target layout does not apply.
    pub async fn try_prepare_direct_read(
        &self,
        symbol: &str,
        options: &ReadOptions,
        accept_schema: impl FnOnce(&VersionRecord, &SchemaRef) -> bool,
    ) -> Result<Option<DirectRead>> {
        if !self.storage.values_pin_storage() {
            return Ok(None);
        }
        let plan = self.plan(symbol, options).await?;
        if !accept_schema(&plan.version, &plan.schema) {
            return Ok(None);
        }
        let mut widths = Vec::with_capacity(plan.schema.fields().len());
        for f in plan.schema.fields() {
            let Some(w) = f.data_type().primitive_width() else {
                return Ok(None);
            };
            // Only flat 1/2/4/8-byte primitives (excludes Float16 / Decimal128 / Interval).
            if !matches!(
                f.data_type(),
                DataType::Float64
                    | DataType::Float32
                    | DataType::Int64
                    | DataType::Int32
                    | DataType::Int16
                    | DataType::Int8
                    | DataType::UInt64
                    | DataType::UInt32
                    | DataType::UInt16
                    | DataType::UInt8
                    | DataType::Timestamp(..)
                    | DataType::Date32
                    | DataType::Date64
                    | DataType::Time32(..)
                    | DataType::Time64(..)
                    | DataType::Duration(..)
            ) {
                return Ok(None);
            }
            widths.push(w);
        }
        if plan.slices.is_empty() || widths.is_empty() {
            return Ok(Some(DirectRead {
                version: plan.version,
                schema: plan.schema,
                first_row: plan.rows.0,
                total_rows: 0,
                widths,
                slices: Vec::new(),
                col_map: Vec::new(),
            }));
        }

        let columns = ColumnPlan::new(&plan.index, &plan.stored, &plan.fields, false, &[], None)?;
        // Order of groups fetched per slice.
        let mut group_ids: Vec<usize> = columns.groups.keys().copied().collect();
        // If `date_range` is set, ensure group 0 (which carries column 0 = ts) is fetched.
        if plan.date_range.is_some() && !group_ids.contains(&0) {
            group_ids.insert(0, 0);
        }
        let mut col_map = Vec::with_capacity(columns.located.len());
        for &(g, seg_col) in &columns.located {
            let g_pos = group_ids
                .iter()
                .position(|&gid| gid == g)
                .expect("group in group_ids");
            col_map.push((g_pos, seg_col));
        }

        struct SliceMeta {
            row_start: u64,
            row_end: u64,
            group_offsets: Vec<u64>,
            index_start: Option<i64>,
            index_end: Option<i64>,
        }
        // Verify all touched segments are QDB4 Columnar and collect keys for one atomic get_many.
        let mut keys = Vec::with_capacity(plan.slices.len() * group_ids.len());
        let mut seg_meta: Vec<SliceMeta> = Vec::with_capacity(plan.slices.len());
        for i in 0..plan.slices.len() {
            let slice = plan.slice(i);
            let first_seg = &slice[0];
            let mut group_offsets = Vec::with_capacity(group_ids.len());
            for &g in &group_ids {
                let seg = slice.iter().find(|s| s.group == g).ok_or_else(|| {
                    QdbError::corrupt(&first_seg.key, format!("missing group {g}"))
                })?;
                if seg.encoding != SegmentEncoding::Columnar {
                    return Ok(None);
                }
                group_offsets.push(seg.offset.unwrap_or(0));
                keys.push(seg.key.clone());
            }
            seg_meta.push(SliceMeta {
                row_start: first_seg.row_start,
                row_end: first_seg.row_end,
                group_offsets,
                index_start: first_seg.index_start,
                index_end: first_seg.index_end,
            });
        }

        let values = self.storage.get_many(&keys).await?;
        let plan_version = plan.version;
        let plan_schema = plan.schema;
        let plan_rows = plan.rows;
        let plan_date_range = plan.date_range;

        // Parse QDB4 headers, validate windows per group, and resolve date windows off the async
        // worker on the blocking pool.
        tokio::task::spawn_blocking(move || -> Result<Option<DirectRead>> {
            let mut val_iter = keys.into_iter().zip(values);
            let mut slices = Vec::with_capacity(seg_meta.len());
            let mut total_rows = 0usize;
            let mut first_row: Option<u64> = None;

            for SliceMeta {
                row_start,
                row_end,
                group_offsets,
                index_start: idx_start,
                index_end: idx_end,
            } in seg_meta
            {
                let (row_lo, row_hi) = plan_rows;
                let lo = row_lo.max(row_start) - row_start;
                let hi = row_hi.min(row_end) - row_start;
                let mut win_rows = (hi - lo) as usize;
                let mut slice_first_row = row_start + lo;
                let mut delta_first = 0usize;

                let mut groups = Vec::with_capacity(group_ids.len());
                for &seg_off in &group_offsets {
                    let (key, val) = val_iter.next().expect("key/val aligned");
                    let bytes = val.ok_or_else(|| QdbError::corrupt(&key, "segment is missing"))?;
                    if !codec::is_columnar(&bytes) {
                        return Ok(None);
                    }
                    let header = columnar::parse_header_full(&key, &bytes)?;
                    let g_win_first = usize::try_from(seg_off + lo)
                        .map_err(|_| QdbError::corrupt(&key, "row window overflow"))?;
                    if g_win_first
                        .checked_add(win_rows)
                        .is_none_or(|end| end > header.num_rows)
                    {
                        return Err(QdbError::corrupt(&key, "row window outside the segment"));
                    }
                    groups.push((key, bytes, header, g_win_first));
                }
                // Validate every needed column is non-null, non-raw, and matches target schema type.
                for (out_col, &(g_pos, seg_col)) in col_map.iter().enumerate() {
                    let (_, _, ref header, _) = groups[g_pos];
                    let Some(&entry) = header.columns.get(seg_col) else {
                        return Ok(None);
                    };
                    if (entry.flags & columnar::FLAG_HAS_NULLS) != 0
                        || entry.codec == columnar::CODEC_RAW
                    {
                        return Ok(None);
                    }
                    if header.schema.field(seg_col).data_type()
                        != plan_schema.field(out_col).data_type()
                    {
                        return Ok(None);
                    }
                }
                if let Some((date_lo, date_hi)) = plan_date_range
                    && win_rows > 0
                    && (idx_start.is_none_or(|s| s < date_lo)
                        || idx_end.is_none_or(|e| e > date_hi))
                {
                    let g0 = group_ids.iter().position(|&g| g == 0).expect("group 0");
                    let (ref k0, ref b0, ref h0, g0_first) = groups[g0];
                    let (new_first, new_rows) = columnar::find_date_window(
                        k0,
                        h0,
                        b0,
                        (g0_first, win_rows),
                        (date_lo, date_hi),
                    )?;
                    delta_first = new_first - g0_first;
                    slice_first_row += delta_first as u64;
                    win_rows = new_rows;
                }
                if delta_first > 0 {
                    for (_, _, _, g_first) in &mut groups {
                        *g_first += delta_first;
                    }
                }
                if win_rows > 0 {
                    first_row.get_or_insert(slice_first_row);
                    slices.push(DirectSlice {
                        out_row: total_rows,
                        rows: win_rows,
                        groups,
                    });
                    total_rows += win_rows;
                }
            }
            Ok(Some(DirectRead {
                version: plan_version,
                schema: plan_schema,
                first_row: first_row.unwrap_or(plan_rows.0),
                total_rows,
                widths,
                slices,
                col_map,
            }))
        })
        .await
        .map_err(|e| QdbError::Storage(StorageError::Backend(e.to_string())))?
    }

    /// Read a symbol: the selected rows and columns of one version, fetched in parallel.
    pub async fn read(&self, symbol: &str, options: ReadOptions) -> Result<ReadResult> {
        self.read_inner(symbol, options, false).await
    }

    /// Like [`Library::read`], keeping dictionary-encoded Parquet string columns as
    /// `Dictionary(Int32, Utf8)` in the returned batches while `result.schema` still holds the
    /// stored schema. Used by Python pandas < 3 reads to build shared Python strings without
    /// expanding and re-hashing every row.
    pub async fn read_preserving_string_dicts(
        &self,
        symbol: &str,
        options: ReadOptions,
    ) -> Result<ReadResult> {
        self.read_inner(symbol, options, true).await
    }

    async fn read_inner(
        &self,
        symbol: &str,
        options: ReadOptions,
        preserve_string_dicts: bool,
    ) -> Result<ReadResult> {
        let mut plan = self.plan(symbol, &options).await?;
        if preserve_string_dicts {
            plan.dict_fields = plan
                .fields
                .iter()
                .copied()
                .filter(|&f| {
                    matches!(
                        plan.stored.field(f).data_type(),
                        DataType::Utf8 | DataType::LargeUtf8
                    )
                })
                .collect();
        }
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
