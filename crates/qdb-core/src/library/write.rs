use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{FieldRef, Schema, SchemaRef};
use futures::StreamExt;
use qdb_storage::{PutMode, StorageError};

use crate::codec;
use crate::error::{QdbError, Result};
use crate::frame::{self, Frame, InputTable};
use crate::keys;
use crate::model::{
    BASE_FORMAT_VERSION, IndexRecord, PARQUET_INDEX_FORMAT_VERSION, SegmentEncoding, SegmentEntry,
    VersionRecord, WINDOWED_INDEX_FORMAT_VERSION, to_json,
};

use super::{Library, UpdateOptions, WriteOptions, now_ns, row_slices};

const IO_CONCURRENCY: usize = 16;
const MAX_COMMIT_ATTEMPTS: usize = 32;
/// Bytes of segments per write transaction on stores with batched writes. Moderate batches
/// keep the disk streaming while later segments encode; 8-64 MB measured within noise.
const BATCH_WRITE_BYTES: usize = 32 << 20;

/// Objects to create atomically with a version record. On stores with batched writes this
/// includes the last data segments, so a small write commits in a single transaction.
struct PendingIndex {
    key: String,
    bytes: bytes::Bytes,
    unflushed: Vec<(String, bytes::Bytes, PutMode)>,
}

/// Newly written segment keys and any encoded bytes waiting to go into the commit transaction.
struct NewObjects {
    keys: Vec<String>,
    unflushed: Vec<(String, bytes::Bytes, PutMode)>,
}

/// What a new version written from segments records.
struct VersionDraft {
    base: Base,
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

/// Minimum index format version required to describe `segments`.
fn index_format_version(segments: &[SegmentEntry]) -> u32 {
    if segments
        .iter()
        .any(|s| s.encoding == SegmentEncoding::Parquet)
    {
        PARQUET_INDEX_FORMAT_VERSION
    } else if segments.iter().any(|s| s.offset.is_some()) {
        WINDOWED_INDEX_FORMAT_VERSION
    } else {
        BASE_FORMAT_VERSION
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

/// Build the per-group batch for one column group of `chunk`, narrowing wide variable-width
/// offsets where they fit 32 bits.
fn group_batch(
    chunk: &RecordBatch,
    fields: &[FieldRef],
    positions: &[usize],
    has_index: bool,
) -> Result<RecordBatch> {
    let cols = has_index
        .then_some(0)
        .into_iter()
        .chain(positions.iter().copied());
    let mut segment_fields = Vec::with_capacity(positions.len() + usize::from(has_index));
    let mut arrays = Vec::with_capacity(positions.len() + usize::from(has_index));
    for i in cols {
        let (field, array) = frame::physical(&fields[i], chunk.column(i))?;
        segment_fields.push(field);
        arrays.push(array);
    }
    Ok(RecordBatch::try_new_with_options(
        frame::bare_schema(segment_fields),
        arrays,
        &RecordBatchOptions::new().with_row_count(Some(chunk.num_rows())),
    )?)
}

impl Library {
    /// Split `frame` into per-(row slice, column group) batches ready for encoding.
    fn segment_jobs(
        &self,
        symbol: &str,
        frame: &Frame,
        groups: &[Vec<usize>],
        row_offset: u64,
    ) -> Result<Vec<(SegmentEntry, RecordBatch)>> {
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
                let batch = group_batch(&chunk, &fields, positions, frame.has_index)?;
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
        Ok(jobs)
    }

    /// Encode and upload `frame` as segments starting at absolute row `row_offset`.
    async fn write_segments(
        &self,
        symbol: &str,
        frame: &Frame,
        groups: &[Vec<usize>],
        row_offset: u64,
    ) -> Result<(Vec<SegmentEntry>, NewObjects)> {
        let jobs = self.segment_jobs(symbol, frame, groups, row_offset)?;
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
        let mut segments = Vec::new();
        let mut keys = Vec::new();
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
            keys.push(entry.key.clone());
            segments.push(entry);
        }
        Ok((
            segments,
            NewObjects {
                keys,
                unflushed: pending,
            },
        ))
    }

    /// Write the index of a new version and commit it. `objects.keys` are the objects written
    /// for it (the segments not shared with earlier versions), removed if no version is
    /// created. They are kept once the version record is written, whatever fails afterwards:
    /// deleting them would leave a version that cannot be read.
    async fn commit_segments(
        &self,
        symbol: &str,
        schema: &Schema,
        draft: VersionDraft,
        mut objects: NewObjects,
    ) -> Result<VersionRecord> {
        let index_record = IndexRecord {
            format_version: index_format_version(&draft.segments),
            schema: codec::encode_schema(schema)?,
            index_column: draft.index_column.clone(),
            num_rows: draft.num_rows,
            column_groups: draft.column_groups,
            segments: draft.segments,
        };
        let index = self
            .put_index(symbol, index_record, objects.unflushed)
            .await?;
        objects.keys.push(index.key.clone());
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
                    let _ = self.storage.delete_many(&objects.keys).await;
                }
                return Err(error);
            }
        };
        if draft.prune_previous_versions {
            self.prune_previous_versions(symbol).await?;
        }
        Ok(record)
    }

    /// Serialize an index object. It is written immediately on stores without batched writes,
    /// otherwise together with the version record in [`Library::commit`].
    async fn put_index(
        &self,
        symbol: &str,
        record: IndexRecord,
        unflushed: Vec<(String, bytes::Bytes, PutMode)>,
    ) -> Result<PendingIndex> {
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
        let (segments, objects) = self.write_segments(symbol, &frame, &groups, 0).await?;
        let draft = VersionDraft {
            base: Base::Any,
            index_column: options.index_column,
            num_rows: frame.num_rows as u64,
            column_groups: groups,
            segments,
            metadata: options.metadata,
            normalization: options.normalization,
            prune_previous_versions: options.prune_previous_versions,
        };
        self.commit_segments(symbol, &frame.schema, draft, objects)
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
        let (new_segments, objects) = self
            .write_segments(symbol, &frame, &index.column_groups, index.num_rows)
            .await?;
        let mut segments = index.segments;
        segments.extend(new_segments);
        let draft = VersionDraft {
            base: Base::Exactly(Some(prev.version)),
            index_column,
            num_rows: index.num_rows + frame.num_rows as u64,
            column_groups: index.column_groups,
            segments,
            metadata: options.metadata,
            normalization: prev.normalization.or(options.normalization),
            prune_previous_versions: options.prune_previous_versions,
        };
        self.commit_segments(symbol, &schema, draft, objects).await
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
        let (new_segments, objects) = self
            .write_segments(symbol, &data, &index.column_groups, 0)
            .await?;
        let data_slices = new_segments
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
        let draft = VersionDraft {
            base: Base::Exactly(Some(prev.version)),
            index_column: Some(index_column),
            num_rows: segments.last().map_or(0, |s| s.row_end),
            column_groups: index.column_groups,
            segments,
            metadata: options.metadata,
            normalization: prev.normalization.or(options.normalization),
            prune_previous_versions: options.prune_previous_versions,
        };
        self.commit_segments(symbol, &schema, draft, objects).await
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
}
