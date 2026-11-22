//! Normalization of incoming tables and Arrow helpers shared by read and write paths.

use std::borrow::Cow;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType,
};
use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef, TimeUnit};

use crate::error::{QdbError, Result};

/// A table supplied by a client.
#[derive(Debug, Clone)]
pub struct InputTable {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
}

impl InputTable {
    pub fn new(schema: SchemaRef, batches: Vec<RecordBatch>) -> Self {
        Self { schema, batches }
    }

    pub fn from_batch(batch: RecordBatch) -> Self {
        Self {
            schema: batch.schema(),
            batches: vec![batch],
        }
    }
}

/// A normalized table: storage types applied, index column (if any) moved to position 0
/// and validated.
#[derive(Debug, Clone)]
pub(crate) struct Frame {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    pub has_index: bool,
    pub num_rows: usize,
}

/// The type a column is stored as. Variable-width types are widened so that data from
/// different producers (pandas emits `utf8`, Polars `large_utf8`/`utf8_view`) can be appended
/// to the same symbol.
pub(crate) fn storage_type(dt: &DataType) -> DataType {
    match dt {
        DataType::Utf8 | DataType::Utf8View => DataType::LargeUtf8,
        DataType::Binary | DataType::BinaryView => DataType::LargeBinary,
        other => other.clone(),
    }
}

/// Validate and build the storage schema for `source`, moving `index_column` (if any) to 0.
fn normalized_schema(
    source: &Schema,
    index_column: Option<&str>,
) -> Result<(SchemaRef, Vec<usize>, bool)> {
    let index_pos = index_column
        .map(|name| {
            source
                .index_of(name)
                .map_err(|_| QdbError::invalid(format!("index column '{name}' is not in the data")))
        })
        .transpose()?;

    let mut seen = std::collections::HashSet::new();
    for field in source.fields() {
        if !seen.insert(field.name().as_str()) {
            return Err(QdbError::invalid(format!(
                "duplicate column name '{}'",
                field.name()
            )));
        }
    }

    if let Some(pos) = index_pos {
        let field = source.field(pos);
        if !matches!(field.data_type(), DataType::Timestamp(_, _)) {
            return Err(QdbError::invalid(format!(
                "index column '{}' must be a timestamp, got {}",
                field.name(),
                field.data_type()
            )));
        }
    }

    let mut order: Vec<usize> = Vec::with_capacity(source.fields().len());
    order.extend(index_pos);
    order.extend((0..source.fields().len()).filter(|i| Some(*i) != index_pos));

    let fields: Vec<FieldRef> = order
        .iter()
        .map(|&i| {
            let f = source.field(i);
            Arc::new(
                Field::new(f.name(), storage_type(f.data_type()), true)
                    .with_metadata(f.metadata().clone()),
            )
        })
        .collect();
    let schema = Arc::new(Schema::new_with_metadata(fields, source.metadata().clone()));
    Ok((schema, order, index_pos.is_some()))
}

/// Reorder and cast one incoming batch to `schema`.
fn normalize_batch(batch: RecordBatch, order: &[usize], schema: &SchemaRef) -> Result<RecordBatch> {
    if batch.num_columns() != order.len() {
        return Err(QdbError::invalid(
            "record batch does not match the table schema",
        ));
    }
    let columns = order
        .iter()
        .zip(schema.fields())
        .map(|(&i, target)| {
            let col = batch.column(i);
            if col.data_type() == target.data_type() {
                Ok(col.clone())
            } else {
                Ok(arrow_cast::cast(col, target.data_type())?)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

pub(crate) fn normalize(input: InputTable, index_column: Option<&str>) -> Result<Frame> {
    let (schema, order, has_index) = normalized_schema(&input.schema, index_column)?;
    let mut batches = Vec::with_capacity(input.batches.len());
    let mut num_rows = 0;
    let mut last_raw: Option<i64> = None;
    for batch in input.batches {
        let batch = normalize_batch(batch, &order, &schema)?;
        if batch.num_rows() == 0 {
            continue;
        }
        if has_index {
            let idx = batch.column(0);
            if idx.null_count() > 0 {
                return Err(QdbError::invalid("index column must not contain nulls"));
            }
            let (raw, _) = raw_timestamps(idx.as_ref())?;
            check_sorted_raw(raw, last_raw)?;
            if let Some(&last) = raw.last() {
                last_raw = Some(last);
            }
        }
        num_rows += batch.num_rows();
        batches.push(batch);
    }

    Ok(Frame {
        schema,
        batches,
        has_index,
        num_rows,
    })
}

/// Raw integer ticks and nanosecond scale factor of a timestamp array (zero-copy).
fn raw_timestamps(array: &dyn Array) -> Result<(&[i64], i64)> {
    let DataType::Timestamp(unit, _) = array.data_type() else {
        return Err(QdbError::invalid(format!(
            "index column must be a timestamp, got {}",
            array.data_type()
        )));
    };
    let values: &[i64] = match unit {
        TimeUnit::Second => array.as_primitive::<TimestampSecondType>().values(),
        TimeUnit::Millisecond => array.as_primitive::<TimestampMillisecondType>().values(),
        TimeUnit::Microsecond => array.as_primitive::<TimestampMicrosecondType>().values(),
        TimeUnit::Nanosecond => array.as_primitive::<TimestampNanosecondType>().values(),
    };
    Ok((values, unit_factor(*unit)))
}

fn check_sorted_raw(values: &[i64], previous: Option<i64>) -> Result<()> {
    if let (Some(prev), Some(&first)) = (previous, values.first())
        && first < prev
    {
        return Err(QdbError::UnsortedIndex(
            "index values must be non-decreasing".into(),
        ));
    }
    if values.windows(2).any(|w| w[1] < w[0]) {
        return Err(QdbError::UnsortedIndex(
            "index values must be non-decreasing".into(),
        ));
    }
    Ok(())
}

/// Nanoseconds per tick of `unit`.
pub(crate) fn unit_factor(unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

/// Timestamp values in nanoseconds, borrowing directly without copying for nanosecond arrays.
pub(crate) fn index_values(array: &dyn Array) -> Result<Cow<'_, [i64]>> {
    let (raw, factor) = raw_timestamps(array)?;
    if factor == 1 {
        Ok(Cow::Borrowed(raw))
    } else {
        Ok(Cow::Owned(
            raw.iter().map(|v| v.saturating_mul(factor)).collect(),
        ))
    }
}

/// First and last timestamp values in nanoseconds, in O(1) without copying.
pub(crate) fn index_bounds_ns(array: &dyn Array) -> Result<Option<(i64, i64)>> {
    let (raw, factor) = raw_timestamps(array)?;
    Ok(raw
        .first()
        .zip(raw.last())
        .map(|(&a, &b)| (a.saturating_mul(factor), b.saturating_mul(factor))))
}

/// The schema without schema-level metadata, as stored inside segments.
pub(crate) fn bare_schema(fields: impl IntoIterator<Item = FieldRef>) -> SchemaRef {
    Arc::new(Schema::new(fields.into_iter().collect::<Vec<_>>()))
}

pub(crate) fn with_schema(batch: &RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        batch.columns().to_vec(),
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// Split batches into chunks of exactly `rows` rows (the last may be shorter).
pub(crate) fn row_chunks(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    rows: usize,
) -> Result<Vec<RecordBatch>> {
    let mut chunks = Vec::new();
    let mut pending: Vec<RecordBatch> = Vec::new();
    let mut pending_rows = 0;
    let flush = |pending: &mut Vec<RecordBatch>, chunks: &mut Vec<RecordBatch>| -> Result<()> {
        match pending.len() {
            0 => {}
            1 => chunks.push(pending.pop().expect("one pending")),
            _ => {
                let rows = pending.iter().map(RecordBatch::num_rows).sum();
                let merged = if schema.fields().is_empty() {
                    RecordBatch::try_new_with_options(
                        schema.clone(),
                        vec![],
                        &RecordBatchOptions::new().with_row_count(Some(rows)),
                    )?
                } else {
                    arrow_select::concat::concat_batches(schema, pending.iter())?
                };
                chunks.push(merged);
                pending.clear();
            }
        }
        Ok(())
    };
    for batch in batches {
        let mut offset = 0;
        while offset < batch.num_rows() {
            let take = (rows - pending_rows).min(batch.num_rows() - offset);
            pending.push(batch.slice(offset, take));
            pending_rows += take;
            offset += take;
            if pending_rows == rows {
                flush(&mut pending, &mut chunks)?;
                pending_rows = 0;
            }
        }
    }
    flush(&mut pending, &mut chunks)?;
    Ok(chunks)
}

/// Check that `incoming` can extend or replace data stored under `stored`, returning the
/// schema the new version should have and `incoming` cast to it.
///
/// Columns must match by name, order and type, except that a `Null`-typed column (e.g. an
/// all-missing pandas object column) is compatible with any type: the first real type wins.
pub(crate) fn reconcile(stored: &SchemaRef, incoming: Frame) -> Result<(SchemaRef, Frame)> {
    let describe = |s: &Schema| {
        s.fields()
            .iter()
            .map(|f| format!("{}: {}", f.name(), f.data_type()))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mismatch = || {
        QdbError::SchemaMismatch(format!(
            "stored columns [{}] but got [{}]",
            describe(stored),
            describe(&incoming.schema)
        ))
    };
    if stored.fields().len() != incoming.schema.fields().len() {
        return Err(mismatch());
    }
    let mut fields: Vec<FieldRef> = Vec::with_capacity(stored.fields().len());
    for (s, i) in stored.fields().iter().zip(incoming.schema.fields()) {
        if s.name() != i.name() {
            return Err(mismatch());
        }
        let field = match (s.data_type(), i.data_type()) {
            (a, b) if a == b => s.clone(),
            (DataType::Null, _) => {
                Arc::new(s.as_ref().clone().with_data_type(i.data_type().clone()))
            }
            (_, DataType::Null) => s.clone(),
            // Same time zone, different unit (e.g. pandas 3 microseconds vs nanoseconds):
            // convert to the stored unit; `cast_to` refuses lossy conversions.
            (DataType::Timestamp(_, a), DataType::Timestamp(_, b)) if a == b => s.clone(),
            _ => return Err(mismatch()),
        };
        fields.push(field);
    }
    let schema = Arc::new(Schema::new_with_metadata(fields, stored.metadata().clone()));
    let batches = incoming
        .batches
        .iter()
        .map(|b| cast_to(b, &schema))
        .collect::<Result<Vec<_>>>()?;
    Ok((
        schema.clone(),
        Frame {
            schema,
            batches,
            has_index: incoming.has_index,
            num_rows: incoming.num_rows,
        },
    ))
}

/// Rebuild `batch` with `schema`, casting columns whose type differs. Timestamp unit
/// conversions must be exact.
pub(crate) fn cast_to(batch: &RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(col, field)| {
            if col.data_type() == field.data_type() {
                return Ok(col.clone());
            }
            let cast = arrow_cast::cast(col, field.data_type())?;
            if matches!(col.data_type(), DataType::Timestamp(_, _))
                && arrow_cast::cast(&cast, col.data_type())?.as_ref() != col.as_ref()
            {
                return Err(QdbError::SchemaMismatch(format!(
                    "column '{}' is stored as {} and the new values would lose precision",
                    field.name(),
                    field.data_type()
                )));
            }
            Ok(cast)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// Positions of data (non-index) columns split into groups of at most `per_group`.
pub(crate) fn column_groups(
    num_fields: usize,
    has_index: bool,
    per_group: usize,
) -> Vec<Vec<usize>> {
    let start = usize::from(has_index);
    let positions: Vec<usize> = (start..num_fields).collect();
    if positions.is_empty() {
        return vec![vec![]];
    }
    positions.chunks(per_group).map(<[usize]>::to_vec).collect()
}

/// The type a column is written with inside one segment. Variable-width columns whose data
/// fits 32-bit offsets (always, in practice, for one segment) are stored with them: half the
/// offset bytes to compress, write and read. Readers cast back to the schema's type.
pub(crate) fn physical(field: &FieldRef, array: &ArrayRef) -> Result<(FieldRef, ArrayRef)> {
    let narrow = match array.data_type() {
        DataType::LargeUtf8 => DataType::Utf8,
        DataType::LargeBinary => DataType::Binary,
        _ => return Ok((field.clone(), array.clone())),
    };
    let data = array.to_data();
    let values = data.buffers().get(1).map_or(0, |b| b.len());
    if values >= i32::MAX as usize {
        return Ok((field.clone(), array.clone()));
    }
    let cast = arrow_cast::cast(array, &narrow)?;
    Ok((
        Arc::new(field.as_ref().clone().with_data_type(narrow)),
        cast,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::TimestampSecondArray;

    #[test]
    fn normalize_checks_unsorted_seconds_timestamps_beyond_nanosecond_range() {
        // Year ~3000 and year ~2500 in seconds both saturate to i64::MAX when scaled to ns;
        // comparing raw ticks detects that the second batch is out of order.
        let schema = Arc::new(Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Second, None),
            false,
        )]));
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(TimestampSecondArray::from(vec![
                32_503_680_000i64,
            ]))],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(TimestampSecondArray::from(vec![
                16_725_225_600i64,
            ]))],
        )
        .unwrap();
        let res = normalize(
            InputTable {
                schema,
                batches: vec![b1, b2],
            },
            Some("ts"),
        );
        assert!(matches!(res, Err(QdbError::UnsortedIndex(_))));
    }
}
