//! A small query engine for one symbol version: the ArcticDB `QueryBuilder` clauses
//! (filter, apply, groupby/agg, resample/agg, head, tail, row_range, date_range).
//!
//! Execution:
//! 1. Leading `row_range`/`head`/`tail` and `date_range` clauses, and conditions on the index
//!    inside leading filters, become read options, so untouched row slices are never fetched.
//! 2. Only columns the query references are read (all of them when it keeps every column).
//! 3. Row slices are fetched in chunks. The leading row-wise clauses (filter, apply,
//!    date_range) run per slice in parallel on the blocking pool; a group-by or resample right
//!    after them consumes each chunk as it arrives, so the input is never held whole.
//! 4. Whatever follows runs on that (already reduced) result.
//!
//! Plan wire format (from the Python `QueryBuilder`): `{"clauses": [...]}` with
//! `{"type": "filter", "expr": E}`, `{"type": "apply", "name": n, "expr": E}`,
//! `{"type": "date_range", "start": ns|null, "end": ns|null}`, `{"type": "head"|"tail", "n": k}`,
//! `{"type": "row_range", "start": i|null, "end": i|null}`,
//! `{"type": "groupby", "column": c, "aggs": [[out, column, fn], ...]}` and
//! `{"type": "resample", "rule_ns": r, "offset_ns": o, "origin": "epoch"|"start"|"end"|
//! "start_day"|"end_day"|{"ts": ns}, "closed": "left"|"right", "label": "left"|"right",
//! "aggs": [...]}`. Expressions `E` are described in [`expr`].

pub(crate) mod agg;
pub(crate) mod expr;

use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, RecordBatch};
use arrow_schema::{Field, Schema, SchemaRef};
use arrow_select::filter::filter_record_batch;
use serde_json::Value as Json;

use crate::error::{QdbError, Result};
use crate::frame;
use crate::library::{AsOf, Library, ReadOptions, ReadPlan, RowRange, Scan, join_error};
use crate::model::VersionRecord;
use agg::{AggFn, AggSpec, Aggregator, Buckets, Keying};
use expr::{CmpOp, Expr, LogicOp, Scalar};

/// Row slices fetched and processed per step.
const CHUNK_SLICES: usize = 32;

#[derive(Debug, Clone)]
enum Origin {
    Epoch,
    Start,
    End,
    StartDay,
    EndDay,
    At(i64),
}

#[derive(Debug, Clone)]
struct Resample {
    rule: i64,
    offset: i64,
    origin: Origin,
    closed_right: bool,
    label_right: bool,
}

#[derive(Debug, Clone)]
enum Clause {
    Filter(Expr),
    Project(String, Expr),
    DateRange(i64, i64),
    Rows(RowRange),
    GroupBy(String, Vec<AggSpec>),
    Resample(Resample, Vec<AggSpec>),
}

impl Clause {
    /// Clauses that map each row slice independently.
    fn rowwise(&self) -> bool {
        matches!(
            self,
            Clause::Filter(_) | Clause::Project(..) | Clause::DateRange(..)
        )
    }
}

/// The result of a query.
#[derive(Debug, Clone)]
pub struct QueryResult {
    pub version: VersionRecord,
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    /// The column that indexes the result: the timeseries index, or the group-by column.
    pub index: Option<String>,
    /// True when the result has the stored columns unchanged (only rows were removed), so
    /// the stored normalization metadata still describes it.
    pub preserves_schema: bool,
    /// Stored position of the first row when only positional clauses selected the rows, so a
    /// RangeIndex result can keep the labels a plain read would give.
    pub first_row: Option<u64>,
}

fn invalid(msg: impl Into<String>) -> QdbError {
    QdbError::InvalidInput(msg.into())
}

/// An optional integer field of a clause (`null` counts as missing).
fn opt_i64(c: &serde_json::Map<String, Json>, key: &str) -> Result<Option<i64>> {
    match c.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| invalid(format!("'{key}' must be an integer or null"))),
    }
}

/// A clause's `aggs`: `[output, column, function]` triples.
fn parse_aggs(c: &serde_json::Map<String, Json>) -> Result<Vec<AggSpec>> {
    let Some(Json::Array(items)) = c.get("aggs") else {
        return Err(invalid("an aggregation clause needs an 'aggs' list"));
    };
    if items.is_empty() {
        return Err(invalid("'aggs' must not be empty"));
    }
    items
        .iter()
        .map(|item| {
            let parts: Option<Vec<&str>> = item
                .as_array()
                .filter(|a| a.len() == 3)
                .map(|a| a.iter().filter_map(Json::as_str).collect());
            match parts.as_deref() {
                Some([out, column, f]) => Ok(AggSpec {
                    out: (*out).to_string(),
                    column: (*column).to_string(),
                    f: AggFn::parse(f)?,
                }),
                _ => Err(invalid(format!(
                    "each aggregation is [output, column, function], got {item}"
                ))),
            }
        })
        .collect()
}

/// `"left"` or `"right"` as `false`/`true`.
fn parse_side(c: &serde_json::Map<String, Json>, key: &str) -> Result<bool> {
    match c.get(key).and_then(Json::as_str) {
        Some("left") => Ok(false),
        Some("right") => Ok(true),
        _ => Err(invalid(format!("'{key}' must be 'left' or 'right'"))),
    }
}

/// Parse and validate a plan (see the module docs for the format).
fn parse_plan(plan: &Json) -> Result<Vec<Clause>> {
    let Some(Json::Array(items)) = plan.get("clauses") else {
        return Err(invalid("a query plan is {\"clauses\": [...]}"));
    };
    items
        .iter()
        .map(|item| {
            let c = item
                .as_object()
                .ok_or_else(|| invalid(format!("expected a clause object, got {item}")))?;
            let s = |k: &str| {
                c.get(k)
                    .and_then(Json::as_str)
                    .map(str::to_string)
                    .ok_or_else(|| invalid(format!("clause needs a string '{k}': {item}")))
            };
            let e = || {
                c.get("expr")
                    .ok_or_else(|| invalid(format!("clause needs an 'expr': {item}")))
                    .and_then(expr::parse)
            };
            Ok(match s("type")?.as_str() {
                "filter" => Clause::Filter(e()?),
                "apply" => Clause::Project(s("name")?, e()?),
                "date_range" => Clause::DateRange(
                    opt_i64(c, "start")?.unwrap_or(i64::MIN),
                    opt_i64(c, "end")?.unwrap_or(i64::MAX),
                ),
                "head" => Clause::Rows(RowRange::Head(opt_i64(c, "n")?.unwrap_or(5))),
                "tail" => Clause::Rows(RowRange::Tail(opt_i64(c, "n")?.unwrap_or(5))),
                "row_range" => Clause::Rows(RowRange::Range {
                    start: opt_i64(c, "start")?,
                    end: opt_i64(c, "end")?,
                }),
                "groupby" => Clause::GroupBy(s("column")?, parse_aggs(c)?),
                "resample" => {
                    let rule = opt_i64(c, "rule_ns")?
                        .filter(|r| *r > 0)
                        .ok_or_else(|| invalid("resample needs a positive 'rule_ns'"))?;
                    let origin = match c.get("origin") {
                        None => Origin::Epoch,
                        Some(Json::Object(m)) if m.contains_key("ts") => Origin::At(
                            m["ts"]
                                .as_i64()
                                .ok_or_else(|| invalid("origin 'ts' must be ns"))?,
                        ),
                        Some(v) => match v.as_str() {
                            Some("epoch") => Origin::Epoch,
                            Some("start") => Origin::Start,
                            Some("end") => Origin::End,
                            Some("start_day") => Origin::StartDay,
                            Some("end_day") => Origin::EndDay,
                            _ => return Err(invalid(format!("unknown resample origin {v}"))),
                        },
                    };
                    Clause::Resample(
                        Resample {
                            rule,
                            offset: opt_i64(c, "offset_ns")?.unwrap_or(0),
                            origin,
                            closed_right: parse_side(c, "closed")?,
                            label_right: parse_side(c, "label")?,
                        },
                        parse_aggs(c)?,
                    )
                }
                other => return Err(invalid(format!("unknown clause type '{other}'"))),
            })
        })
        .collect()
}

/// The inclusive ns range on `index` implied by the conjunction `expr`, if any.
fn index_bounds(expr: &Expr, index: &str) -> Option<(i64, i64)> {
    match expr {
        Expr::Logic(LogicOp::And, a, b) => match (index_bounds(a, index), index_bounds(b, index)) {
            (Some((a0, a1)), Some((b0, b1))) => Some((a0.max(b0), a1.min(b1))),
            (one, None) | (None, one) => one,
        },
        Expr::Cmp(op, a, b) => {
            let (op, ts) = match (a.as_ref(), b.as_ref()) {
                (Expr::Col(c), Expr::Lit(Scalar::Ts(t))) if c == index => (*op, *t),
                (Expr::Lit(Scalar::Ts(t)), Expr::Col(c)) if c == index => (
                    match op {
                        CmpOp::Lt => CmpOp::Gt,
                        CmpOp::Le => CmpOp::Ge,
                        CmpOp::Gt => CmpOp::Lt,
                        CmpOp::Ge => CmpOp::Le,
                        other => *other,
                    },
                    *t,
                ),
                _ => return None,
            };
            match op {
                CmpOp::Eq => Some((ts, ts)),
                CmpOp::Gt => Some((ts.checked_add(1)?, i64::MAX)),
                CmpOp::Ge => Some((ts, i64::MAX)),
                CmpOp::Lt => Some((i64::MIN, ts.checked_sub(1)?)),
                CmpOp::Le => Some((i64::MIN, ts)),
                CmpOp::Ne => None,
            }
        }
        _ => None,
    }
}

fn intersect(range: &mut Option<(i64, i64)>, (lo, hi): (i64, i64)) {
    let (a, b) = range.unwrap_or((i64::MIN, i64::MAX));
    *range = Some((a.max(lo), b.min(hi)));
}

fn column<'b>(batch: &'b RecordBatch, name: &str) -> Result<&'b ArrayRef> {
    batch
        .schema()
        .index_of(name)
        .map(|i| batch.column(i))
        .map_err(|_| invalid(format!("column '{name}' does not exist")))
}

/// Apply one row-wise clause to a batch.
fn rowwise(clause: &Clause, index: Option<&str>, batch: RecordBatch) -> Result<RecordBatch> {
    let len = batch.num_rows();
    Ok(match clause {
        Clause::Filter(e) => {
            let mask = expr::mask(&expr::eval(e, &batch)?, len)?;
            filter_record_batch(&batch, &mask)?
        }
        Clause::DateRange(lo, hi) => {
            let index = index.ok_or_else(|| invalid("date_range needs a timeseries index"))?;
            let ns = frame::index_ns(column(&batch, index)?.as_ref())?;
            let mask = BooleanArray::from_iter(ns.iter().map(|t| Some(lo <= t && t <= hi)));
            filter_record_batch(&batch, &mask)?
        }
        Clause::Project(name, e) => {
            if Some(name.as_str()) == index {
                return Err(invalid(format!(
                    "apply cannot overwrite the index '{name}'"
                )));
            }
            let array = expr::eval(e, &batch)?.broadcast(len)?;
            let field = Arc::new(Field::new(name, array.data_type().clone(), true));
            let schema = batch.schema();
            let mut fields: Vec<_> = schema.fields().iter().cloned().collect();
            let mut columns = batch.columns().to_vec();
            match schema.index_of(name) {
                Ok(i) => {
                    fields[i] = field;
                    columns[i] = array;
                }
                Err(_) => {
                    fields.push(field);
                    columns.push(array);
                }
            }
            RecordBatch::try_new_with_options(
                Arc::new(Schema::new(fields)),
                columns,
                &arrow_array::RecordBatchOptions::new().with_row_count(Some(len)),
            )?
        }
        _ => unreachable!("not a row-wise clause"),
    })
}

/// Apply row-wise `clauses` to a batch in order.
fn rowwise_all(
    clauses: &[Clause],
    index: Option<&str>,
    mut batch: RecordBatch,
) -> Result<RecordBatch> {
    for c in clauses {
        batch = rowwise(c, index, batch)?;
    }
    Ok(batch)
}

/// Split `batches` into up to one contiguous part per core and run `f` on each part in
/// parallel. Results come back in order.
fn parallel_parts<T: Send>(
    batches: Vec<RecordBatch>,
    f: impl Fn(Vec<RecordBatch>) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(batches.len());
    if workers <= 1 {
        return Ok(vec![f(batches)?]);
    }
    let per = batches.len().div_ceil(workers);
    let mut parts: Vec<Vec<RecordBatch>> = Vec::new();
    let mut rest = batches;
    while !rest.is_empty() {
        let tail = rest.split_off(per.min(rest.len()));
        parts.push(std::mem::replace(&mut rest, tail));
    }
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = parts
            .into_iter()
            .map(|part| s.spawn(move || f(part)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    })
}

/// Map batches through row-wise `clauses` in parallel, keeping order.
fn rowwise_parallel(
    clauses: &[Clause],
    index: Option<&str>,
    batches: Vec<RecordBatch>,
) -> Result<Vec<RecordBatch>> {
    if clauses.is_empty() {
        return Ok(batches);
    }
    let parts = parallel_parts(batches, |part| {
        part.into_iter()
            .map(|b| rowwise_all(clauses, index, b))
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}

/// Rows `range` of the concatenation of `batches`, and the position of the first one.
fn take_rows(batches: Vec<RecordBatch>, range: RowRange) -> (Vec<RecordBatch>, u64) {
    let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let (lo, hi) = range.resolve(total as u64);
    let (lo, hi) = (lo as usize, hi as usize);
    let mut out = Vec::new();
    let mut start = 0;
    for b in batches {
        let end = start + b.num_rows();
        let (a, z) = (lo.max(start), hi.min(end));
        if a < z {
            out.push(b.slice(a - start, z - a));
        }
        start = end;
    }
    (out, lo as u64)
}

/// A result in progress: its schema (known even with no rows) and its batches.
struct Frame {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    /// Stored position of the first row while the rows are still a contiguous window of the
    /// symbol (positional clauses only), so a RangeIndex keeps the labels a plain read gives.
    first_row: Option<u64>,
}

enum Sink {
    Collect {
        frame: Frame,
        rows: usize,
        limit: Option<usize>,
    },
    Agg(Aggregator, Option<String>),
}

impl Sink {
    /// Take in one processed batch (an empty one still records the schema).
    fn push(&mut self, batch: RecordBatch) -> Result<()> {
        match self {
            Sink::Collect { frame, rows, .. } => {
                frame.schema = batch.schema();
                if batch.num_rows() > 0 {
                    *rows += batch.num_rows();
                    frame.batches.push(batch);
                }
            }
            Sink::Agg(a, _) => a.update(&batch)?,
        }
        Ok(())
    }

    /// Run row-wise `prefix` over `batches` and take in the results. Aggregation runs one
    /// partial aggregate per core, merged in row order.
    fn consume(
        &mut self,
        prefix: &[Clause],
        index: Option<&str>,
        batches: Vec<RecordBatch>,
    ) -> Result<()> {
        match self {
            Sink::Collect { .. } => {
                for b in rowwise_parallel(prefix, index, batches)? {
                    self.push(b)?;
                }
            }
            Sink::Agg(a, _) => {
                let partials = parallel_parts(batches, |part| {
                    let mut partial = a.fresh();
                    for b in part {
                        partial.update(&rowwise_all(prefix, index, b)?)?;
                    }
                    Ok(partial)
                })?;
                for p in partials {
                    a.merge(p)?;
                }
            }
        }
        Ok(())
    }

    /// Whether a `head(n)` sink already has its rows, so fetching can stop.
    fn satisfied(&self) -> bool {
        matches!(self, Sink::Collect { rows, limit: Some(n), .. } if rows >= n)
    }

    /// The collected rows, or the finished aggregate.
    fn finish(self) -> Result<Frame> {
        Ok(match self {
            Sink::Collect { frame, .. } => frame,
            Sink::Agg(a, _) => {
                let batch = a.finish()?;
                Frame {
                    schema: batch.schema(),
                    batches: vec![batch],
                    first_row: None,
                }
            }
        })
    }
}

/// Context the clauses need beyond the data.
struct Ctx {
    /// The symbol's first and last index values: the resample anchors for `start`, `end`,
    /// `start_day` and `end_day` when the whole symbol reaches the resample.
    span: Option<(i64, i64)>,
}

impl Resample {
    /// Whether the buckets depend on the input's first or last index value.
    fn anchored(&self) -> bool {
        matches!(
            self.origin,
            Origin::Start | Origin::End | Origin::StartDay | Origin::EndDay
        )
    }
}

/// First and last index values (ns) of in-order batches, the anchors pandas and ArcticDB use
/// for the rows that actually reach a resample.
fn data_span(batches: &[RecordBatch], index: &str) -> Result<Option<(i64, i64)>> {
    let mut rows = batches.iter().filter(|b| b.num_rows() > 0);
    let (Some(first), Some(last)) = (rows.next(), batches.iter().rfind(|b| b.num_rows() > 0))
    else {
        return Ok(None);
    };
    let head = frame::index_ns(column(first, index)?.slice(0, 1).as_ref())?;
    let tail = frame::index_ns(column(last, index)?.slice(last.num_rows() - 1, 1).as_ref())?;
    Ok(Some((head[0], tail[0])))
}

/// The aggregator for a group-by or resample clause, and the output's index column.
fn aggregator(
    clause: &Clause,
    index: Option<&str>,
    ctx: &Ctx,
) -> Result<(Aggregator, Option<String>)> {
    // The output is the key column then one column per aggregation: names must be distinct,
    // or the result (and which column is its index) would be ambiguous.
    let (key, aggs) = match clause {
        Clause::GroupBy(column, aggs) => (Some(column.as_str()), aggs),
        Clause::Resample(_, aggs) => (index, aggs),
        _ => unreachable!("not an aggregation clause"),
    };
    let mut seen: Vec<&str> = key.into_iter().collect();
    for spec in aggs {
        if seen.contains(&spec.out.as_str()) {
            return Err(invalid(format!(
                "aggregation output '{}' clashes with the key or another output; rename it",
                spec.out
            )));
        }
        seen.push(&spec.out);
    }
    Ok(match clause {
        Clause::GroupBy(column, aggs) => (
            Aggregator::new(Keying::Column(column.clone()), aggs.clone()),
            Some(column.clone()),
        ),
        Clause::Resample(r, aggs) => {
            let index = index.ok_or_else(|| invalid("resample needs a timeseries index"))?;
            let (first, last) = ctx.span.unwrap_or((0, 0));
            let origin = match r.origin {
                Origin::Epoch => 0,
                Origin::At(t) => t,
                Origin::Start => first,
                Origin::End => last,
                Origin::StartDay => agg::floor_day(first),
                Origin::EndDay => agg::ceil_day(last),
            };
            let buckets = Buckets {
                index: index.to_string(),
                rule: r.rule,
                origin: origin.wrapping_add(r.offset),
                closed_right: r.closed_right,
                label_right: r.label_right,
            };
            (
                Aggregator::new(Keying::Buckets(buckets), aggs.clone()),
                Some(index.to_string()),
            )
        }
        _ => unreachable!("not an aggregation clause"),
    })
}

/// Run `clauses` over an in-memory frame. Returns the frame and its index column.
fn run_clauses(
    clauses: &[Clause],
    mut index: Option<String>,
    mut frame: Frame,
    ctx: &Ctx,
) -> Result<(Frame, Option<String>)> {
    for clause in clauses {
        // An empty input still has to produce the right output schema.
        let input = if frame.batches.is_empty() {
            vec![RecordBatch::new_empty(frame.schema.clone())]
        } else {
            std::mem::take(&mut frame.batches)
        };
        match clause {
            Clause::Rows(r) => {
                let (rows, lo) = take_rows(input, *r);
                frame.batches = rows;
                frame.first_row = frame.first_row.map(|f| f + lo);
            }
            Clause::GroupBy(..) | Clause::Resample(..) => {
                // An anchored resample here sees narrowed (or aggregated) rows: anchor on them.
                let local;
                let ctx = match (clause, index.as_deref()) {
                    (Clause::Resample(r, _), Some(ix)) if r.anchored() => {
                        local = Ctx {
                            span: data_span(&input, ix)?,
                        };
                        &local
                    }
                    _ => ctx,
                };
                let (a, new_index) = aggregator(clause, index.as_deref(), ctx)?;
                let mut sink = Sink::Agg(a, None);
                // Seed with an empty batch so an empty input still yields the right schema.
                sink.push(RecordBatch::new_empty(frame.schema.clone()))?;
                sink.consume(&[], index.as_deref(), input)?;
                frame = sink.finish()?;
                index = new_index;
            }
            _ => {
                if !matches!(clause, Clause::Project(..)) {
                    frame.first_row = None; // filters renumber, as in ArcticDB
                }
                let out = rowwise_parallel(std::slice::from_ref(clause), index.as_deref(), input)?;
                frame.schema = out[0].schema();
                frame.batches = out.into_iter().filter(|b| b.num_rows() > 0).collect();
            }
        }
    }
    Ok((frame, index))
}

/// Run `f` on the blocking pool.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(f).await.map_err(join_error)?
}

/// Position of the first group-by or resample.
fn first_aggregation(clauses: &[Clause]) -> Option<usize> {
    clauses
        .iter()
        .position(|c| matches!(c, Clause::GroupBy(..) | Clause::Resample(..)))
}

/// Whether the first aggregation is a resample anchored on the first/last row that clauses
/// before it can narrow: it needs the rows they leave, so it runs on the collected input
/// instead of streaming (see `run_clauses`).
fn anchors_on_data(clauses: &[Clause]) -> bool {
    first_aggregation(clauses).is_some_and(|i| {
        matches!(&clauses[i], Clause::Resample(r, _) if r.anchored())
            && clauses[..i].iter().any(|c| {
                matches!(
                    c,
                    Clause::Filter(_) | Clause::Rows(_) | Clause::DateRange(..)
                )
            })
    })
}

/// Push the leading clauses into the read. Returns the clauses still to run (leading
/// filters stay: only their index bounds are pushed), the row range and the date range.
fn push_down(
    clauses: &[Clause],
    index: Option<&str>,
) -> (Vec<Clause>, Option<RowRange>, Option<(i64, i64)>) {
    let mut remaining = Vec::with_capacity(clauses.len());
    let mut row_range = None;
    let mut date_range = None;
    let mut leading = true;
    for (i, clause) in clauses.iter().enumerate() {
        match clause {
            Clause::Rows(r) if i == 0 => row_range = Some(*r),
            Clause::DateRange(lo, hi) if leading && index.is_some() => {
                intersect(&mut date_range, (*lo, *hi));
            }
            Clause::Filter(e) if leading => {
                if let Some(bounds) = index.and_then(|ix| index_bounds(e, ix)) {
                    intersect(&mut date_range, bounds);
                }
                remaining.push(clause.clone());
            }
            _ => {
                leading = false;
                remaining.push(clause.clone());
            }
        }
    }
    (remaining, row_range, date_range)
}

/// The stored columns, other than the index, a query reads: those the clauses up to the
/// first aggregation (at `first_agg`) reference and, without one, `columns` (or all of them).
fn read_columns(
    remaining: &[Clause],
    first_agg: Option<usize>,
    columns: Option<&[String]>,
    stored: &[String],
    index: Option<&str>,
) -> Vec<String> {
    let mut wanted: Vec<String> = match (first_agg, columns) {
        (Some(_), _) => Vec::new(),
        (None, Some(c)) => c.to_vec(),
        (None, None) => stored.to_vec(),
    };
    let upto = first_agg.map_or(remaining.len(), |i| i + 1);
    for clause in &remaining[..upto] {
        match clause {
            Clause::Filter(e) | Clause::Project(_, e) => e.columns(&mut wanted),
            Clause::GroupBy(c, aggs) => {
                wanted.push(c.clone());
                wanted.extend(aggs.iter().map(|a| a.column.clone()));
            }
            Clause::Resample(_, aggs) => wanted.extend(aggs.iter().map(|a| a.column.clone())),
            _ => {}
        }
    }
    stored
        .iter()
        .filter(|c| wanted.contains(c) && Some(c.as_str()) != index)
        .cloned()
        .collect()
}

/// The sink for the clauses `after` the streamed row-wise prefix, and the clauses left to run
/// on its result.
fn sink_for<'c>(
    after: &'c [Clause],
    anchor_on_data: bool,
    index: Option<&str>,
    ctx: &Ctx,
    schema: &SchemaRef,
) -> Result<(Sink, &'c [Clause])> {
    if let Some(c @ (Clause::GroupBy(..) | Clause::Resample(..))) = after.first()
        && !anchor_on_data
    {
        let (a, new_index) = aggregator(c, index, ctx)?;
        return Ok((Sink::Agg(a, new_index), &after[1..]));
    }
    let limit = match after.first() {
        Some(Clause::Rows(RowRange::Head(n))) if *n >= 0 => Some(*n as usize),
        _ => None,
    };
    let frame = Frame {
        schema: schema.clone(),
        batches: Vec::new(),
        first_row: None,
    };
    let sink = Sink::Collect {
        frame,
        rows: 0,
        limit,
    };
    Ok((sink, after))
}

/// Keep the columns `names` of `frame` (those that exist), in that order.
fn select<'n>(frame: &mut Frame, names: impl Iterator<Item = &'n String>) -> Result<()> {
    let mut keep: Vec<usize> = Vec::new();
    for name in names {
        if let Ok(i) = frame.schema.index_of(name)
            && !keep.contains(&i)
        {
            keep.push(i);
        }
    }
    frame.schema = Arc::new(frame.schema.project(&keep)?);
    frame.batches = frame
        .batches
        .iter()
        .map(|b| b.project(&keep))
        .collect::<std::result::Result<_, _>>()?;
    Ok(())
}

/// Stream the planned row slices through the row-wise `prefix` into `sink`, until it is
/// satisfied. Returns the sink, the version read and the position in the symbol of the first
/// row fetched (of the planned window when nothing was).
async fn stream(
    library: Library,
    plan: ReadPlan,
    prefix: Arc<Vec<Clause>>,
    index: Option<String>,
    mut sink: Sink,
) -> Result<(Sink, VersionRecord, u64)> {
    // Seed the sink with an empty batch so schemas are known even if nothing matches.
    let empty = RecordBatch::new_empty(plan.schema.clone());
    let (p, ix) = (prefix.clone(), index.clone());
    sink = blocking(move || {
        sink.push(rowwise_all(&p, ix.as_deref(), empty)?)?;
        Ok(sink)
    })
    .await?;
    let window_start = plan.rows.0;
    let mut scan = Scan::new(library, plan, CHUNK_SLICES);
    let mut first_row = None;
    while let Some(fetched) = scan.next_chunk().await? {
        first_row = first_row.or(fetched.first_row);
        let (p, ix) = (prefix.clone(), index.clone());
        sink = blocking(move || {
            sink.consume(&p, ix.as_deref(), fetched.batches)?;
            Ok(sink)
        })
        .await?;
        if sink.satisfied() {
            break;
        }
    }
    Ok((
        sink,
        scan.version().clone(),
        first_row.unwrap_or(window_start),
    ))
}

impl Library {
    /// Run a query plan (see the module docs) against one version of `symbol`.
    ///
    /// `columns` limits the output columns of a query without aggregation, as in `read`.
    pub async fn query(
        &self,
        symbol: &str,
        as_of: &AsOf,
        plan: &Json,
        columns: Option<&[String]>,
    ) -> Result<QueryResult> {
        let clauses = parse_plan(plan)?;
        let version = self.resolve(symbol, as_of).await?;
        let (index_record, schema) = self.load_index(&version.index_key).await?;
        let index = index_record.index_column.clone();
        let stored: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
        if let Some(columns) = columns
            && let Some(bad) = columns.iter().find(|c| !stored.contains(c))
        {
            return Err(invalid(format!(
                "column '{bad}' does not exist in '{symbol}'"
            )));
        }
        let (remaining, row_range, date_range) = push_down(&clauses, index.as_deref());
        let first_agg = first_aggregation(&remaining);
        let span = match (index_record.segments.first(), index_record.segments.last()) {
            (Some(a), Some(b)) => a.index_start.zip(b.index_end),
            _ => None,
        };
        let ctx = Ctx { span };
        let options = ReadOptions {
            as_of: AsOf::Version(version.version),
            columns: Some(read_columns(
                &remaining,
                first_agg,
                columns,
                &stored,
                index.as_deref(),
            )),
            date_range,
            row_range,
            allow_views: false,
        };
        let plan = self.make_plan(symbol, version, index_record, schema, &options)?;

        // Stream: row-wise prefix per slice, then collect or aggregate.
        let n_prefix = remaining.iter().take_while(|c| c.rowwise()).count();
        let prefix: Arc<Vec<Clause>> = Arc::new(remaining[..n_prefix].to_vec());
        let (sink, tail) = sink_for(
            &remaining[n_prefix..],
            anchors_on_data(&clauses),
            index.as_deref(),
            &ctx,
            &plan.schema,
        )?;
        let index_after = match &sink {
            Sink::Agg(_, new_index) => new_index.clone(),
            Sink::Collect { .. } => index.clone(),
        };

        let (sink, version, window_start) =
            stream(self.clone(), plan, prefix.clone(), index.clone(), sink).await?;

        let tail = tail.to_vec();
        // Output of a query without aggregation limited to `columns`: the index, the
        // requested columns in the caller's order (as `read`), then columns made by apply.
        let output: Option<Vec<String>> = match (first_agg, columns) {
            (None, Some(c)) => Some(
                c.iter()
                    .cloned()
                    .chain(remaining.iter().filter_map(|c| match c {
                        Clause::Project(n, _) => Some(n.clone()),
                        _ => None,
                    }))
                    .collect(),
            ),
            _ => None,
        };
        // Collected rows that no filter touched are a contiguous window of the symbol.
        let window = matches!(sink, Sink::Collect { .. })
            && !prefix
                .iter()
                .any(|c| matches!(c, Clause::Filter(_) | Clause::DateRange(..)));
        let (frame, index_out) = blocking(move || {
            let mut input = sink.finish()?;
            if window {
                input.first_row = Some(window_start);
            }
            let (mut frame, index_out) = run_clauses(&tail, index_after, input, &ctx)?;
            if let Some(output) = output {
                select(&mut frame, index_out.iter().chain(&output))?;
            }
            Ok((frame, index_out))
        })
        .await?;

        let preserves_schema = !remaining.iter().any(|c| {
            matches!(
                c,
                Clause::Project(..) | Clause::GroupBy(..) | Clause::Resample(..)
            )
        });
        Ok(QueryResult {
            version,
            schema: frame.schema,
            batches: frame.batches,
            index: index_out,
            preserves_schema,
            first_row: frame.first_row,
        })
    }
}
