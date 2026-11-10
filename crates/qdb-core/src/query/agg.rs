//! Group-by and resample aggregation, fed one batch at a time so the input never has to be
//! held in memory. Missing values and NaN are skipped, as in pandas and ArcticDB.
//!
//! Values are widened to i64 / u64 / f64 while aggregating (one code path per width, not per
//! Arrow type) and min/max/first/last are cast back to the input type at the end.

/// Group lookups hash every row; SipHash's DoS resistance buys nothing here.
type HashMap<K, V> = std::collections::HashMap<K, V, ahash::RandomState>;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{ArrowPrimitiveType, Float64Type, Int64Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, Int64Array, PrimitiveArray, RecordBatch, StringArray, UInt64Array,
};
use arrow_cast::cast;
use arrow_schema::{DataType, Field, Schema, TimeUnit};

use crate::error::{QdbError, Result};
use crate::frame;

const DAY_NS: i64 = 86_400_000_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AggFn {
    Sum,
    Mean,
    Min,
    Max,
    Count,
    First,
    Last,
}

impl AggFn {
    /// Parse an aggregation name as sent by the Python builder.
    pub(crate) fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "sum" => Self::Sum,
            "mean" => Self::Mean,
            "min" => Self::Min,
            "max" => Self::Max,
            "count" => Self::Count,
            "first" => Self::First,
            "last" => Self::Last,
            other => {
                return Err(QdbError::InvalidInput(format!(
                    "unknown aggregation '{other}' (expected sum, mean, min, max, count, first or last)"
                )));
            }
        })
    }

    /// The wire name, for error messages.
    fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Min => "min",
            Self::Max => "max",
            Self::Count => "count",
            Self::First => "first",
            Self::Last => "last",
        }
    }
}

/// One output column: `out = f(column)`.
#[derive(Debug, Clone)]
pub(crate) struct AggSpec {
    pub out: String,
    pub column: String,
    pub f: AggFn,
}

/// Time buckets on the index: `[origin + k*rule, origin + (k+1)*rule)` (or right-closed).
#[derive(Debug, Clone)]
pub(crate) struct Buckets {
    pub index: String,
    pub rule: i64,
    /// Bucket anchor in ns, offset included.
    pub origin: i64,
    pub closed_right: bool,
    pub label_right: bool,
}

impl Buckets {
    /// The label (left or right edge) of the bucket holding `t` ns.
    fn label(&self, t: i64) -> i64 {
        let (rel, rule) = (
            i128::from(t) - i128::from(self.origin),
            i128::from(self.rule),
        );
        let k = if self.closed_right {
            -(-rel).div_euclid(rule) - 1
        } else {
            rel.div_euclid(rule)
        };
        let start = i128::from(self.origin) + k * rule;
        let label = if self.label_right {
            start + rule
        } else {
            start
        };
        label.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }
}

/// Midnight at or before `t`.
pub(crate) fn floor_day(t: i64) -> i64 {
    t.div_euclid(DAY_NS) * DAY_NS
}

/// Midnight at or after `t`.
pub(crate) fn ceil_day(t: i64) -> i64 {
    let f = floor_day(t);
    if f == t { t } else { f.saturating_add(DAY_NS) }
}

#[derive(Debug, Clone)]
pub(crate) enum Keying {
    Column(String),
    Buckets(Buckets),
}

impl Keying {
    /// The output's key (and index) column.
    pub(crate) fn key_name(&self) -> &str {
        match self {
            Keying::Column(c) => c,
            Keying::Buckets(b) => &b.index,
        }
    }
}

enum Keys {
    Int(HashMap<i64, u32>, Vec<i64>),
    UInt(HashMap<u64, u32>, Vec<u64>),
    Str(HashMap<String, u32>, Vec<String>),
}

impl Keys {
    /// Number of groups seen so far.
    fn len(&self) -> usize {
        match self {
            Keys::Int(_, k) => k.len(),
            Keys::UInt(_, k) => k.len(),
            Keys::Str(_, k) => k.len(),
        }
    }

    /// Group positions in ascending key order.
    fn order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.len()).collect();
        match self {
            Keys::Int(_, k) => order.sort_unstable_by_key(|&i| k[i]),
            Keys::UInt(_, k) => order.sort_unstable_by_key(|&i| k[i]),
            Keys::Str(_, k) => order.sort_unstable_by(|&a, &b| k[a].cmp(&k[b])),
        }
        order
    }
}

fn gid<K: std::hash::Hash + Eq + Clone>(map: &mut HashMap<K, u32>, keys: &mut Vec<K>, k: K) -> u32 {
    *map.entry(k).or_insert_with_key(|k| {
        keys.push(k.clone());
        (keys.len() - 1) as u32
    })
}

/// Rows whose key is missing belong to no group.
const NO_GROUP: u32 = u32::MAX;

/// A width values are aggregated in.
trait Wide: Copy + PartialOrd + Default + Send + 'static {
    type A: ArrowPrimitiveType<Native = Self>;
    fn plus(self, o: Self) -> Self;
    fn missing(self) -> bool;
    /// Exact running sum for integers, float sum for floats (for means).
    fn int(self) -> Option<i128>;
    fn float(self) -> f64;
}

impl Wide for i64 {
    type A = Int64Type;
    fn plus(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    fn missing(self) -> bool {
        false
    }
    fn int(self) -> Option<i128> {
        Some(i128::from(self))
    }
    fn float(self) -> f64 {
        self as f64
    }
}

impl Wide for u64 {
    type A = UInt64Type;
    fn plus(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    fn missing(self) -> bool {
        false
    }
    fn int(self) -> Option<i128> {
        Some(i128::from(self))
    }
    fn float(self) -> f64 {
        self as f64
    }
}

impl Wide for f64 {
    type A = Float64Type;
    fn plus(self, o: Self) -> Self {
        self + o
    }
    fn missing(self) -> bool {
        self.is_nan()
    }
    fn int(self) -> Option<i128> {
        None
    }
    fn float(self) -> f64 {
        self
    }
}

struct Num<T: Wide> {
    f: AggFn,
    /// The type min/max/first/last (and a timestamp mean) are returned in.
    out: DataType,
    vals: Vec<T>,
    has: Vec<bool>,
    n: Vec<u64>,
    isum: Vec<i128>,
    fsum: Vec<f64>,
}

impl<T: Wide> Num<T> {
    fn new(f: AggFn, out: DataType) -> Self {
        Self {
            f,
            out,
            vals: Vec::new(),
            has: Vec::new(),
            n: Vec::new(),
            isum: Vec::new(),
            fsum: Vec::new(),
        }
    }

    /// Accumulate one batch; `gids[i]` is row `i`'s group (`NO_GROUP` to skip it).
    fn update(&mut self, gids: &[u32], values: &PrimitiveArray<T::A>, groups: usize) {
        self.vals.resize(groups, T::default());
        self.has.resize(groups, false);
        if self.f == AggFn::Mean {
            self.n.resize(groups, 0);
            self.isum.resize(groups, 0);
            self.fsum.resize(groups, 0.0);
        }
        for (&g, v) in gids.iter().zip(values.iter()) {
            let (g, Some(v)) = (g as usize, v) else {
                continue;
            };
            if g == NO_GROUP as usize || v.missing() {
                continue;
            }
            match self.f {
                AggFn::Sum => self.vals[g] = self.vals[g].plus(v),
                AggFn::Mean => {
                    self.n[g] += 1;
                    match v.int() {
                        Some(i) => self.isum[g] += i,
                        None => self.fsum[g] += v.float(),
                    }
                }
                // NaN never gets here, so the order is total.
                AggFn::Min if self.has[g] && v >= self.vals[g] => {}
                AggFn::Max if self.has[g] && v <= self.vals[g] => {}
                AggFn::First if self.has[g] => {}
                _ => self.vals[g] = v,
            }
            self.has[g] = true;
        }
    }

    /// Fold in `o`, which saw later rows; `remap[og]` is `o`'s group `og` here.
    fn merge(&mut self, o: &Num<T>, remap: &[u32], groups: usize) {
        self.vals.resize(groups, T::default());
        self.has.resize(groups, false);
        if self.f == AggFn::Mean {
            self.n.resize(groups, 0);
            self.isum.resize(groups, 0);
            self.fsum.resize(groups, 0.0);
        }
        for (og, &g) in remap.iter().enumerate() {
            if !o.has.get(og).copied().unwrap_or(false) {
                continue;
            }
            let (g, v) = (g as usize, o.vals[og]);
            match self.f {
                AggFn::Sum => self.vals[g] = self.vals[g].plus(v),
                AggFn::Mean => {
                    self.n[g] += o.n[og];
                    self.isum[g] += o.isum[og];
                    self.fsum[g] += o.fsum[og];
                }
                AggFn::Min if self.has[g] && v >= self.vals[g] => {}
                AggFn::Max if self.has[g] && v <= self.vals[g] => {}
                AggFn::First if self.has[g] => {}
                _ => self.vals[g] = v,
            }
            self.has[g] = true;
        }
    }

    /// One value per group, in `order`, in the aggregation's output type.
    fn finish(&self, order: &[usize]) -> Result<ArrayRef> {
        Ok(match self.f {
            AggFn::Sum => Arc::new(PrimitiveArray::<T::A>::from_iter_values(
                order.iter().map(|&g| self.vals[g]),
            )),
            AggFn::Mean => {
                let is_int = T::default().int().is_some();
                if matches!(self.out, DataType::Timestamp(..)) {
                    let mean = Int64Array::from_iter(order.iter().map(|&g| {
                        (self.n[g] > 0).then(|| (self.isum[g] / i128::from(self.n[g])) as i64)
                    }));
                    cast(&mean, &self.out)?
                } else {
                    Arc::new(arrow_array::Float64Array::from_iter(order.iter().map(
                        |&g| {
                            (self.n[g] > 0).then(|| {
                                let sum = if is_int {
                                    self.isum[g] as f64
                                } else {
                                    self.fsum[g]
                                };
                                sum / self.n[g] as f64
                            })
                        },
                    )))
                }
            }
            _ => {
                let picked = PrimitiveArray::<T::A>::from_iter(
                    order.iter().map(|&g| self.has[g].then_some(self.vals[g])),
                );
                cast(&picked, &self.out)?
            }
        })
    }
}

enum Acc {
    Count(Vec<u64>),
    I(Num<i64>),
    U(Num<u64>),
    F(Num<f64>),
    Str {
        first: bool,
        vals: Vec<Option<String>>,
    },
}

/// The error for an aggregation a column type does not support.
fn unsupported(f: AggFn, column: &str, dt: &DataType) -> QdbError {
    QdbError::InvalidInput(format!(
        "aggregation '{}' is not supported for column '{column}' of type {dt}",
        f.name()
    ))
}

impl Acc {
    /// An accumulator for `f` over a column of type `dt` (rejects unsupported pairs).
    fn new(f: AggFn, column: &str, dt: &DataType) -> Result<Self> {
        use DataType::*;
        if f == AggFn::Count {
            return Ok(Acc::Count(Vec::new()));
        }
        Ok(match dt {
            Utf8 | LargeUtf8 | Utf8View => match f {
                AggFn::First | AggFn::Last => Acc::Str {
                    first: f == AggFn::First,
                    vals: Vec::new(),
                },
                _ => return Err(unsupported(f, column, dt)),
            },
            Timestamp(..) if f == AggFn::Sum => return Err(unsupported(f, column, dt)),
            Int8 | Int16 | Int32 | Int64 | Timestamp(..) => {
                let out = if f == AggFn::Sum { Int64 } else { dt.clone() };
                Acc::I(Num::new(f, out))
            }
            UInt8 | UInt16 | UInt32 | UInt64 | Boolean => {
                let out = if f == AggFn::Sum { UInt64 } else { dt.clone() };
                Acc::U(Num::new(f, out))
            }
            Float16 | Float32 | Float64 => {
                let out = if f == AggFn::Sum { Float64 } else { dt.clone() };
                Acc::F(Num::new(f, out))
            }
            _ => return Err(unsupported(f, column, dt)),
        })
    }

    /// Accumulate one batch's column, widened to the accumulator's width.
    fn update(&mut self, gids: &[u32], col: &ArrayRef, groups: usize) -> Result<()> {
        match self {
            Acc::Count(n) => {
                n.resize(groups, 0);
                let nan = match col.data_type() {
                    DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                        Some(cast(col, &DataType::Float64)?)
                    }
                    _ => None,
                };
                let floats = nan.as_ref().map(|a| a.as_primitive::<Float64Type>());
                for (i, &g) in gids.iter().enumerate() {
                    let valid = col.is_valid(i) && floats.is_none_or(|f| !f.value(i).is_nan());
                    if g != NO_GROUP && valid {
                        n[g as usize] += 1;
                    }
                }
            }
            Acc::I(a) => a.update(gids, cast(col, &DataType::Int64)?.as_primitive(), groups),
            Acc::U(a) => a.update(gids, cast(col, &DataType::UInt64)?.as_primitive(), groups),
            Acc::F(a) => a.update(gids, cast(col, &DataType::Float64)?.as_primitive(), groups),
            Acc::Str { first, vals } => {
                vals.resize(groups, None);
                // Read the strings in place; `last` reuses the slot's buffer.
                for (&g, s) in gids.iter().zip(super::expr::strings(col.as_ref())?) {
                    if let (true, Some(s)) = (g != NO_GROUP, s) {
                        match &mut vals[g as usize] {
                            Some(v) if !*first => {
                                v.clear();
                                v.push_str(s);
                            }
                            slot @ None => *slot = Some(s.to_string()),
                            Some(_) => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Fold in a partial accumulator over later rows (`remap` maps its groups to ours).
    fn merge(&mut self, other: &Acc, remap: &[u32], groups: usize) {
        match (self, other) {
            (Acc::Count(n), Acc::Count(o)) => {
                n.resize(groups, 0);
                for (og, &g) in remap.iter().enumerate() {
                    n[g as usize] += o.get(og).copied().unwrap_or(0);
                }
            }
            (Acc::I(a), Acc::I(b)) => a.merge(b, remap, groups),
            (Acc::U(a), Acc::U(b)) => a.merge(b, remap, groups),
            (Acc::F(a), Acc::F(b)) => a.merge(b, remap, groups),
            (Acc::Str { first, vals }, Acc::Str { vals: o, .. }) => {
                vals.resize(groups, None);
                for (og, &g) in remap.iter().enumerate() {
                    if let Some(Some(v)) = o.get(og) {
                        let slot = &mut vals[g as usize];
                        if !*first || slot.is_none() {
                            *slot = Some(v.clone());
                        }
                    }
                }
            }
            _ => unreachable!("partial aggregates of one query share their types"),
        }
    }

    /// One value per group, in `order`; first/last of strings keep the input type.
    fn finish(&self, order: &[usize], input: &DataType) -> Result<ArrayRef> {
        Ok(match self {
            Acc::Count(n) => Arc::new(UInt64Array::from_iter_values(order.iter().map(|&g| n[g]))),
            Acc::I(a) => a.finish(order)?,
            Acc::U(a) => a.finish(order)?,
            Acc::F(a) => a.finish(order)?,
            Acc::Str { vals, .. } => {
                let s = StringArray::from_iter(order.iter().map(|&g| vals[g].as_deref()));
                cast(&s, input)?
            }
        })
    }
}

/// Streams batches into per-group accumulators.
pub(crate) struct Aggregator {
    keying: Keying,
    specs: Vec<AggSpec>,
    keys: Option<Keys>,
    key_type: Option<DataType>,
    accs: Vec<Option<(Acc, DataType)>>,
}

impl Aggregator {
    pub(crate) fn new(keying: Keying, specs: Vec<AggSpec>) -> Self {
        let accs = specs.iter().map(|_| None).collect();
        Self {
            keying,
            specs,
            keys: None,
            key_type: None,
            accs,
        }
    }

    fn column<'b>(batch: &'b RecordBatch, name: &str) -> Result<&'b ArrayRef> {
        batch
            .schema()
            .index_of(name)
            .map(|i| batch.column(i))
            .map_err(|_| QdbError::InvalidInput(format!("column '{name}' does not exist")))
    }

    /// Each row's group, adding new keys; rows with a missing key get `NO_GROUP`.
    fn group_ids(&mut self, batch: &RecordBatch) -> Result<Vec<u32>> {
        let col = Self::column(batch, self.keying.key_name())?;
        let dt = col.data_type().clone();
        self.key_type.get_or_insert_with(|| dt.clone());
        if let Keying::Buckets(b) = &self.keying {
            let ns = frame::index_ns(col.as_ref())?;
            let Keys::Int(map, keys) = self
                .keys
                .get_or_insert_with(|| Keys::Int(HashMap::default(), Vec::new()))
            else {
                unreachable!("buckets use integer keys")
            };
            // The index is sorted, so rows arrive in runs of one bucket: compute the label and
            // look up the group once per run, not once per row.
            let rule = i128::from(b.rule);
            let mut run: Option<(i128, i128, u32)> = None; // bucket start, end, group
            return Ok(ns
                .iter()
                .map(|&t| {
                    let t128 = i128::from(t);
                    if let Some((lo, hi, g)) = run {
                        let inside = if b.closed_right {
                            lo < t128 && t128 <= hi
                        } else {
                            lo <= t128 && t128 < hi
                        };
                        if inside {
                            return g;
                        }
                    }
                    let label = b.label(t);
                    let start = i128::from(label) - if b.label_right { rule } else { 0 };
                    let g = gid(map, keys, label);
                    run = Some((start, start + rule, g));
                    g
                })
                .collect());
        }
        use DataType::*;
        let gids = match dt {
            Utf8 | LargeUtf8 | Utf8View => {
                let keys = self
                    .keys
                    .get_or_insert_with(|| Keys::Str(HashMap::default(), Vec::new()));
                let Keys::Str(map, keys) = keys else {
                    unreachable!("key type is fixed by the first batch")
                };
                // Look up by &str; allocate a String only for a new group.
                super::expr::strings(col.as_ref())?
                    .map(|s| {
                        s.map_or(NO_GROUP, |s| match map.get(s) {
                            Some(&g) => g,
                            None => gid(map, keys, s.to_string()),
                        })
                    })
                    .collect()
            }
            UInt64 => {
                let keys = self
                    .keys
                    .get_or_insert_with(|| Keys::UInt(HashMap::default(), Vec::new()));
                let Keys::UInt(map, keys) = keys else {
                    unreachable!("key type is fixed by the first batch")
                };
                col.as_primitive::<UInt64Type>()
                    .iter()
                    .map(|v| v.map_or(NO_GROUP, |v| gid(map, keys, v)))
                    .collect()
            }
            Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | Boolean | Timestamp(..)
            | Date32 | Date64 => {
                let keys = self
                    .keys
                    .get_or_insert_with(|| Keys::Int(HashMap::default(), Vec::new()));
                let Keys::Int(map, keys) = keys else {
                    unreachable!("key type is fixed by the first batch")
                };
                let ints = cast(col, &Int64)?;
                ints.as_primitive::<Int64Type>()
                    .iter()
                    .map(|v| v.map_or(NO_GROUP, |v| gid(map, keys, v)))
                    .collect()
            }
            other => {
                return Err(QdbError::InvalidInput(format!(
                    "cannot group by column '{}' of type {other}",
                    self.keying.key_name()
                )));
            }
        };
        Ok(gids)
    }

    /// An empty aggregator with the same keys and aggregations, for a partial result.
    pub(crate) fn fresh(&self) -> Self {
        Self::new(self.keying.clone(), self.specs.clone())
    }

    /// Fold in a partial aggregate over later rows.
    pub(crate) fn merge(&mut self, other: Aggregator) -> Result<()> {
        let Some(theirs) = other.keys else {
            return Ok(()); // saw no rows
        };
        self.key_type
            .get_or_insert_with(|| other.key_type.clone().unwrap_or(DataType::Int64));
        let ours = self.keys.get_or_insert_with(|| match &theirs {
            Keys::Int(..) => Keys::Int(HashMap::default(), Vec::new()),
            Keys::UInt(..) => Keys::UInt(HashMap::default(), Vec::new()),
            Keys::Str(..) => Keys::Str(HashMap::default(), Vec::new()),
        });
        let remap: Vec<u32> = match (ours, &theirs) {
            (Keys::Int(map, keys), Keys::Int(_, k)) => {
                k.iter().map(|&k| gid(map, keys, k)).collect()
            }
            (Keys::UInt(map, keys), Keys::UInt(_, k)) => {
                k.iter().map(|&k| gid(map, keys, k)).collect()
            }
            (Keys::Str(map, keys), Keys::Str(_, k)) => {
                k.iter().map(|k| gid(map, keys, k.clone())).collect()
            }
            _ => unreachable!("partial aggregates of one query share their key type"),
        };
        let groups = self.keys.as_ref().map_or(0, Keys::len);
        for ((spec, slot), theirs) in self.specs.iter().zip(self.accs.iter_mut()).zip(other.accs) {
            let Some((acc, dt)) = theirs else { continue };
            if slot.is_none() {
                *slot = Some((Acc::new(spec.f, &spec.column, &dt)?, dt));
            }
            let (ours, _) = slot.as_mut().expect("set above");
            ours.merge(&acc, &remap, groups);
        }
        Ok(())
    }

    /// Accumulate one batch into every aggregation.
    pub(crate) fn update(&mut self, batch: &RecordBatch) -> Result<()> {
        let gids = self.group_ids(batch)?;
        let groups = self.keys.as_ref().map_or(0, Keys::len);
        for (spec, slot) in self.specs.iter().zip(self.accs.iter_mut()) {
            let col = Self::column(batch, &spec.column)?;
            if slot.is_none() {
                *slot = Some((
                    Acc::new(spec.f, &spec.column, col.data_type())?,
                    col.data_type().clone(),
                ));
            }
            let (acc, _) = slot.as_mut().expect("set above");
            acc.update(&gids, col, groups)?;
        }
        Ok(())
    }

    /// One batch: the key column (ascending), then one column per aggregation.
    pub(crate) fn finish(self) -> Result<RecordBatch> {
        let keys = self
            .keys
            .unwrap_or(Keys::Int(HashMap::default(), Vec::new()));
        let order = keys.order();
        let key_type = self.key_type.unwrap_or(DataType::Int64);
        let key_array: ArrayRef = match &keys {
            Keys::Int(_, k) => {
                let mut values: Vec<i64> = order.iter().map(|&i| k[i]).collect();
                if let (Keying::Buckets(_), DataType::Timestamp(unit, _)) =
                    (&self.keying, &key_type)
                {
                    let factor = match unit {
                        TimeUnit::Second => 1_000_000_000,
                        TimeUnit::Millisecond => 1_000_000,
                        TimeUnit::Microsecond => 1_000,
                        TimeUnit::Nanosecond => 1,
                    };
                    values.iter_mut().for_each(|v| *v = v.div_euclid(factor));
                }
                cast(&Int64Array::from(values), &key_type)?
            }
            Keys::UInt(_, k) => {
                Arc::new(UInt64Array::from_iter_values(order.iter().map(|&i| k[i])))
            }
            Keys::Str(_, k) => cast(
                &StringArray::from_iter_values(order.iter().map(|&i| k[i].as_str())),
                &key_type,
            )?,
        };
        let mut fields = vec![Field::new(self.keying.key_name(), key_type, false)];
        let mut columns = vec![key_array];
        for (spec, slot) in self.specs.iter().zip(&self.accs) {
            let (acc, input) = slot.as_ref().ok_or_else(|| {
                QdbError::InvalidInput(format!("column '{}' does not exist", spec.column))
            })?;
            let array = acc.finish(&order, input)?;
            fields.push(Field::new(&spec.out, array.data_type().clone(), true));
            columns.push(array);
        }
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_edges_follow_closed_and_label() {
        let b = |closed_right, label_right| Buckets {
            index: "ts".into(),
            rule: 10,
            origin: 3,
            closed_right,
            label_right,
        };
        // Left-closed [3, 13): 3 and 12 in, 13 starts the next bucket.
        assert_eq!(
            [3, 12, 13, -8].map(|t| b(false, false).label(t)),
            [3, 3, 13, -17]
        );
        assert_eq!([3, 12, 13].map(|t| b(false, true).label(t)), [13, 13, 23]);
        // Right-closed (3, 13]: 3 belongs to the bucket before.
        assert_eq!(
            [3, 4, 13, 14].map(|t| b(true, false).label(t)),
            [-7, 3, 3, 13]
        );
        assert_eq!(floor_day(DAY_NS + 5), DAY_NS);
        assert_eq!(ceil_day(DAY_NS + 5), 2 * DAY_NS);
        assert_eq!(ceil_day(DAY_NS), DAY_NS);
    }
}
