//! Group-by and resample aggregation, fed one batch at a time so the input never has to be
//! held in memory. Missing values and NaN are skipped, as in pandas and ArcticDB.
//!
//! Values are widened to i64 / u64 / f64 while aggregating (one code path per width, not per
//! Arrow type) and min/max/first/last are cast back to the input type at the end.

/// Group lookups hash every row; SipHash's DoS resistance buys nothing here.
type HashMap<K, V> = std::collections::HashMap<K, V, ahash::RandomState>;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{ArrowPrimitiveType, Float64Type, Int32Type, Int64Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, Float64Array, Int64Array, PrimitiveArray, RecordBatch,
    StringArray, UInt64Array,
};
use arrow_buffer::{ArrowNativeType, ScalarBuffer};
use arrow_cast::cast;
use arrow_schema::{DataType, Field, Schema};

use crate::error::{QdbError, Result};
use crate::frame;

const DAY_NS: i64 = 86_400_000_000_000;
/// Maximum dictionary size for the L1-resident direct-indexed group-by fast path.
const MAX_LOCAL_DICT: usize = 16_384;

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
    /// Strictly increasing bucket keys (resample on sorted timestamps): no hash table or sort.
    Sorted(Vec<i64>),
    Int(HashMap<i64, u32>, Vec<i64>),
    UInt(HashMap<u64, u32>, Vec<u64>),
    Str(HashMap<String, u32>, Vec<String>),
}

impl Keys {
    /// Number of groups seen so far.
    fn len(&self) -> usize {
        match self {
            Keys::Sorted(k) => k.len(),
            Keys::Int(_, k) => k.len(),
            Keys::UInt(_, k) => k.len(),
            Keys::Str(_, k) => k.len(),
        }
    }

    /// Group positions in ascending key order.
    fn order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.len()).collect();
        match self {
            Keys::Sorted(_) => {}
            Keys::Int(_, k) => order.sort_unstable_by_key(|&i| k[i]),
            Keys::UInt(_, k) => order.sort_unstable_by_key(|&i| k[i]),
            Keys::Str(_, k) => order.sort_unstable_by(|&a, &b| k[a].cmp(&k[b])),
        }
        order
    }

    /// Promote `Sorted` into a hash-indexed `Int` map (only if unsorted timestamps appear).
    fn as_int_map(&mut self) -> (&mut HashMap<i64, u32>, &mut Vec<i64>) {
        if let Keys::Sorted(existing) = self {
            let keys = std::mem::take(existing);
            let mut map = HashMap::with_capacity_and_hasher(keys.len(), ahash::RandomState::new());
            for (i, &k) in keys.iter().enumerate() {
                map.insert(k, i as u32);
            }
            *self = Keys::Int(map, keys);
        }
        let Keys::Int(map, keys) = self else {
            unreachable!("key type is fixed by the first batch")
        };
        (map, keys)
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

/// One contiguous run of rows `[start..end)` belonging to bucket `group`.
#[derive(Clone, Copy)]
struct Run {
    group: usize,
    start: usize,
    end: usize,
}

/// A width values are aggregated in.
trait Wide: Copy + PartialOrd + Default + Send + Sync + ArrowNativeType + 'static {
    type A: ArrowPrimitiveType<Native = Self>;
    const IS_FLOAT: bool;
    fn plus(self, o: Self) -> Self;
    fn missing(self) -> bool;
    fn int(self) -> Option<i128>;
    fn float(self) -> f64;
    /// Sum a non-null slice, skipping NaN for floats; returns `(sum_as_self, sum_i128, sum_f64, valid_count)`.
    fn sum_slice(slice: &[Self]) -> (Self, i128, f64, u64);
    /// Min of a non-null slice, skipping NaN.
    fn min_slice(slice: &[Self]) -> Option<Self>;
    /// Max of a non-null slice, skipping NaN.
    fn max_slice(slice: &[Self]) -> Option<Self>;
}

impl Wide for i64 {
    type A = Int64Type;
    const IS_FLOAT: bool = false;
    #[inline]
    fn plus(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    #[inline]
    fn missing(self) -> bool {
        false
    }
    #[inline]
    fn int(self) -> Option<i128> {
        Some(i128::from(self))
    }
    #[inline]
    fn float(self) -> f64 {
        self as f64
    }
    #[inline]
    fn sum_slice(slice: &[Self]) -> (Self, i128, f64, u64) {
        let mut wrap = 0i64;
        let mut wide = 0i128;
        for &v in slice {
            wrap = wrap.wrapping_add(v);
            wide += i128::from(v);
        }
        (wrap, wide, 0.0, slice.len() as u64)
    }
    #[inline]
    fn min_slice(slice: &[Self]) -> Option<Self> {
        slice.iter().copied().min()
    }
    #[inline]
    fn max_slice(slice: &[Self]) -> Option<Self> {
        slice.iter().copied().max()
    }
}

impl Wide for u64 {
    type A = UInt64Type;
    const IS_FLOAT: bool = false;
    #[inline]
    fn plus(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    #[inline]
    fn missing(self) -> bool {
        false
    }
    #[inline]
    fn int(self) -> Option<i128> {
        Some(i128::from(self))
    }
    #[inline]
    fn float(self) -> f64 {
        self as f64
    }
    #[inline]
    fn sum_slice(slice: &[Self]) -> (Self, i128, f64, u64) {
        let mut wrap = 0u64;
        let mut wide = 0i128;
        for &v in slice {
            wrap = wrap.wrapping_add(v);
            wide += i128::from(v);
        }
        (wrap, wide, 0.0, slice.len() as u64)
    }
    #[inline]
    fn min_slice(slice: &[Self]) -> Option<Self> {
        slice.iter().copied().min()
    }
    #[inline]
    fn max_slice(slice: &[Self]) -> Option<Self> {
        slice.iter().copied().max()
    }
}

impl Wide for f64 {
    type A = Float64Type;
    const IS_FLOAT: bool = true;
    #[inline]
    fn plus(self, o: Self) -> Self {
        self + o
    }
    #[inline]
    fn missing(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn int(self) -> Option<i128> {
        None
    }
    #[inline]
    fn float(self) -> f64 {
        self
    }
    #[inline]
    fn sum_slice(slice: &[Self]) -> (Self, i128, f64, u64) {
        // Optimistic fast pass: branchless sequential accumulation when no NaNs are present,
        // falling back to NaN-skipping only if the sum turns NaN.
        let mut s = 0.0f64;
        for &v in slice {
            s += v;
        }
        if !s.is_nan() {
            return (s, 0, s, slice.len() as u64);
        }
        let mut clean = 0.0f64;
        let mut count = 0u64;
        for &v in slice {
            if !v.is_nan() {
                clean += v;
                count += 1;
            }
        }
        (clean, 0, clean, count)
    }
    #[inline]
    fn min_slice(slice: &[Self]) -> Option<Self> {
        // `f64::min` natively ignores NaN (returns the non-NaN operand).
        let mut m = f64::NAN;
        for &v in slice {
            m = m.min(v);
        }
        (!m.is_nan()).then_some(m)
    }
    #[inline]
    fn max_slice(slice: &[Self]) -> Option<Self> {
        let mut m = f64::NAN;
        for &v in slice {
            m = m.max(v);
        }
        (!m.is_nan()).then_some(m)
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

    fn resize(&mut self, groups: usize) {
        self.vals.resize(groups, T::default());
        self.has.resize(groups, false);
        if self.f == AggFn::Mean {
            self.n.resize(groups, 0);
            if T::IS_FLOAT {
                self.fsum.resize(groups, 0.0);
            } else {
                self.isum.resize(groups, 0);
            }
        }
    }

    /// Combine a non-missing value (or a partial aggregate's value) into group `g` for
    /// non-mean aggregations.
    #[inline]
    fn fold_value(&mut self, g: usize, v: T) {
        match self.f {
            AggFn::Sum => self.vals[g] = self.vals[g].plus(v),
            // NaN never gets here, so the order is total.
            AggFn::Min if self.has[g] && v >= self.vals[g] => {}
            AggFn::Max if self.has[g] && v <= self.vals[g] => {}
            AggFn::First if self.has[g] => {}
            _ => self.vals[g] = v,
        }
        self.has[g] = true;
    }

    /// Accumulate one batch; `gids[i]` is row `i`'s group (`NO_GROUP` to skip it).
    fn update(&mut self, gids: &[u32], values: &PrimitiveArray<T::A>, groups: usize) {
        self.resize(groups);
        if values.null_count() == 0 {
            let vals = values.values();
            if !gids.contains(&NO_GROUP) {
                self.update_dense_nonnull(gids, vals);
                return;
            }
        }
        for (&g, v) in gids.iter().zip(values.iter()) {
            let (g, Some(v)) = (g as usize, v) else {
                continue;
            };
            if g == NO_GROUP as usize || v.missing() {
                continue;
            }
            if self.f == AggFn::Mean {
                self.n[g] += 1;
                if T::IS_FLOAT {
                    self.fsum[g] += v.float();
                } else {
                    self.isum[g] += v.int().unwrap_or(0);
                }
                self.has[g] = true;
            } else {
                self.fold_value(g, v);
            }
        }
    }

    /// Fast specialized loop when neither keys nor values contain nulls.
    fn update_dense_nonnull(&mut self, gids: &[u32], vals: &[T]) {
        match self.f {
            AggFn::Sum if !T::IS_FLOAT => {
                for (&g, &v) in gids.iter().zip(vals) {
                    let g = g as usize;
                    self.vals[g] = self.vals[g].plus(v);
                    self.has[g] = true;
                }
            }
            AggFn::Sum => {
                for (&g, &v) in gids.iter().zip(vals) {
                    if !v.missing() {
                        let g = g as usize;
                        self.vals[g] = self.vals[g].plus(v);
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Mean if !T::IS_FLOAT => {
                for (&g, &v) in gids.iter().zip(vals) {
                    let g = g as usize;
                    self.n[g] += 1;
                    self.isum[g] += v.int().unwrap_or(0);
                    self.has[g] = true;
                }
            }
            AggFn::Mean => {
                for (&g, &v) in gids.iter().zip(vals) {
                    if !v.missing() {
                        let g = g as usize;
                        self.n[g] += 1;
                        self.fsum[g] += v.float();
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Min => {
                for (&g, &v) in gids.iter().zip(vals) {
                    if !v.missing() {
                        let g = g as usize;
                        if !self.has[g] || v < self.vals[g] {
                            self.vals[g] = v;
                            self.has[g] = true;
                        }
                    }
                }
            }
            AggFn::Max => {
                for (&g, &v) in gids.iter().zip(vals) {
                    if !v.missing() {
                        let g = g as usize;
                        if !self.has[g] || v > self.vals[g] {
                            self.vals[g] = v;
                            self.has[g] = true;
                        }
                    }
                }
            }
            AggFn::First => {
                for (&g, &v) in gids.iter().zip(vals) {
                    let g = g as usize;
                    if !self.has[g] && !v.missing() {
                        self.vals[g] = v;
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Last => {
                for (&g, &v) in gids.iter().zip(vals) {
                    if !v.missing() {
                        let g = g as usize;
                        self.vals[g] = v;
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Count => unreachable!("Count uses Acc::Count"),
        }
    }

    /// Accumulate directly from dictionary keys `0..dict_len` into a local accumulator of size
    /// `dict_len` (no `gids` allocation).
    fn update_dict_keys(
        &mut self,
        keys: &PrimitiveArray<Int32Type>,
        values: &PrimitiveArray<T::A>,
        dict_len: usize,
    ) {
        self.resize(dict_len);
        if keys.null_count() == 0 && values.null_count() == 0 {
            let ks: &[i32] = keys.values();
            let vs: &[T] = values.values();
            // Dictionary keys from Parquet are non-negative `0..dict_len`.
            match self.f {
                AggFn::Sum if !T::IS_FLOAT => {
                    for (&k, &v) in ks.iter().zip(vs) {
                        let g = k as usize;
                        self.vals[g] = self.vals[g].plus(v);
                        self.has[g] = true;
                    }
                }
                AggFn::Mean if !T::IS_FLOAT => {
                    for (&k, &v) in ks.iter().zip(vs) {
                        let g = k as usize;
                        self.n[g] += 1;
                        self.isum[g] += v.int().unwrap_or(0);
                        self.has[g] = true;
                    }
                }
                AggFn::Min if !T::IS_FLOAT => {
                    for (&k, &v) in ks.iter().zip(vs) {
                        let g = k as usize;
                        if !self.has[g] || v < self.vals[g] {
                            self.vals[g] = v;
                            self.has[g] = true;
                        }
                    }
                }
                AggFn::Max if !T::IS_FLOAT => {
                    for (&k, &v) in ks.iter().zip(vs) {
                        let g = k as usize;
                        if !self.has[g] || v > self.vals[g] {
                            self.vals[g] = v;
                            self.has[g] = true;
                        }
                    }
                }
                _ => {
                    for (&k, &v) in ks.iter().zip(vs) {
                        if !v.missing() {
                            let g = k as usize;
                            if self.f == AggFn::Mean {
                                self.n[g] += 1;
                                self.fsum[g] += v.float();
                                self.has[g] = true;
                            } else {
                                self.fold_value(g, v);
                            }
                        }
                    }
                }
            }
            return;
        }
        let ks = keys.values();
        let vs = values.values();
        for i in 0..ks.len() {
            if !keys.is_valid(i) || !values.is_valid(i) {
                continue;
            }
            let v = vs[i];
            if v.missing() {
                continue;
            }
            let g = ks[i] as usize;
            if self.f == AggFn::Mean {
                self.n[g] += 1;
                if T::IS_FLOAT {
                    self.fsum[g] += v.float();
                } else {
                    self.isum[g] += v.int().unwrap_or(0);
                }
                self.has[g] = true;
            } else {
                self.fold_value(g, v);
            }
        }
    }

    /// Accumulate sorted contiguous bucket runs directly into per-bucket slots.
    fn update_runs(&mut self, runs: &[Run], values: &PrimitiveArray<T::A>, groups: usize) {
        self.resize(groups);
        let vals = values.values();
        if values.null_count() == 0 {
            self.update_runs_nonnull(runs, vals);
            return;
        }
        for &Run {
            group: g,
            start,
            end,
        } in runs
        {
            for i in start..end {
                if !values.is_valid(i) {
                    continue;
                }
                let v = vals[i];
                if v.missing() {
                    continue;
                }
                if self.f == AggFn::Mean {
                    self.n[g] += 1;
                    if T::IS_FLOAT {
                        self.fsum[g] += v.float();
                    } else {
                        self.isum[g] += v.int().unwrap_or(0);
                    }
                    self.has[g] = true;
                } else {
                    self.fold_value(g, v);
                }
            }
        }
    }

    /// Vectorized / O(1) run aggregation when `values` has no nulls.
    fn update_runs_nonnull(&mut self, runs: &[Run], vals: &[T]) {
        match self.f {
            AggFn::Sum => {
                for &Run {
                    group: g,
                    start,
                    end,
                } in runs
                {
                    let (s, _, _, count) = T::sum_slice(&vals[start..end]);
                    if count > 0 {
                        self.vals[g] = self.vals[g].plus(s);
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Mean => {
                for &Run {
                    group: g,
                    start,
                    end,
                } in runs
                {
                    let (_, is, fs, count) = T::sum_slice(&vals[start..end]);
                    if count > 0 {
                        self.n[g] += count;
                        if T::IS_FLOAT {
                            self.fsum[g] += fs;
                        } else {
                            self.isum[g] += is;
                        }
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Min => {
                for &Run {
                    group: g,
                    start,
                    end,
                } in runs
                {
                    if let Some(m) = T::min_slice(&vals[start..end])
                        && (!self.has[g] || m < self.vals[g])
                    {
                        self.vals[g] = m;
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Max => {
                for &Run {
                    group: g,
                    start,
                    end,
                } in runs
                {
                    if let Some(m) = T::max_slice(&vals[start..end])
                        && (!self.has[g] || m > self.vals[g])
                    {
                        self.vals[g] = m;
                        self.has[g] = true;
                    }
                }
            }
            AggFn::First => {
                for &Run {
                    group: g,
                    start,
                    end,
                } in runs
                {
                    if self.has[g] {
                        continue;
                    }
                    if let Some(&v) = vals[start..end].iter().find(|v| !v.missing()) {
                        self.vals[g] = v;
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Last => {
                for &Run {
                    group: g,
                    start,
                    end,
                } in runs
                {
                    if let Some(&v) = vals[start..end].iter().rev().find(|v| !v.missing()) {
                        self.vals[g] = v;
                        self.has[g] = true;
                    }
                }
            }
            AggFn::Count => unreachable!("Count uses Acc::Count"),
        }
    }

    /// Fold one bucket `og` of `o` into our bucket `g`.
    #[inline]
    fn merge_one(&mut self, g: usize, o: &Num<T>, og: usize) {
        if !o.has.get(og).copied().unwrap_or(false) {
            return;
        }
        if self.f == AggFn::Mean {
            self.n[g] += o.n[og];
            if T::IS_FLOAT {
                self.fsum[g] += o.fsum[og];
            } else {
                self.isum[g] += o.isum[og];
            }
            self.has[g] = true;
        } else {
            self.fold_value(g, o.vals[og]);
        }
    }

    /// Fold in `o`, which saw later rows; `remap[og]` is `o`'s group `og` here (`NO_GROUP` skipped).
    fn merge(&mut self, o: &Num<T>, remap: &[u32], groups: usize) {
        self.resize(groups);
        for (og, &g) in remap.iter().enumerate() {
            if g != NO_GROUP {
                self.merge_one(g as usize, o, og);
            }
        }
    }

    /// Append buckets `from..` of `o` (strictly greater keys in sorted resample merge).
    fn append_from(&mut self, o: &Num<T>, from: usize) {
        if from >= o.vals.len() {
            return;
        }
        self.vals.extend_from_slice(&o.vals[from..]);
        self.has.extend_from_slice(&o.has[from..]);
        if self.f == AggFn::Mean {
            self.n.extend_from_slice(&o.n[from..]);
            if T::IS_FLOAT {
                self.fsum.extend_from_slice(&o.fsum[from..]);
            } else {
                self.isum.extend_from_slice(&o.isum[from..]);
            }
        }
    }

    /// One value per group, in `order`, in the aggregation's output type.
    fn finish(&self, order: &[usize]) -> Result<ArrayRef> {
        Ok(match self.f {
            AggFn::Sum => Arc::new(PrimitiveArray::<T::A>::from_iter_values(
                order.iter().map(|&g| self.vals[g]),
            )),
            AggFn::Mean => {
                if matches!(self.out, DataType::Timestamp(..)) {
                    let mean = Int64Array::from_iter(order.iter().map(|&g| {
                        (self.n[g] > 0).then(|| (self.isum[g] / i128::from(self.n[g])) as i64)
                    }));
                    cast(&mean, &self.out)?
                } else {
                    Arc::new(Float64Array::from_iter(order.iter().map(|&g| {
                        (self.n[g] > 0).then(|| {
                            let sum = if T::IS_FLOAT {
                                self.fsum[g]
                            } else {
                                self.isum[g] as f64
                            };
                            sum / self.n[g] as f64
                        })
                    })))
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

    /// Consume already-sorted buckets directly without re-indexing.
    fn finish_sorted(self) -> Result<ArrayRef> {
        Ok(match self.f {
            AggFn::Sum => Arc::new(PrimitiveArray::<T::A>::new(
                ScalarBuffer::from(self.vals),
                None,
            )),
            AggFn::Mean => {
                if matches!(self.out, DataType::Timestamp(..)) {
                    let mean = Int64Array::from_iter(
                        self.n
                            .iter()
                            .zip(&self.isum)
                            .map(|(&n, &s)| (n > 0).then(|| (s / i128::from(n)) as i64)),
                    );
                    cast(&mean, &self.out)?
                } else if T::IS_FLOAT {
                    if self.n.iter().all(|&n| n > 0) {
                        let out: Vec<f64> = self
                            .fsum
                            .iter()
                            .zip(&self.n)
                            .map(|(&s, &n)| s / n as f64)
                            .collect();
                        Arc::new(Float64Array::from(out))
                    } else {
                        Arc::new(Float64Array::from_iter(
                            self.fsum
                                .iter()
                                .zip(&self.n)
                                .map(|(&s, &n)| (n > 0).then(|| s / n as f64)),
                        ))
                    }
                } else {
                    Arc::new(Float64Array::from_iter(
                        self.isum
                            .iter()
                            .zip(&self.n)
                            .map(|(&s, &n)| (n > 0).then(|| s as f64 / n as f64)),
                    ))
                }
            }
            _ => {
                if self.has.iter().all(|&h| h) {
                    let picked = PrimitiveArray::<T::A>::new(ScalarBuffer::from(self.vals), None);
                    if picked.data_type() == &self.out {
                        Arc::new(picked)
                    } else {
                        cast(&picked, &self.out)?
                    }
                } else {
                    let picked = PrimitiveArray::<T::A>::from_iter(
                        self.vals
                            .into_iter()
                            .zip(self.has)
                            .map(|(v, h)| h.then_some(v)),
                    );
                    if picked.data_type() == &self.out {
                        Arc::new(picked)
                    } else {
                        cast(&picked, &self.out)?
                    }
                }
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

    fn is_float(dt: &DataType) -> bool {
        matches!(
            dt,
            DataType::Float16 | DataType::Float32 | DataType::Float64
        )
    }

    /// Accumulate one batch's column, widened to the accumulator's width.
    fn update(&mut self, gids: &[u32], col: &ArrayRef, groups: usize) -> Result<()> {
        match self {
            Acc::Count(n) => {
                n.resize(groups, 0);
                if !Self::is_float(col.data_type()) && col.null_count() == 0 {
                    for &g in gids {
                        if g != NO_GROUP {
                            n[g as usize] += 1;
                        }
                    }
                    return Ok(());
                }
                let nan = Self::is_float(col.data_type())
                    .then(|| cast(col, &DataType::Float64))
                    .transpose()?;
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

    /// Accumulate directly into a dictionary-key-indexed local accumulator (size `dict_len`).
    fn update_dict_keys(
        &mut self,
        keys: &PrimitiveArray<Int32Type>,
        col: &ArrayRef,
        dict_len: usize,
    ) -> Result<()> {
        match self {
            Acc::Count(n) => {
                n.resize(dict_len, 0);
                let ks = keys.values();
                if !Self::is_float(col.data_type()) && col.null_count() == 0 {
                    if keys.null_count() == 0 {
                        for &k in ks {
                            n[k as usize] += 1;
                        }
                    } else {
                        for (i, &k) in ks.iter().enumerate() {
                            if keys.is_valid(i) {
                                n[k as usize] += 1;
                            }
                        }
                    }
                    return Ok(());
                }
                let nan = Self::is_float(col.data_type())
                    .then(|| cast(col, &DataType::Float64))
                    .transpose()?;
                let floats = nan.as_ref().map(|a| a.as_primitive::<Float64Type>());
                for (i, &k) in ks.iter().enumerate() {
                    if keys.is_valid(i)
                        && col.is_valid(i)
                        && floats.is_none_or(|f| !f.value(i).is_nan())
                    {
                        n[k as usize] += 1;
                    }
                }
            }
            Acc::I(a) => {
                let c = if col.data_type() == &DataType::Int64 {
                    col.clone()
                } else {
                    cast(col, &DataType::Int64)?
                };
                a.update_dict_keys(keys, c.as_primitive(), dict_len);
            }
            Acc::U(a) => {
                let c = if col.data_type() == &DataType::UInt64 {
                    col.clone()
                } else {
                    cast(col, &DataType::UInt64)?
                };
                a.update_dict_keys(keys, c.as_primitive(), dict_len);
            }
            Acc::F(a) => {
                let c = if col.data_type() == &DataType::Float64 {
                    col.clone()
                } else {
                    cast(col, &DataType::Float64)?
                };
                a.update_dict_keys(keys, c.as_primitive(), dict_len);
            }
            Acc::Str { first, vals } => {
                vals.resize(dict_len, None);
                let ks = keys.values();
                for (i, s) in super::expr::strings(col.as_ref())?.enumerate() {
                    if keys.is_valid(i)
                        && let Some(s) = s
                    {
                        match &mut vals[ks[i] as usize] {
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

    /// Accumulate sorted contiguous bucket runs directly.
    fn update_runs(&mut self, runs: &[Run], col: &ArrayRef, groups: usize) -> Result<()> {
        match self {
            Acc::Count(n) => {
                n.resize(groups, 0);
                if !Self::is_float(col.data_type()) && col.null_count() == 0 {
                    for &Run { group, start, end } in runs {
                        n[group] += (end - start) as u64;
                    }
                    return Ok(());
                }
                if Self::is_float(col.data_type()) && col.null_count() == 0 {
                    let f = if col.data_type() == &DataType::Float64 {
                        col.clone()
                    } else {
                        cast(col, &DataType::Float64)?
                    };
                    let vals = f.as_primitive::<Float64Type>().values();
                    for &Run { group, start, end } in runs {
                        let mut c = 0u64;
                        for &v in &vals[start..end] {
                            c += u64::from(!v.is_nan());
                        }
                        n[group] += c;
                    }
                    return Ok(());
                }
                let nan = Self::is_float(col.data_type())
                    .then(|| cast(col, &DataType::Float64))
                    .transpose()?;
                let floats = nan.as_ref().map(|a| a.as_primitive::<Float64Type>());
                for &Run { group, start, end } in runs {
                    let mut c = 0u64;
                    for i in start..end {
                        if col.is_valid(i) && floats.is_none_or(|f| !f.value(i).is_nan()) {
                            c += 1;
                        }
                    }
                    n[group] += c;
                }
            }
            Acc::I(a) => {
                let c = if col.data_type() == &DataType::Int64 {
                    col.clone()
                } else {
                    cast(col, &DataType::Int64)?
                };
                a.update_runs(runs, c.as_primitive(), groups);
            }
            Acc::U(a) => {
                let c = if col.data_type() == &DataType::UInt64 {
                    col.clone()
                } else {
                    cast(col, &DataType::UInt64)?
                };
                a.update_runs(runs, c.as_primitive(), groups);
            }
            Acc::F(a) => {
                let c = if col.data_type() == &DataType::Float64 {
                    col.clone()
                } else {
                    cast(col, &DataType::Float64)?
                };
                a.update_runs(runs, c.as_primitive(), groups);
            }
            Acc::Str { first, vals } => {
                vals.resize(groups, None);
                if let Some(a) = col.as_string_opt::<i64>() {
                    update_str_runs(*first, vals, runs, a);
                } else if let Some(a) = col.as_string_opt::<i32>() {
                    update_str_runs(*first, vals, runs, a);
                } else {
                    let mut it = super::expr::strings(col.as_ref())?;
                    let mut pos = 0usize;
                    for &Run { group, start, end } in runs {
                        while pos < start {
                            it.next();
                            pos += 1;
                        }
                        while pos < end {
                            if let Some(Some(s)) = it.next() {
                                update_str_slot(*first, &mut vals[group], s);
                            }
                            pos += 1;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Fold one bucket `og` of `other` into our bucket `g` (used for sorted boundary merge).
    fn merge_one(&mut self, g: usize, other: &Acc, og: usize) {
        match (self, other) {
            (Acc::Count(n), Acc::Count(o)) => n[g] += o.get(og).copied().unwrap_or(0),
            (Acc::I(a), Acc::I(b)) => a.merge_one(g, b, og),
            (Acc::U(a), Acc::U(b)) => a.merge_one(g, b, og),
            (Acc::F(a), Acc::F(b)) => a.merge_one(g, b, og),
            (Acc::Str { first, vals }, Acc::Str { vals: o, .. }) => {
                if let Some(Some(v)) = o.get(og) {
                    let slot = &mut vals[g];
                    if !*first || slot.is_none() {
                        *slot = Some(v.clone());
                    }
                }
            }
            _ => unreachable!("partial aggregates of one query share their types"),
        }
    }

    /// Append buckets `from..` of `other` (strictly greater keys in sorted resample merge).
    fn append_from(&mut self, other: &Acc, from: usize) {
        match (self, other) {
            (Acc::Count(n), Acc::Count(o)) if from < o.len() => n.extend_from_slice(&o[from..]),
            (Acc::Count(_), Acc::Count(_)) => {}
            (Acc::I(a), Acc::I(b)) => a.append_from(b, from),
            (Acc::U(a), Acc::U(b)) => a.append_from(b, from),
            (Acc::F(a), Acc::F(b)) => a.append_from(b, from),
            (Acc::Str { vals, .. }, Acc::Str { vals: o, .. }) if from < o.len() => {
                vals.extend_from_slice(&o[from..]);
            }
            (Acc::Str { .. }, Acc::Str { .. }) => {}
            _ => unreachable!("partial aggregates of one query share their types"),
        }
    }

    /// Fold in a partial accumulator over later rows (`remap` maps its groups to ours).
    fn merge(&mut self, other: &Acc, remap: &[u32], groups: usize) {
        match (self, other) {
            (Acc::Count(n), Acc::Count(o)) => {
                n.resize(groups, 0);
                for (og, &g) in remap.iter().enumerate() {
                    if g != NO_GROUP {
                        n[g as usize] += o.get(og).copied().unwrap_or(0);
                    }
                }
            }
            (Acc::I(a), Acc::I(b)) => a.merge(b, remap, groups),
            (Acc::U(a), Acc::U(b)) => a.merge(b, remap, groups),
            (Acc::F(a), Acc::F(b)) => a.merge(b, remap, groups),
            (Acc::Str { first, vals }, Acc::Str { vals: o, .. }) => {
                vals.resize(groups, None);
                for (og, &g) in remap.iter().enumerate() {
                    if g != NO_GROUP
                        && let Some(Some(v)) = o.get(og)
                    {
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

    /// Consume already-sorted buckets directly without re-indexing.
    fn finish_sorted(self, input: &DataType) -> Result<ArrayRef> {
        Ok(match self {
            Acc::Count(n) => Arc::new(UInt64Array::from(n)),
            Acc::I(a) => a.finish_sorted()?,
            Acc::U(a) => a.finish_sorted()?,
            Acc::F(a) => a.finish_sorted()?,
            Acc::Str { vals, .. } => {
                let s = StringArray::from_iter(vals.iter().map(Option::as_deref));
                cast(&s, input)?
            }
        })
    }
}

#[inline]
fn update_str_slot(first: bool, slot: &mut Option<String>, s: &str) {
    match slot {
        Some(v) if !first => {
            v.clear();
            v.push_str(s);
        }
        slot @ None => *slot = Some(s.to_string()),
        Some(_) => {}
    }
}

fn update_str_runs<O: arrow_array::OffsetSizeTrait>(
    first: bool,
    vals: &mut [Option<String>],
    runs: &[Run],
    a: &arrow_array::GenericStringArray<O>,
) {
    for &Run { group, start, end } in runs {
        if first {
            if vals[group].is_some() {
                continue;
            }
            for i in start..end {
                if a.is_valid(i) {
                    vals[group] = Some(a.value(i).to_string());
                    break;
                }
            }
        } else {
            for i in (start..end).rev() {
                if a.is_valid(i) {
                    update_str_slot(false, &mut vals[group], a.value(i));
                    break;
                }
            }
        }
    }
}

fn int_keys(keys: &mut Option<Keys>) -> (&mut HashMap<i64, u32>, &mut Vec<i64>) {
    keys.get_or_insert_with(|| Keys::Int(HashMap::default(), Vec::new()))
        .as_int_map()
}

/// Find sorted contiguous runs of `ns` in time buckets `b`, appending new bucket labels to
/// `sorted`. Returns `None` if `ns` moves to an earlier bucket than the previous one (caller
/// then falls back to hash-based bucketing).
fn sorted_bucket_runs(sorted: &mut Vec<i64>, ns: &[i64], b: &Buckets) -> Option<Vec<Run>> {
    let n = ns.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let rule = b.rule;
    let rule128 = i128::from(rule);
    let mut runs = Vec::with_capacity((n / 16).max(16));
    let mut i = 0usize;
    let mut prev_label = sorted.last().copied();
    // Track previous bucket interval `[prev_lo, prev_hi)` so stepping to the adjacent bucket
    // avoids 128-bit division.
    let mut prev_interval: Option<(i64, i64, i64)> = None; // (lo, hi, label)
    let saved_len = sorted.len();

    while i < n {
        let t = ns[i];
        let (label, b_start, b_end) = match prev_interval {
            Some((_, hi, pl))
                if hi.checked_add(rule).is_some_and(|next_hi| {
                    if b.closed_right {
                        t > hi && t <= next_hi
                    } else {
                        t >= hi && t < next_hi
                    }
                }) && pl.checked_add(rule).is_some() =>
            {
                let next_label = pl + rule;
                let next_hi = hi + rule;
                (next_label, i128::from(hi), i128::from(next_hi))
            }
            _ => {
                let label = b.label(t);
                let start = i128::from(label) - if b.label_right { rule128 } else { 0 };
                (label, start, start + rule128)
            }
        };
        if let Some(prev) = prev_label
            && label < prev
        {
            sorted.truncate(saved_len);
            return None;
        }
        let group = if prev_label == Some(label) {
            sorted.len() - 1
        } else {
            sorted.push(label);
            prev_label = Some(label);
            sorted.len() - 1
        };

        let mut j = i + 1;
        if let (Ok(lo), Ok(hi)) = (i64::try_from(b_start), i64::try_from(b_end)) {
            if b.closed_right {
                while j < n && ns[j] > lo && ns[j] <= hi {
                    j += 1;
                }
            } else {
                while j < n && ns[j] >= lo && ns[j] < hi {
                    j += 1;
                }
            }
            prev_interval = Some((lo, hi, label));
        } else {
            if b.closed_right {
                while j < n && {
                    let v = i128::from(ns[j]);
                    v > b_start && v <= b_end
                } {
                    j += 1;
                }
            } else {
                while j < n && {
                    let v = i128::from(ns[j]);
                    v >= b_start && v < b_end
                } {
                    j += 1;
                }
            }
            prev_interval = None;
        }
        runs.push(Run {
            group,
            start: i,
            end: j,
        });
        i = j;
    }
    Some(runs)
}

/// Group IDs for time-bucketed resampling (fallback for unsorted timestamps).
fn bucket_group_ids(keys: &mut Option<Keys>, col: &ArrayRef, b: &Buckets) -> Result<Vec<u32>> {
    let ns = frame::index_values(col.as_ref())?;
    let (map, keys) = int_keys(keys);
    let rule = i128::from(b.rule);
    let mut run: Option<(i128, i128, u32)> = None;
    Ok(ns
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
        .collect())
}

/// Extract a string value at `idx` from a string array (Utf8, LargeUtf8 or Utf8View).
#[inline]
fn str_value_at(vals: &dyn Array, idx: usize) -> Option<&str> {
    if let Some(a) = vals.as_string_opt::<i32>() {
        a.is_valid(idx).then(|| a.value(idx))
    } else if let Some(a) = vals.as_string_opt::<i64>() {
        a.is_valid(idx).then(|| a.value(idx))
    } else if let Some(a) = vals.as_string_view_opt() {
        a.is_valid(idx).then(|| a.value(idx))
    } else {
        None
    }
}

/// Group IDs for a group-by column.
fn column_group_ids(keys: &mut Option<Keys>, col: &ArrayRef, name: &str) -> Result<Vec<u32>> {
    use DataType::*;
    if let Some(dict) = col.as_dictionary_opt::<Int32Type>()
        && matches!(dict.values().data_type(), Utf8 | LargeUtf8 | Utf8View)
    {
        let Keys::Str(map, keys_vec) =
            keys.get_or_insert_with(|| Keys::Str(HashMap::default(), Vec::new()))
        else {
            unreachable!("key type is fixed by the first batch")
        };
        let vals = dict.values();
        let mut dict_to_gid = vec![NO_GROUP; vals.len()];
        let dkeys = dict.keys();
        let kslice = dkeys.values();
        let mut out = Vec::with_capacity(kslice.len());
        for i in 0..kslice.len() {
            if !dkeys.is_valid(i) {
                out.push(NO_GROUP);
                continue;
            }
            let k = kslice[i] as usize;
            let mut g = dict_to_gid[k];
            if g == NO_GROUP
                && let Some(s) = str_value_at(vals.as_ref(), k)
            {
                g = match map.get(s) {
                    Some(&existing) => existing,
                    None => gid(map, keys_vec, s.to_string()),
                };
                dict_to_gid[k] = g;
            }
            out.push(g);
        }
        return Ok(out);
    }
    Ok(match col.data_type() {
        Utf8 | LargeUtf8 | Utf8View => {
            let Keys::Str(map, keys) =
                keys.get_or_insert_with(|| Keys::Str(HashMap::default(), Vec::new()))
            else {
                unreachable!("key type is fixed by the first batch")
            };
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
            let Keys::UInt(map, keys) =
                keys.get_or_insert_with(|| Keys::UInt(HashMap::default(), Vec::new()))
            else {
                unreachable!("key type is fixed by the first batch")
            };
            col.as_primitive::<UInt64Type>()
                .iter()
                .map(|v| v.map_or(NO_GROUP, |v| gid(map, keys, v)))
                .collect()
        }
        Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | Boolean | Timestamp(..)
        | Date32 | Date64 => {
            let (map, keys) = int_keys(keys);
            let ints = cast(col, &Int64)?;
            ints.as_primitive::<Int64Type>()
                .iter()
                .map(|v| v.map_or(NO_GROUP, |v| gid(map, keys, v)))
                .collect()
        }
        other => {
            return Err(QdbError::InvalidInput(format!(
                "cannot group by column '{name}' of type {other}"
            )));
        }
    })
}

/// Output key type for a group-by column (unwrap dictionary encoding to the schema string type).
fn output_key_type(dt: &DataType) -> DataType {
    match dt {
        DataType::Dictionary(_, v)
            if matches!(
                v.as_ref(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) =>
        {
            DataType::LargeUtf8
        }
        other => other.clone(),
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

    /// An empty aggregator with the same keys and aggregations, for a partial result.
    pub(crate) fn fresh(&self) -> Self {
        Self::new(self.keying.clone(), self.specs.clone())
    }

    /// Fold in a partial aggregate over later rows.
    pub(crate) fn merge(&mut self, other: Aggregator) -> Result<()> {
        let Some(theirs) = other.keys else {
            return Ok(());
        };
        self.key_type
            .get_or_insert_with(|| other.key_type.clone().unwrap_or(DataType::Int64));

        // Fast O(1) merge for sorted resample partitions with non-decreasing bucket labels.
        if let Keys::Sorted(theirs_k) = &theirs {
            if theirs_k.is_empty() {
                return Ok(());
            }
            let can_append = match &self.keys {
                None => true,
                Some(Keys::Sorted(ours_k)) => {
                    ours_k.is_empty() || ours_k.last() <= theirs_k.first()
                }
                _ => false,
            };
            if can_append {
                if self.keys.is_none() {
                    self.keys = Some(theirs);
                    self.accs = other.accs;
                    return Ok(());
                }
                let Some(Keys::Sorted(ours_k)) = self.keys.as_mut() else {
                    unreachable!();
                };
                let overlap = ours_k.last() == theirs_k.first();
                let start = usize::from(overlap);
                let last_idx = ours_k.len().saturating_sub(1);
                ours_k.extend_from_slice(&theirs_k[start..]);
                let groups = ours_k.len();
                for ((spec, slot), their_slot) in
                    self.specs.iter().zip(self.accs.iter_mut()).zip(other.accs)
                {
                    let Some((acc, dt)) = their_slot else {
                        continue;
                    };
                    if slot.is_none() {
                        let mut fresh = Acc::new(spec.f, &spec.column, &dt)?;
                        // Align length to our keys before appending.
                        if overlap {
                            fresh.merge(&acc, &[last_idx as u32], last_idx + 1);
                            fresh.append_from(&acc, 1);
                        } else {
                            let zeros: Vec<u32> = Vec::new();
                            fresh.merge(&acc, &zeros, groups - theirs_k.len());
                            fresh.append_from(&acc, 0);
                        }
                        *slot = Some((fresh, dt));
                        continue;
                    }
                    let (ours, _) = slot.as_mut().expect("set above");
                    if overlap {
                        ours.merge_one(last_idx, &acc, 0);
                    }
                    ours.append_from(&acc, start);
                }
                return Ok(());
            }
        }

        // General hash-based merge (promotes any `Sorted` keys to `Int` map first).
        let ours = self.keys.get_or_insert_with(|| match &theirs {
            Keys::Sorted(..) | Keys::Int(..) => Keys::Int(HashMap::default(), Vec::new()),
            Keys::UInt(..) => Keys::UInt(HashMap::default(), Vec::new()),
            Keys::Str(..) => Keys::Str(HashMap::default(), Vec::new()),
        });
        if matches!(ours, Keys::Sorted(..)) {
            ours.as_int_map();
        }
        let remap: Vec<u32> = match (ours, &theirs) {
            (Keys::Int(map, keys), Keys::Sorted(k) | Keys::Int(_, k)) => {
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

    /// Fast path for dictionary-encoded string group keys (`dict_len <= MAX_LOCAL_DICT`):
    /// accumulate directly into L1-resident local slots, then fold only observed dictionary keys.
    /// Returns `Ok(false)` when `First`/`Last` is requested and the dictionary contains duplicate
    /// string values (in which case per-slot merging could reorder first/last occurrences).
    fn update_dict_str(
        &mut self,
        batch: &RecordBatch,
        dict: &DictionaryArray<Int32Type>,
    ) -> Result<bool> {
        let vals = dict.values();
        let dict_len = vals.len();
        let dkeys = dict.keys();
        if batch.num_rows() == 0 {
            // Still validate/initialize accumulators on empty seeding batch.
            for (spec, slot) in self.specs.iter().zip(self.accs.iter_mut()) {
                let col = Self::column(batch, &spec.column)?;
                if slot.is_none() {
                    *slot = Some((
                        Acc::new(spec.f, &spec.column, col.data_type())?,
                        col.data_type().clone(),
                    ));
                }
            }
            return Ok(true);
        }
        if self
            .specs
            .iter()
            .any(|s| matches!(s.f, AggFn::First | AggFn::Last))
        {
            let mut uniq: ahash::AHashSet<&str> = ahash::AHashSet::with_capacity(dict_len);
            for k in 0..dict_len {
                if let Some(s) = str_value_at(vals.as_ref(), k)
                    && !uniq.insert(s)
                {
                    return Ok(false);
                }
            }
        }

        // Accumulate each spec into a small local accumulator of size `dict_len`.
        let mut locals: Vec<(Acc, DataType)> = Vec::with_capacity(self.specs.len());
        for spec in &self.specs {
            let col = Self::column(batch, &spec.column)?;
            let dt = col.data_type().clone();
            let mut local = Acc::new(spec.f, &spec.column, &dt)?;
            local.update_dict_keys(dkeys, col, dict_len)?;
            locals.push((local, dt));
        }

        // Mark which dictionary entries actually appeared in non-null rows.
        let mut seen = vec![false; dict_len];
        let kslice = dkeys.values();
        if dkeys.null_count() == 0 {
            // For a single Count on a non-null non-float column we already know which keys appeared.
            if let Some((Acc::Count(counts), _)) = locals.first()
                && counts.iter().sum::<u64>() == kslice.len() as u64
            {
                for (k, &c) in counts.iter().enumerate() {
                    seen[k] = c > 0;
                }
            } else {
                for &k in kslice {
                    seen[k as usize] = true;
                }
            }
        } else {
            for (i, &k) in kslice.iter().enumerate() {
                if dkeys.is_valid(i) {
                    seen[k as usize] = true;
                }
            }
        }

        let Keys::Str(map, keys_vec) = self
            .keys
            .get_or_insert_with(|| Keys::Str(HashMap::default(), Vec::new()))
        else {
            unreachable!("key type is fixed by the first batch")
        };
        let mut remap = vec![NO_GROUP; dict_len];
        for (k, &is_seen) in seen.iter().enumerate() {
            if is_seen && let Some(s) = str_value_at(vals.as_ref(), k) {
                remap[k] = match map.get(s) {
                    Some(&g) => g,
                    None => gid(map, keys_vec, s.to_string()),
                };
            }
        }
        let groups = keys_vec.len();
        for ((spec, slot), (local, dt)) in self.specs.iter().zip(self.accs.iter_mut()).zip(locals) {
            if slot.is_none() {
                *slot = Some((Acc::new(spec.f, &spec.column, &dt)?, dt));
            }
            let (ours, _) = slot.as_mut().expect("set above");
            ours.merge(&local, &remap, groups);
        }
        Ok(true)
    }

    /// Accumulate one batch into every aggregation.
    pub(crate) fn update(&mut self, batch: &RecordBatch) -> Result<()> {
        let key_col = Self::column(batch, self.keying.key_name())?;
        self.key_type
            .get_or_insert_with(|| output_key_type(key_col.data_type()));

        // Fast path 1: sorted contiguous runs for time-bucketed resample.
        if let Keying::Buckets(b) = &self.keying {
            if self.keys.is_none() {
                self.keys = Some(Keys::Sorted(Vec::new()));
            }
            if let Some(Keys::Sorted(sorted)) = self.keys.as_mut() {
                let ns = frame::index_values(key_col.as_ref())?;
                if let Some(runs) = sorted_bucket_runs(sorted, &ns, b) {
                    let groups = sorted.len();
                    for (spec, slot) in self.specs.iter().zip(self.accs.iter_mut()) {
                        let col = Self::column(batch, &spec.column)?;
                        if slot.is_none() {
                            *slot = Some((
                                Acc::new(spec.f, &spec.column, col.data_type())?,
                                col.data_type().clone(),
                            ));
                        }
                        let (acc, _) = slot.as_mut().expect("set above");
                        acc.update_runs(&runs, col, groups)?;
                    }
                    return Ok(());
                }
                // Unsorted timestamps: promote `Sorted` to `Int` hash map and fall through.
                if let Some(k) = self.keys.as_mut() {
                    k.as_int_map();
                }
            }
        }

        // Fast path 2: dictionary-encoded string group keys.
        if let Keying::Column(_) = &self.keying
            && let Some(dict) = key_col.as_dictionary_opt::<Int32Type>()
            && matches!(
                dict.values().data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            )
            && dict.values().len() <= MAX_LOCAL_DICT
            && self.update_dict_str(batch, dict)?
        {
            return Ok(());
        }

        let gids = match &self.keying {
            Keying::Buckets(b) => bucket_group_ids(&mut self.keys, key_col, b)?,
            Keying::Column(name) => column_group_ids(&mut self.keys, key_col, name)?,
        };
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
        let key_type = self.key_type.unwrap_or(DataType::Int64);

        if let Keys::Sorted(mut values) = keys {
            if let (Keying::Buckets(_), DataType::Timestamp(unit, _)) = (&self.keying, &key_type) {
                let factor = frame::unit_factor(*unit);
                if factor != 1 {
                    values.iter_mut().for_each(|v| *v = v.div_euclid(factor));
                }
            }
            let key_array = cast(&Int64Array::from(values), &key_type)?;
            let mut fields = vec![Field::new(self.keying.key_name(), key_type, false)];
            let mut columns = vec![key_array];
            for (spec, slot) in self.specs.iter().zip(self.accs) {
                let (acc, input) = slot.ok_or_else(|| {
                    QdbError::InvalidInput(format!("column '{}' does not exist", spec.column))
                })?;
                let array = acc.finish_sorted(&input)?;
                fields.push(Field::new(&spec.out, array.data_type().clone(), true));
                columns.push(array);
            }
            return Ok(RecordBatch::try_new(
                Arc::new(Schema::new(fields)),
                columns,
            )?);
        }

        let order = keys.order();
        let key_array: ArrayRef = match &keys {
            Keys::Sorted(_) => unreachable!("handled above"),
            Keys::Int(_, k) => {
                let mut values: Vec<i64> = order.iter().map(|&i| k[i]).collect();
                if let (Keying::Buckets(_), DataType::Timestamp(unit, _)) =
                    (&self.keying, &key_type)
                {
                    let factor = frame::unit_factor(*unit);
                    if factor != 1 {
                        values.iter_mut().for_each(|v| *v = v.div_euclid(factor));
                    }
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

    #[test]
    fn sorted_resample_merges_and_falls_back_on_unsorted() {
        use arrow_array::TimestampNanosecondArray;
        let buckets = Buckets {
            index: "ts".into(),
            rule: 10,
            origin: 0,
            closed_right: false,
            label_right: false,
        };
        let specs = vec![
            AggSpec {
                out: "s".into(),
                column: "v".into(),
                f: AggFn::Sum,
            },
            AggSpec {
                out: "m".into(),
                column: "v".into(),
                f: AggFn::Mean,
            },
            AggSpec {
                out: "lo".into(),
                column: "v".into(),
                f: AggFn::Min,
            },
            AggSpec {
                out: "hi".into(),
                column: "v".into(),
                f: AggFn::Max,
            },
            AggSpec {
                out: "f".into(),
                column: "v".into(),
                f: AggFn::First,
            },
            AggSpec {
                out: "l".into(),
                column: "v".into(),
                f: AggFn::Last,
            },
            AggSpec {
                out: "c".into(),
                column: "v".into(),
                f: AggFn::Count,
            },
        ];
        // Two sorted batches with a bucket split across the boundary (`ts = 10`..`19`) and NaNs.
        let b1 = RecordBatch::try_from_iter(vec![
            (
                "ts",
                Arc::new(TimestampNanosecondArray::from(vec![0, 5, 11])) as ArrayRef,
            ),
            (
                "v",
                Arc::new(Float64Array::from(vec![f64::NAN, 2.0, 10.0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let b2 = RecordBatch::try_from_iter(vec![
            (
                "ts",
                Arc::new(TimestampNanosecondArray::from(vec![15, 22])) as ArrayRef,
            ),
            (
                "v",
                Arc::new(Float64Array::from(vec![20.0, f64::NAN])) as ArrayRef,
            ),
        ])
        .unwrap();

        let mut p1 = Aggregator::new(Keying::Buckets(buckets.clone()), specs.clone());
        let mut p2 = p1.fresh();
        p1.update(&b1).unwrap();
        p2.update(&b2).unwrap();
        p1.merge(p2).unwrap();
        let out = p1.finish().unwrap();
        assert_eq!(out.num_rows(), 3);
        assert_eq!(
            out.column(1).as_primitive::<Float64Type>().values(),
            &[2.0, 30.0, 0.0]
        );
        let means = out.column(2).as_primitive::<Float64Type>();
        assert_eq!(means.value(0), 2.0);
        assert_eq!(means.value(1), 15.0);
        assert!(means.is_null(2));
        assert_eq!(out.column(5).as_primitive::<Float64Type>().value(1), 10.0);
        assert_eq!(out.column(6).as_primitive::<Float64Type>().value(1), 20.0);
        assert_eq!(
            out.column(7).as_primitive::<UInt64Type>().values(),
            &[1, 2, 0]
        );

        // Unsorted batch promotes Keys::Sorted -> Keys::Int transparently.
        let mut unsorted = Aggregator::new(Keying::Buckets(buckets), specs);
        unsorted.update(&b2).unwrap();
        unsorted.update(&b1).unwrap();
        let out2 = unsorted.finish().unwrap();
        assert_eq!(out2.column(0).as_ref(), out.column(0).as_ref());
        assert_eq!(out2.column(1).as_ref(), out.column(1).as_ref());
        assert_eq!(out2.column(7).as_ref(), out.column(7).as_ref());
    }

    #[test]
    fn dict_str_groupby_handles_nulls_and_distinct_batch_dictionaries() {
        let d1: DictionaryArray<Int32Type> = vec![Some("B"), None, Some("A"), Some("B")]
            .into_iter()
            .collect();
        let d2: DictionaryArray<Int32Type> =
            vec![Some("A"), Some("C"), Some("B")].into_iter().collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "k",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("v", DataType::Int64, true),
        ]));
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(d1),
                Arc::new(Int64Array::from(vec![Some(10), Some(99), Some(1), None])),
            ],
        )
        .unwrap();
        let b2 = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(d2),
                Arc::new(Int64Array::from(vec![Some(2), Some(5), Some(30)])),
            ],
        )
        .unwrap();

        let specs = vec![
            AggSpec {
                out: "s".into(),
                column: "v".into(),
                f: AggFn::Sum,
            },
            AggSpec {
                out: "c".into(),
                column: "v".into(),
                f: AggFn::Count,
            },
        ];
        let mut agg = Aggregator::new(Keying::Column("k".into()), specs);
        agg.update(&b1).unwrap();
        agg.update(&b2).unwrap();
        let out = agg.finish().unwrap();
        let ks = out.column(0).as_string::<i64>();
        assert_eq!(
            (0..ks.len()).map(|i| ks.value(i)).collect::<Vec<_>>(),
            ["A", "B", "C"]
        );
        assert_eq!(
            out.column(1).as_primitive::<Int64Type>().values(),
            &[3, 40, 5]
        );
        assert_eq!(
            out.column(2).as_primitive::<UInt64Type>().values(),
            &[2, 2, 1]
        );
    }

    #[test]
    fn dict_str_groupby_first_last_handles_duplicate_dictionary_values() {
        use arrow_array::DictionaryArray;
        // Arrow allows duplicate entries in DictionaryArray::values(); First/Last must keep
        // true row order across duplicate dictionary slots rather than merging by slot index.
        let keys = arrow_array::Int32Array::from(vec![0, 1, 0]);
        let vals = Arc::new(StringArray::from(vec!["A", "A"])) as ArrayRef;
        let dict = DictionaryArray::<Int32Type>::try_new(keys, vals).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", dict.data_type().clone(), true),
            Field::new("v", DataType::Int64, true),
        ]));
        let rb = RecordBatch::try_new(
            schema,
            vec![Arc::new(dict), Arc::new(Int64Array::from(vec![10, 20, 30]))],
        )
        .unwrap();
        let specs = vec![
            AggSpec {
                out: "first".into(),
                column: "v".into(),
                f: AggFn::First,
            },
            AggSpec {
                out: "last".into(),
                column: "v".into(),
                f: AggFn::Last,
            },
        ];
        let mut agg = Aggregator::new(Keying::Column("k".into()), specs);
        agg.update(&rb).unwrap();
        let out = agg.finish().unwrap();
        assert_eq!(out.column(1).as_primitive::<Int64Type>().values(), &[10]);
        assert_eq!(out.column(2).as_primitive::<Int64Type>().values(), &[30]);
    }
}
