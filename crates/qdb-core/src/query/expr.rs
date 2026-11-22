//! Query expressions: the JSON wire format, type coercion, and evaluation over Arrow arrays
//! with pandas semantics (NaN and missing values never compare equal; `!=` is true for them).
//!
//! Wire format, as produced by the Python `QueryBuilder`:
//!
//! ```json
//! {"col": "price"}            column
//! {"value": 1.5}              literal (null, bool, int, float, string)
//! {"ts": 1700000000000000000} timestamp literal, ns since the epoch (UTC)
//! {"op": "gt", "args": [a, b]}
//! ```
//!
//! Ops: `eq ne lt le gt ge` · `and or xor not` · `add sub mul div pow neg abs` ·
//! `isnull notnull` · `isin isnotin` (with `values`) · `regex_match` (with `pattern`) ·
//! `where` (`args: [condition, if_true, if_false]`).

use std::sync::Arc;

use ahash::AHashSet;
use arrow_arith::arity::{binary, unary};
use arrow_arith::{boolean, numeric};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    ArrowPrimitiveType, Float32Type, Float64Type, Int32Type, Int64Type, TimestampNanosecondType,
    UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Datum, Float64Array, Int64Array, NullArray, PrimitiveArray,
    RecordBatch, StringArray, TimestampNanosecondArray, UInt32Array, UInt64Array,
};
use arrow_buffer::BooleanBuffer;
use arrow_cast::{CastOptions, cast, cast_with_options};
use arrow_ord::cmp;
use arrow_schema::{DataType, TimeUnit};
use regex::Regex;
use serde_json::Value as Json;

use crate::error::{QdbError, Result};
use crate::frame::unit_factor;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Scalar {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    /// ns since the epoch (UTC).
    Ts(i64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LogicOp {
    And,
    Or,
    Xor,
}

/// Compiled regex with fast paths for unescaped literal exact/prefix/suffix/contains patterns.
///
/// In Rust's `regex::Regex` default mode (`multi_line = false`), `^` and `$` match only the
/// start and end of the entire string (never around internal `\n`), so these match `Regex::is_match`
/// identically.
#[derive(Debug, Clone)]
pub(crate) enum RegexMatcher {
    Exact(String),
    Prefix(String),
    Suffix(String),
    Contains(String),
    General(Regex),
}

impl RegexMatcher {
    fn compile(pattern: &str) -> Result<Self> {
        let re = Regex::new(pattern).map_err(|e| invalid(format!("bad regex: {e}")))?;
        let (start, body) = match pattern.strip_prefix('^') {
            Some(rest) => (true, rest),
            None => (false, pattern),
        };
        let (end, lit) = match body.strip_suffix('$') {
            Some(rest) => (true, rest),
            None => (false, body),
        };
        const META: &[u8] = b"\\.+*?()[]{}|^$";
        if lit.as_bytes().iter().any(|b| META.contains(b)) {
            return Ok(Self::General(re));
        }
        Ok(match (start, end) {
            (true, true) => Self::Exact(lit.to_string()),
            (true, false) => Self::Prefix(lit.to_string()),
            (false, true) => Self::Suffix(lit.to_string()),
            (false, false) => Self::Contains(lit.to_string()),
        })
    }

    #[inline]
    fn is_match(&self, s: &str) -> bool {
        match self {
            Self::Exact(lit) => s == lit,
            Self::Prefix(lit) => s.starts_with(lit.as_str()),
            Self::Suffix(lit) => s.ends_with(lit.as_str()),
            Self::Contains(lit) => s.contains(lit.as_str()),
            Self::General(re) => re.is_match(s),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Expr {
    Col(String),
    Lit(Scalar),
    Cmp(CmpOp, Box<Expr>, Box<Expr>),
    Arith(ArithOp, Box<Expr>, Box<Expr>),
    Logic(LogicOp, Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Abs(Box<Expr>),
    /// `true` for notnull.
    IsNull(Box<Expr>, bool),
    /// `true` for isnotin.
    IsIn(Box<Expr>, Vec<Scalar>, bool),
    Regex(Box<Expr>, RegexMatcher),
    Where(Box<Expr>, Box<Expr>, Box<Expr>),
}

fn invalid(msg: impl Into<String>) -> QdbError {
    QdbError::InvalidInput(msg.into())
}

/// A JSON literal (or `{"ts": ns}`) as a scalar.
fn scalar(v: &Json) -> Result<Scalar> {
    Ok(match v {
        Json::Null => Scalar::Null,
        Json::Bool(b) => Scalar::Bool(*b),
        Json::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => Scalar::Int(i),
            (_, Some(u), _) => Scalar::UInt(u),
            (_, _, Some(f)) => Scalar::Float(f),
            _ => return Err(invalid(format!("unsupported number {n}"))),
        },
        Json::String(s) => Scalar::Str(s.clone()),
        Json::Object(m) if m.len() == 1 && m.contains_key("ts") => Scalar::Ts(
            m["ts"]
                .as_i64()
                .ok_or_else(|| invalid("'ts' must be an integer (ns since the epoch)"))?,
        ),
        other => return Err(invalid(format!("expected a scalar value, got {other}"))),
    })
}

/// Parse an operator expression after its `args` have been parsed recursively.
fn parse_op(op: &str, map: &serde_json::Map<String, Json>, mut args: Vec<Expr>) -> Result<Expr> {
    let want = match op {
        "not" | "neg" | "abs" | "isnull" | "notnull" | "isin" | "isnotin" | "regex_match" => 1,
        "where" => 3,
        _ => 2,
    };
    if args.len() != want {
        return Err(invalid(format!(
            "'{op}' takes {want} argument(s), got {}",
            args.len()
        )));
    }
    let mut next = || Box::new(args.remove(0));
    Ok(match op {
        "eq" => Expr::Cmp(CmpOp::Eq, next(), next()),
        "ne" => Expr::Cmp(CmpOp::Ne, next(), next()),
        "lt" => Expr::Cmp(CmpOp::Lt, next(), next()),
        "le" => Expr::Cmp(CmpOp::Le, next(), next()),
        "gt" => Expr::Cmp(CmpOp::Gt, next(), next()),
        "ge" => Expr::Cmp(CmpOp::Ge, next(), next()),
        "add" => Expr::Arith(ArithOp::Add, next(), next()),
        "sub" => Expr::Arith(ArithOp::Sub, next(), next()),
        "mul" => Expr::Arith(ArithOp::Mul, next(), next()),
        "div" => Expr::Arith(ArithOp::Div, next(), next()),
        "pow" => Expr::Arith(ArithOp::Pow, next(), next()),
        "and" => Expr::Logic(LogicOp::And, next(), next()),
        "or" => Expr::Logic(LogicOp::Or, next(), next()),
        "xor" => Expr::Logic(LogicOp::Xor, next(), next()),
        "not" => Expr::Not(next()),
        "neg" => Expr::Neg(next()),
        "abs" => Expr::Abs(next()),
        "isnull" => Expr::IsNull(next(), false),
        "notnull" => Expr::IsNull(next(), true),
        "isin" | "isnotin" => {
            let values = match map.get("values") {
                Some(Json::Array(v)) => v.iter().map(scalar).collect::<Result<_>>()?,
                _ => return Err(invalid(format!("'{op}' needs a 'values' list"))),
            };
            Expr::IsIn(next(), values, op == "isnotin")
        }
        "regex_match" => {
            let pattern = map
                .get("pattern")
                .and_then(Json::as_str)
                .ok_or_else(|| invalid("'regex_match' needs a 'pattern' string"))?;
            Expr::Regex(next(), RegexMatcher::compile(pattern)?)
        }
        "where" => Expr::Where(next(), next(), next()),
        other => return Err(invalid(format!("unknown operator '{other}'"))),
    })
}

/// Parse a JSON expression tree.
pub(crate) fn parse(node: &Json) -> Result<Expr> {
    let Json::Object(map) = node else {
        return Err(invalid(format!(
            "expected an expression object, got {node}"
        )));
    };
    if let Some(name) = map.get("col") {
        let name = name
            .as_str()
            .ok_or_else(|| invalid("'col' must be a string"))?;
        return Ok(Expr::Col(name.to_string()));
    }
    if let Some(v) = map.get("value") {
        return Ok(Expr::Lit(scalar(v)?));
    }
    if map.contains_key("ts") {
        return Ok(Expr::Lit(scalar(node)?));
    }
    let op = map.get("op").and_then(Json::as_str).ok_or_else(|| {
        invalid(format!(
            "expression needs 'col', 'value', 'ts' or 'op': {node}"
        ))
    })?;
    let args: Vec<Expr> = match map.get("args") {
        Some(Json::Array(items)) => items.iter().map(parse).collect::<Result<_>>()?,
        None => Vec::new(),
        Some(other) => return Err(invalid(format!("'args' must be a list, got {other}"))),
    };
    parse_op(op, map, args)
}

impl Expr {
    /// Column names this expression reads.
    pub(crate) fn columns(&self, out: &mut Vec<String>) {
        match self {
            Expr::Col(c) => out.push(c.clone()),
            Expr::Lit(_) => {}
            Expr::Cmp(_, a, b) | Expr::Arith(_, a, b) | Expr::Logic(_, a, b) => {
                a.columns(out);
                b.columns(out);
            }
            Expr::Not(a)
            | Expr::Neg(a)
            | Expr::Abs(a)
            | Expr::IsNull(a, _)
            | Expr::IsIn(a, _, _)
            | Expr::Regex(a, _) => a.columns(out),
            Expr::Where(c, a, b) => {
                c.columns(out);
                a.columns(out);
                b.columns(out);
            }
        }
    }

    /// Column names this expression can evaluate directly on a dictionary-encoded string array.
    pub(crate) fn dict_columns(&self, out: &mut Vec<String>) {
        match self {
            Expr::Logic(_, a, b) => {
                a.dict_columns(out);
                b.dict_columns(out);
            }
            Expr::Not(a) => a.dict_columns(out),
            Expr::IsIn(a, _, _) | Expr::Regex(a, _) | Expr::IsNull(a, _) => {
                if let Expr::Col(c) = a.as_ref() {
                    out.push(c.clone());
                }
            }
            Expr::Cmp(_, a, b) => match (a.as_ref(), b.as_ref()) {
                (Expr::Col(c), Expr::Lit(Scalar::Str(_)))
                | (Expr::Lit(Scalar::Str(_)), Expr::Col(c)) => out.push(c.clone()),
                _ => {}
            },
            _ => {}
        }
    }
}

/// An evaluated expression: an array of the batch's length, or a length-1 array to broadcast.
#[derive(Debug, Clone)]
pub(crate) struct Val {
    pub array: ArrayRef,
    pub scalar: bool,
}

impl Datum for Val {
    fn get(&self) -> (&dyn Array, bool) {
        (self.array.as_ref(), self.scalar)
    }
}

impl Val {
    fn column(array: ArrayRef) -> Self {
        Self {
            array,
            scalar: false,
        }
    }
    fn dt(&self) -> &DataType {
        self.array.data_type()
    }
    /// The full-length array.
    pub(crate) fn broadcast(&self, len: usize) -> Result<ArrayRef> {
        if !self.scalar {
            return Ok(self.array.clone());
        }
        let zeros = UInt32Array::from(vec![0u32; len]);
        Ok(arrow_select::take::take(self.array.as_ref(), &zeros, None)?)
    }
}

/// A length-1 array holding `s`, broadcast by the kernels.
fn scalar_array(s: &Scalar) -> ArrayRef {
    match s {
        Scalar::Null => Arc::new(NullArray::new(1)),
        Scalar::Bool(b) => Arc::new(BooleanArray::from(vec![*b])),
        Scalar::Int(i) => Arc::new(Int64Array::from(vec![*i])),
        Scalar::UInt(u) => Arc::new(UInt64Array::from(vec![*u])),
        Scalar::Float(f) => Arc::new(Float64Array::from(vec![*f])),
        Scalar::Str(s) => Arc::new(StringArray::from(vec![s.as_str()])),
        Scalar::Ts(ns) => Arc::new(TimestampNanosecondArray::from(vec![*ns])),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Null,
    Bool,
    Int,
    UInt,
    Float,
    Str,
    Ts,
    Other,
}

/// The coercion family of an Arrow type.
fn kind(t: &DataType) -> Kind {
    use DataType::*;
    match t {
        Null => Kind::Null,
        Boolean => Kind::Bool,
        Int8 | Int16 | Int32 | Int64 => Kind::Int,
        UInt8 | UInt16 | UInt32 | UInt64 => Kind::UInt,
        Float16 | Float32 | Float64 => Kind::Float,
        Utf8 | LargeUtf8 | Utf8View => Kind::Str,
        Dictionary(_, v) if matches!(v.as_ref(), Utf8 | LargeUtf8 | Utf8View) => Kind::Str,
        Timestamp(..) => Kind::Ts,
        _ => Kind::Other,
    }
}

fn is_numeric(k: Kind) -> bool {
    matches!(k, Kind::Int | Kind::UInt | Kind::Float)
}

/// A timestamp array as Timestamp(ns, `tz`): unit converted, tz relabelled (values are UTC).
fn ts_as_ns(array: &ArrayRef, tz: Option<Arc<str>>) -> Result<ArrayRef> {
    let DataType::Timestamp(unit, own) = array.data_type() else {
        return Ok(cast(array, &DataType::Timestamp(TimeUnit::Nanosecond, tz))?);
    };
    let ns = cast(
        array,
        &DataType::Timestamp(TimeUnit::Nanosecond, own.clone()),
    )?;
    let _ = unit;
    let ints = cast(&ns, &DataType::Int64)?;
    Ok(cast(&ints, &DataType::Timestamp(TimeUnit::Nanosecond, tz))?)
}

/// `v` cast to `target` if that loses nothing (used to cast a literal, not a column).
fn fit(v: &Val, target: &DataType) -> Option<Val> {
    if matches!(target, DataType::Dictionary(..)) {
        return None;
    }
    let (from, to) = (kind(v.dt()), kind(target));
    let compatible = from == Kind::Null
        || (is_numeric(from) && is_numeric(to))
        || (from == to && matches!(from, Kind::Str | Kind::Ts | Kind::Bool));
    if !compatible {
        return None;
    }
    let array = if from == Kind::Ts {
        let DataType::Timestamp(unit, _) = target else {
            return None;
        };
        let ns = ts_as_ns(&v.array, None).ok()?;
        let value = ns.as_primitive::<TimestampNanosecondType>().value(0);
        let factor = unit_factor(*unit);
        if value % factor != 0 {
            return None;
        }
        cast(&Int64Array::from(vec![value / factor]), target).ok()?
    } else {
        let safe = CastOptions {
            safe: true,
            ..Default::default()
        };
        let c = cast_with_options(&v.array, target, &safe).ok()?;
        if from != Kind::Null && from != Kind::Str {
            // Overflow casts to null; truncation shows in the round trip.
            let back = cast(&c, v.dt()).ok()?;
            if c.null_count() > v.array.null_count() || back.to_data() != v.array.to_data() {
                return None;
            }
        }
        c
    };
    Some(Val {
        array,
        scalar: v.scalar,
    })
}

/// The type two operands are compared or combined in (wide numeric types, as pandas).
fn common_type(a: &DataType, b: &DataType) -> Result<DataType> {
    let non_dict = |dt: &DataType| match dt {
        DataType::Dictionary(_, v)
            if matches!(
                v.as_ref(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) =>
        {
            DataType::LargeUtf8
        }
        _ => dt.clone(),
    };
    let (ka, kb) = (kind(a), kind(b));
    Ok(match (ka, kb) {
        (Kind::Null, _) => non_dict(b),
        (_, Kind::Null) => non_dict(a),
        _ if is_numeric(ka) && is_numeric(kb) => {
            if ka == Kind::Float || kb == Kind::Float {
                DataType::Float64
            } else if ka == Kind::UInt && kb == Kind::UInt {
                DataType::UInt64
            } else {
                DataType::Int64
            }
        }
        (Kind::Str, Kind::Str) => DataType::LargeUtf8,
        (Kind::Bool, Kind::Bool) => DataType::Boolean,
        (Kind::Ts, Kind::Ts) => {
            let tz = match (a, b) {
                (DataType::Timestamp(_, Some(tz)), _) | (_, DataType::Timestamp(_, Some(tz))) => {
                    Some(tz.clone())
                }
                _ => None,
            };
            DataType::Timestamp(TimeUnit::Nanosecond, tz)
        }
        _ => return Err(invalid(format!("cannot combine {a} with {b}"))),
    })
}

/// `v` cast to `target`; timestamps keep their instant when the zone label changes.
fn to_type(v: &Val, target: &DataType) -> Result<Val> {
    if v.dt() == target {
        return Ok(v.clone());
    }
    let array = match target {
        DataType::Timestamp(_, tz) if kind(v.dt()) == Kind::Ts => ts_as_ns(&v.array, tz.clone())?,
        _ => cast(&v.array, target)?,
    };
    Ok(Val {
        array,
        scalar: v.scalar,
    })
}

/// Bring two operands to one type, casting a literal rather than a column where possible.
fn unify(a: &Val, b: &Val) -> Result<(Val, Val)> {
    if a.dt() == b.dt()
        && !(matches!(a.dt(), DataType::Dictionary(..)) && kind(a.dt()) == Kind::Str)
    {
        return Ok((a.clone(), b.clone()));
    }
    if a.scalar
        && !b.scalar
        && let Some(a) = fit(a, b.dt())
    {
        return Ok((a, b.clone()));
    }
    if b.scalar
        && !a.scalar
        && let Some(b) = fit(b, a.dt())
    {
        return Ok((a.clone(), b));
    }
    let target = common_type(a.dt(), b.dt())?;
    Ok((to_type(a, &target)?, to_type(b, &target)?))
}

/// Replace missing results with `value`, leaving no null buffer.
fn fill_nulls(r: BooleanArray, value: bool) -> BooleanArray {
    match r.nulls() {
        Some(nulls) if nulls.null_count() > 0 => {
            let values = if value {
                r.values() | &!nulls.inner()
            } else {
                r.values() & nulls.inner()
            };
            BooleanArray::new(values, None)
        }
        _ => BooleanArray::new(r.values().clone(), None),
    }
}

/// NaN positions of a float array (false for other types).
fn nan_mask(array: &ArrayRef) -> Result<Option<BooleanArray>> {
    if kind(array.data_type()) != Kind::Float {
        return Ok(None);
    }
    let f = cast(array, &DataType::Float64)?;
    let mask = BooleanArray::from_unary(f.as_primitive::<Float64Type>(), |v| v.is_nan());
    Ok(Some(fill_nulls(mask, false)))
}

/// A predicate as a full-length mask; missing values are false.
pub(crate) fn mask(v: &Val, len: usize) -> Result<BooleanArray> {
    match kind(v.dt()) {
        Kind::Bool => Ok(fill_nulls(v.broadcast(len)?.as_boolean().clone(), false)),
        Kind::Null => Ok(BooleanArray::from(vec![false; len])),
        _ => Err(invalid(format!(
            "expected a boolean expression, got {}",
            v.dt()
        ))),
    }
}

fn flip_cmp(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
        other => other,
    }
}

#[inline]
fn cmp_ord<T: PartialOrd>(op: CmpOp, a: T, b: T) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

/// IEEE-754 float comparison: matches pandas NaN semantics (`!=` true, all others false)
/// in a single pass without Arrow's total_cmp + separate NaN scan.
fn cmp_float<T>(op: CmpOp, a: &Val, b: &Val) -> BooleanArray
where
    T: ArrowPrimitiveType,
    T::Native: PartialOrd + Copy,
{
    let ne = op == CmpOp::Ne;
    let (pa, pb) = (a.array.as_primitive::<T>(), b.array.as_primitive::<T>());
    let buf = match (a.scalar, b.scalar) {
        (false, true) => cmp_float_scalar(op, pa, pb, ne),
        (true, false) => cmp_float_scalar(flip_cmp(op), pb, pa, ne),
        (true, true) => {
            let bit = if pa.is_valid(0) && pb.is_valid(0) {
                cmp_ord(op, pa.value(0), pb.value(0))
            } else {
                ne
            };
            BooleanBuffer::collect_bool(1, |_| bit)
        }
        (false, false) => {
            let (va, vb) = (pa.values(), pb.values());
            if pa.null_count() == 0 && pb.null_count() == 0 {
                BooleanBuffer::collect_bool(va.len(), |i| cmp_ord(op, va[i], vb[i]))
            } else {
                BooleanBuffer::collect_bool(va.len(), |i| {
                    if pa.is_valid(i) && pb.is_valid(i) {
                        cmp_ord(op, va[i], vb[i])
                    } else {
                        ne
                    }
                })
            }
        }
    };
    BooleanArray::new(buf, None)
}

fn cmp_float_scalar<T>(
    op: CmpOp,
    col: &PrimitiveArray<T>,
    scalar: &PrimitiveArray<T>,
    ne: bool,
) -> BooleanBuffer
where
    T: ArrowPrimitiveType,
    T::Native: PartialOrd + Copy,
{
    let len = col.len();
    if scalar.is_null(0) {
        return if ne {
            BooleanBuffer::new_set(len)
        } else {
            BooleanBuffer::new_unset(len)
        };
    }
    let rhs = scalar.value(0);
    let vals = col.values();
    if col.null_count() == 0 {
        match op {
            CmpOp::Eq => BooleanBuffer::collect_bool(len, |i| vals[i] == rhs),
            CmpOp::Ne => BooleanBuffer::collect_bool(len, |i| vals[i] != rhs),
            CmpOp::Lt => BooleanBuffer::collect_bool(len, |i| vals[i] < rhs),
            CmpOp::Le => BooleanBuffer::collect_bool(len, |i| vals[i] <= rhs),
            CmpOp::Gt => BooleanBuffer::collect_bool(len, |i| vals[i] > rhs),
            CmpOp::Ge => BooleanBuffer::collect_bool(len, |i| vals[i] >= rhs),
        }
    } else {
        BooleanBuffer::collect_bool(len, |i| {
            if col.is_valid(i) {
                cmp_ord(op, vals[i], rhs)
            } else {
                ne
            }
        })
    }
}

/// Evaluate a string comparison directly when a dictionary-encoded string column is compared
/// against a string scalar.
fn cmp_dict_str_scalar(op: CmpOp, col: &Val, scalar: &Val) -> Result<Option<Val>> {
    if !matches!(col.dt(), DataType::Dictionary(..))
        || kind(col.dt()) != Kind::Str
        || !scalar.scalar
        || kind(scalar.dt()) != Kind::Str
    {
        return Ok(None);
    }
    let ne = op == CmpOp::Ne;
    if scalar.array.is_null(0) {
        let len = col.array.len();
        let buf = if ne {
            BooleanBuffer::new_set(len)
        } else {
            BooleanBuffer::new_unset(len)
        };
        return Ok(Some(Val::column(Arc::new(BooleanArray::new(buf, None)))));
    }
    let rhs = first_str(scalar.array.as_ref())?;
    let r = eval_string_pred(col.array.as_ref(), ne, |s| cmp_ord(op, s, rhs))?;
    Ok(Some(Val::column(Arc::new(r))))
}

fn first_str(array: &dyn Array) -> Result<&str> {
    if let Some(a) = array.as_string_opt::<i32>() {
        Ok(a.value(0))
    } else if let Some(a) = array.as_string_opt::<i64>() {
        Ok(a.value(0))
    } else if let Some(a) = array.as_string_view_opt() {
        Ok(a.value(0))
    } else {
        Err(invalid(format!(
            "expected a string column, got {}",
            array.data_type()
        )))
    }
}

/// A comparison with pandas semantics: NaN and missing values are false, except for `!=`.
fn compare(op: CmpOp, a: &Val, b: &Val) -> Result<Val> {
    if let Some(v) = cmp_dict_str_scalar(op, a, b)? {
        return Ok(v);
    }
    if let Some(v) = cmp_dict_str_scalar(flip_cmp(op), b, a)? {
        return Ok(v);
    }
    let (a, b) = unify(a, b)?;
    if a.dt() == &DataType::Float64 {
        return Ok(Val {
            array: Arc::new(cmp_float::<Float64Type>(op, &a, &b)),
            scalar: a.scalar && b.scalar,
        });
    }
    if a.dt() == &DataType::Float32 {
        return Ok(Val {
            array: Arc::new(cmp_float::<Float32Type>(op, &a, &b)),
            scalar: a.scalar && b.scalar,
        });
    }
    let mut r = match op {
        CmpOp::Eq => cmp::eq(&a, &b),
        CmpOp::Ne => cmp::neq(&a, &b),
        CmpOp::Lt => cmp::lt(&a, &b),
        CmpOp::Le => cmp::lt_eq(&a, &b),
        CmpOp::Gt => cmp::gt(&a, &b),
        CmpOp::Ge => cmp::gt_eq(&a, &b),
    }?;
    // Arrow orders NaN above everything; pandas says no comparison with NaN holds (Float16).
    for side in [&a, &b] {
        if let Some(nan) = nan_mask(&side.array)? {
            if nan.true_count() == 0 {
                continue;
            }
            let nan = if side.scalar {
                BooleanArray::from(vec![true; r.len()])
            } else {
                nan
            };
            r = if op == CmpOp::Ne {
                boolean::or(&r, &nan)?
            } else {
                boolean::and_not(&r, &nan)?
            };
        }
    }
    Ok(Val {
        array: Arc::new(fill_nulls(r, op == CmpOp::Ne)),
        scalar: a.scalar && b.scalar,
    })
}

/// Binary arithmetic: integers stay integers (wrapping, as NumPy) except `/`, which is float.
fn arith(op: ArithOp, a: &Val, b: &Val, len: usize) -> Result<Val> {
    let (ka, kb) = (kind(a.dt()), kind(b.dt()));
    if !(is_numeric(ka) || ka == Kind::Null) || !(is_numeric(kb) || kb == Kind::Null) {
        return Err(invalid(format!(
            "arithmetic needs numeric operands, got {} and {}",
            a.dt(),
            b.dt()
        )));
    }
    let target = if op == ArithOp::Div || ka == Kind::Float || kb == Kind::Float {
        DataType::Float64
    } else if ka == Kind::UInt && kb == Kind::UInt {
        DataType::UInt64
    } else {
        DataType::Int64
    };
    let (a, b) = (to_type(a, &target)?, to_type(b, &target)?);
    let scalar = a.scalar && b.scalar;
    // Fast direct slice path for non-null Float64 arithmetic (avoids Arrow kernel/null overhead).
    if target == DataType::Float64
        && !scalar
        && matches!(
            op,
            ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div
        )
        && a.array.null_count() == 0
        && b.array.null_count() == 0
    {
        let av = a.array.as_primitive::<Float64Type>().values();
        let bv = b.array.as_primitive::<Float64Type>().values();
        let out: Vec<f64> = match (a.scalar, b.scalar) {
            (false, false) => match op {
                ArithOp::Add => av.iter().zip(bv.iter()).map(|(&x, &y)| x + y).collect(),
                ArithOp::Sub => av.iter().zip(bv.iter()).map(|(&x, &y)| x - y).collect(),
                ArithOp::Mul => av.iter().zip(bv.iter()).map(|(&x, &y)| x * y).collect(),
                ArithOp::Div => av.iter().zip(bv.iter()).map(|(&x, &y)| x / y).collect(),
                ArithOp::Pow => unreachable!(),
            },
            (false, true) => {
                let s = bv[0];
                match op {
                    ArithOp::Add => av.iter().map(|&x| x + s).collect(),
                    ArithOp::Sub => av.iter().map(|&x| x - s).collect(),
                    ArithOp::Mul => av.iter().map(|&x| x * s).collect(),
                    ArithOp::Div => av.iter().map(|&x| x / s).collect(),
                    ArithOp::Pow => unreachable!(),
                }
            }
            (true, false) => {
                let s = av[0];
                match op {
                    ArithOp::Add => bv.iter().map(|&y| s + y).collect(),
                    ArithOp::Sub => bv.iter().map(|&y| s - y).collect(),
                    ArithOp::Mul => bv.iter().map(|&y| s * y).collect(),
                    ArithOp::Div => bv.iter().map(|&y| s / y).collect(),
                    ArithOp::Pow => unreachable!(),
                }
            }
            (true, true) => unreachable!(),
        };
        return Ok(Val::column(Arc::new(Float64Array::from(out))));
    }
    let array: ArrayRef = match op {
        ArithOp::Add => numeric::add_wrapping(&a, &b)?,
        ArithOp::Sub => numeric::sub_wrapping(&a, &b)?,
        ArithOp::Mul => numeric::mul_wrapping(&a, &b)?,
        ArithOp::Div => numeric::div(&a, &b)?,
        ArithOp::Pow => {
            let n = if scalar { 1 } else { len };
            let (x, y) = (a.broadcast(n)?, b.broadcast(n)?);
            match target {
                DataType::Float64 => Arc::new(binary::<_, _, _, Float64Type>(
                    x.as_primitive::<Float64Type>(),
                    y.as_primitive::<Float64Type>(),
                    f64::powf,
                )?),
                DataType::UInt64 => Arc::new(binary::<_, _, _, UInt64Type>(
                    x.as_primitive::<UInt64Type>(),
                    y.as_primitive::<UInt64Type>(),
                    |x, y| x.wrapping_pow(u32::try_from(y).unwrap_or(u32::MAX)),
                )?),
                _ => {
                    let y = y.as_primitive::<Int64Type>();
                    if y.iter()
                        .flatten()
                        .any(|e| !(0..=i64::from(u32::MAX)).contains(&e))
                    {
                        return Err(invalid(
                            "integers to negative (or huge) powers are not supported",
                        ));
                    }
                    Arc::new(binary::<_, _, _, Int64Type>(
                        x.as_primitive::<Int64Type>(),
                        y,
                        |x, y| x.wrapping_pow(y as u32),
                    )?)
                }
            }
        }
    };
    Ok(Val { array, scalar })
}

/// Negation or absolute value of a numeric operand.
fn unary_arith(neg: bool, v: &Val) -> Result<Val> {
    let k = kind(v.dt());
    let target = match k {
        Kind::Float => DataType::Float64,
        Kind::Int => DataType::Int64,
        Kind::UInt if neg => DataType::Int64,
        Kind::UInt => DataType::UInt64,
        _ => {
            let what = if neg { "negation" } else { "abs" };
            return Err(invalid(format!(
                "{what} needs a numeric operand, got {}",
                v.dt()
            )));
        }
    };
    let v = to_type(v, &target)?;
    let array: ArrayRef = match (neg, &target) {
        (true, _) => numeric::neg_wrapping(v.array.as_ref())?,
        (false, DataType::Float64) => Arc::new(unary::<_, _, Float64Type>(
            v.array.as_primitive::<Float64Type>(),
            f64::abs,
        )),
        (false, DataType::Int64) => Arc::new(unary::<_, _, Int64Type>(
            v.array.as_primitive::<Int64Type>(),
            i64::wrapping_abs,
        )),
        (false, _) => v.array.clone(),
    };
    Ok(Val {
        array,
        scalar: v.scalar,
    })
}

/// Strings of any Arrow string type.
pub(crate) fn strings(array: &dyn Array) -> Result<Box<dyn Iterator<Item = Option<&str>> + '_>> {
    if let Some(a) = array.as_string_opt::<i32>() {
        Ok(Box::new(a.iter()))
    } else if let Some(a) = array.as_string_opt::<i64>() {
        Ok(Box::new(a.iter()))
    } else if let Some(a) = array.as_string_view_opt() {
        Ok(Box::new(a.iter()))
    } else {
        Err(invalid(format!(
            "expected a string column, got {}",
            array.data_type()
        )))
    }
}

/// Evaluate a string predicate directly over a concrete Arrow string array (including
/// `Dictionary(Int32, Utf8 | LargeUtf8 | Utf8View)`), avoiding per-row dynamic dispatch.
/// Null elements evaluate to `null_val`.
fn eval_string_pred(
    array: &dyn Array,
    null_val: bool,
    pred: impl Fn(&str) -> bool,
) -> Result<BooleanArray> {
    if let Some(dict) = array.as_dictionary_opt::<Int32Type>() {
        let vals = dict.values();
        let lut: Vec<bool> = eval_string_lut(vals.as_ref(), null_val, &pred)?;
        let keys = dict.keys();
        let key_vals = keys.values();
        let buf = if keys.null_count() == 0 {
            BooleanBuffer::collect_bool(keys.len(), |i| lut[key_vals[i] as usize])
        } else {
            BooleanBuffer::collect_bool(keys.len(), |i| {
                if keys.is_valid(i) {
                    lut[key_vals[i] as usize]
                } else {
                    null_val
                }
            })
        };
        return Ok(BooleanArray::new(buf, None));
    }
    if matches!(
        array.data_type(),
        DataType::Dictionary(_, v)
            if matches!(
                v.as_ref(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            )
    ) {
        let cast_arr = cast(array, &DataType::LargeUtf8)?;
        return eval_string_pred(cast_arr.as_ref(), null_val, pred);
    }
    let buf = if let Some(a) = array.as_string_opt::<i32>() {
        if a.null_count() == 0 {
            BooleanBuffer::collect_bool(a.len(), |i| pred(a.value(i)))
        } else {
            BooleanBuffer::collect_bool(a.len(), |i| {
                if a.is_valid(i) {
                    pred(a.value(i))
                } else {
                    null_val
                }
            })
        }
    } else if let Some(a) = array.as_string_opt::<i64>() {
        if a.null_count() == 0 {
            BooleanBuffer::collect_bool(a.len(), |i| pred(a.value(i)))
        } else {
            BooleanBuffer::collect_bool(a.len(), |i| {
                if a.is_valid(i) {
                    pred(a.value(i))
                } else {
                    null_val
                }
            })
        }
    } else if let Some(a) = array.as_string_view_opt() {
        if a.null_count() == 0 {
            BooleanBuffer::collect_bool(a.len(), |i| pred(a.value(i)))
        } else {
            BooleanBuffer::collect_bool(a.len(), |i| {
                if a.is_valid(i) {
                    pred(a.value(i))
                } else {
                    null_val
                }
            })
        }
    } else {
        return Err(invalid(format!(
            "expected a string column, got {}",
            array.data_type()
        )));
    };
    Ok(BooleanArray::new(buf, None))
}

/// Evaluate `pred` once per unique dictionary value.
fn eval_string_lut(
    vals: &dyn Array,
    null_val: bool,
    pred: &impl Fn(&str) -> bool,
) -> Result<Vec<bool>> {
    if let Some(a) = vals.as_string_opt::<i32>() {
        Ok((0..a.len())
            .map(|i| {
                if a.is_valid(i) {
                    pred(a.value(i))
                } else {
                    null_val
                }
            })
            .collect())
    } else if let Some(a) = vals.as_string_opt::<i64>() {
        Ok((0..a.len())
            .map(|i| {
                if a.is_valid(i) {
                    pred(a.value(i))
                } else {
                    null_val
                }
            })
            .collect())
    } else if let Some(a) = vals.as_string_view_opt() {
        Ok((0..a.len())
            .map(|i| {
                if a.is_valid(i) {
                    pred(a.value(i))
                } else {
                    null_val
                }
            })
            .collect())
    } else {
        Err(invalid(format!(
            "expected a string column, got {}",
            vals.data_type()
        )))
    }
}

/// Whether each value is one of `values`, compared in the column's family; missing is false.
fn is_in(v: &Val, values: &[Scalar], len: usize, negated: bool) -> Result<BooleanArray> {
    let array = v.broadcast(len)?;
    let dt = array.data_type().clone();
    let result = match kind(&dt) {
        Kind::Str => {
            let needles: Vec<&str> = values
                .iter()
                .filter_map(|s| match s {
                    Scalar::Str(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            if needles.is_empty() {
                BooleanArray::new(BooleanBuffer::new_unset(len), None)
            } else if needles.len() <= 8 {
                eval_string_pred(array.as_ref(), false, |s| needles.contains(&s))?
            } else {
                let set: AHashSet<&str> = needles.into_iter().collect();
                eval_string_pred(array.as_ref(), false, |s| set.contains(s))?
            }
        }
        Kind::Float => {
            let set: AHashSet<u64> = values
                .iter()
                .filter_map(|s| match s {
                    Scalar::Int(i) => Some(*i as f64),
                    Scalar::UInt(u) => Some(*u as f64),
                    Scalar::Float(f) => Some(*f),
                    _ => None,
                })
                .map(|f| (f + 0.0).to_bits())
                .collect();
            let f = cast(&array, &DataType::Float64)?;
            let f = f.as_primitive::<Float64Type>();
            let vals = f.values();
            let buf = if f.null_count() == 0 {
                BooleanBuffer::collect_bool(len, |i| set.contains(&(vals[i] + 0.0).to_bits()))
            } else {
                BooleanBuffer::collect_bool(len, |i| {
                    f.is_valid(i) && set.contains(&(vals[i] + 0.0).to_bits())
                })
            };
            BooleanArray::new(buf, None)
        }
        Kind::Int | Kind::UInt | Kind::Bool | Kind::Ts => {
            let factor = match &dt {
                DataType::Timestamp(unit, _) => unit_factor(*unit),
                _ => 1,
            };
            let set: AHashSet<i128> = values
                .iter()
                .filter_map(|s| match s {
                    Scalar::Int(i) => Some(i128::from(*i)),
                    Scalar::UInt(u) => Some(i128::from(*u)),
                    Scalar::Bool(b) => Some(i128::from(*b)),
                    Scalar::Float(f) if f.fract() == 0.0 => Some(*f as i128),
                    Scalar::Ts(ns) if ns % factor == 0 => Some(i128::from(ns / factor)),
                    _ => None,
                })
                .collect();
            let buf = if kind(&dt) == Kind::UInt {
                let u = cast(&array, &DataType::UInt64)?;
                let u = u.as_primitive::<UInt64Type>();
                let vals = u.values();
                if u.null_count() == 0 {
                    BooleanBuffer::collect_bool(len, |i| set.contains(&i128::from(vals[i])))
                } else {
                    BooleanBuffer::collect_bool(len, |i| {
                        u.is_valid(i) && set.contains(&i128::from(vals[i]))
                    })
                }
            } else {
                let i_arr = cast(&array, &DataType::Int64)?;
                let i_arr = i_arr.as_primitive::<Int64Type>();
                let vals = i_arr.values();
                if i_arr.null_count() == 0 {
                    BooleanBuffer::collect_bool(len, |i| set.contains(&i128::from(vals[i])))
                } else {
                    BooleanBuffer::collect_bool(len, |i| {
                        i_arr.is_valid(i) && set.contains(&i128::from(vals[i]))
                    })
                }
            };
            BooleanArray::new(buf, None)
        }
        Kind::Null => BooleanArray::new(BooleanBuffer::new_unset(len), None),
        Kind::Other => return Err(invalid(format!("isin is not supported for {dt}"))),
    };
    Ok(if negated {
        BooleanArray::new(!result.values(), None)
    } else {
        result
    })
}

/// Evaluate `lhs op rhs`, fusing two-step Float64 `(a * b) +/- c` or `c +/- (a * b)` in one pass
/// when `a * b` itself evaluates in Float64 (at least one factor is float) and all operands are
/// non-null. Operands are evaluated at most once even when fusion does not apply, keeping nested
/// arithmetic strictly linear.
fn eval_arith(op: ArithOp, lhs: &Expr, rhs: &Expr, batch: &RecordBatch, len: usize) -> Result<Val> {
    if matches!(op, ArithOp::Add | ArithOp::Sub)
        && let Some((mul_a, mul_b, other, mul_on_left)) = match (lhs, rhs) {
            (Expr::Arith(ArithOp::Mul, a, b), c) => Some((a.as_ref(), b.as_ref(), c, true)),
            (c, Expr::Arith(ArithOp::Mul, a, b)) => Some((a.as_ref(), b.as_ref(), c, false)),
            _ => None,
        }
    {
        let (va, vb, vc) = (
            eval(mul_a, batch)?,
            eval(mul_b, batch)?,
            eval(other, batch)?,
        );
        let (ka, kb, kc) = (kind(va.dt()), kind(vb.dt()), kind(vc.dt()));
        let can_fuse = is_numeric(ka)
            && is_numeric(kb)
            && is_numeric(kc)
            // Require `a * b` itself to evaluate in Float64 so `(int * int) +/- float` preserves
            // wrapping Int64 multiplication semantics and precision.
            && (ka == Kind::Float || kb == Kind::Float)
            && va.array.null_count() == 0
            && vb.array.null_count() == 0
            && vc.array.null_count() == 0
            && !(va.scalar && vb.scalar && vc.scalar);
        if can_fuse {
            let (fa, fb, fc) = (
                to_type(&va, &DataType::Float64)?,
                to_type(&vb, &DataType::Float64)?,
                to_type(&vc, &DataType::Float64)?,
            );
            let av = fa.array.as_primitive::<Float64Type>().values();
            let bv = fb.array.as_primitive::<Float64Type>().values();
            let cv = fc.array.as_primitive::<Float64Type>().values();
            let fused: Option<Vec<f64>> = match (fa.scalar, fb.scalar, fc.scalar, op, mul_on_left) {
                (false, true, false, ArithOp::Add, _) => {
                    let s = bv[0];
                    Some(av.iter().zip(cv.iter()).map(|(&x, &y)| x * s + y).collect())
                }
                (true, false, false, ArithOp::Add, _) => {
                    let s = av[0];
                    Some(bv.iter().zip(cv.iter()).map(|(&x, &y)| s * x + y).collect())
                }
                (false, true, false, ArithOp::Sub, true) => {
                    let s = bv[0];
                    Some(av.iter().zip(cv.iter()).map(|(&x, &y)| x * s - y).collect())
                }
                (false, true, false, ArithOp::Sub, false) => {
                    let s = bv[0];
                    Some(av.iter().zip(cv.iter()).map(|(&x, &y)| y - x * s).collect())
                }
                (true, false, false, ArithOp::Sub, true) => {
                    let s = av[0];
                    Some(bv.iter().zip(cv.iter()).map(|(&x, &y)| s * x - y).collect())
                }
                (true, false, false, ArithOp::Sub, false) => {
                    let s = av[0];
                    Some(bv.iter().zip(cv.iter()).map(|(&x, &y)| y - s * x).collect())
                }
                (false, false, false, ArithOp::Add, _) => Some(
                    av.iter()
                        .zip(bv.iter())
                        .zip(cv.iter())
                        .map(|((&x, &y), &z)| x * y + z)
                        .collect(),
                ),
                (false, false, false, ArithOp::Sub, true) => Some(
                    av.iter()
                        .zip(bv.iter())
                        .zip(cv.iter())
                        .map(|((&x, &y), &z)| x * y - z)
                        .collect(),
                ),
                (false, false, false, ArithOp::Sub, false) => Some(
                    av.iter()
                        .zip(bv.iter())
                        .zip(cv.iter())
                        .map(|((&x, &y), &z)| z - x * y)
                        .collect(),
                ),
                (false, false, true, ArithOp::Add, _) => {
                    let s = cv[0];
                    Some(av.iter().zip(bv.iter()).map(|(&x, &y)| x * y + s).collect())
                }
                (false, false, true, ArithOp::Sub, true) => {
                    let s = cv[0];
                    Some(av.iter().zip(bv.iter()).map(|(&x, &y)| x * y - s).collect())
                }
                (false, false, true, ArithOp::Sub, false) => {
                    let s = cv[0];
                    Some(av.iter().zip(bv.iter()).map(|(&x, &y)| s - x * y).collect())
                }
                _ => None,
            };
            if let Some(out) = fused {
                return Ok(Val::column(Arc::new(Float64Array::from(out))));
            }
        }
        let prod = arith(ArithOp::Mul, &va, &vb, len)?;
        return if mul_on_left {
            arith(op, &prod, &vc, len)
        } else {
            arith(op, &vc, &prod, len)
        };
    }
    arith(op, &eval(lhs, batch)?, &eval(rhs, batch)?, len)
}

/// Evaluate `expr` over `batch`.
pub(crate) fn eval(expr: &Expr, batch: &RecordBatch) -> Result<Val> {
    let len = batch.num_rows();
    Ok(match expr {
        Expr::Col(name) => {
            let i = batch
                .schema()
                .index_of(name)
                .map_err(|_| invalid(format!("column '{name}' does not exist")))?;
            Val::column(batch.column(i).clone())
        }
        Expr::Lit(s) => Val {
            array: scalar_array(s),
            scalar: true,
        },
        Expr::Cmp(op, a, b) => compare(*op, &eval(a, batch)?, &eval(b, batch)?)?,
        Expr::Arith(op, a, b) => eval_arith(*op, a, b, batch, len)?,
        Expr::Logic(op, a, b) => {
            let (a, b) = (mask(&eval(a, batch)?, len)?, mask(&eval(b, batch)?, len)?);
            let r = match op {
                LogicOp::And => boolean::and(&a, &b)?,
                LogicOp::Or => boolean::or(&a, &b)?,
                LogicOp::Xor => cmp::neq(&a, &b)?,
            };
            Val::column(Arc::new(r))
        }
        Expr::Not(a) => Val::column(Arc::new(boolean::not(&mask(&eval(a, batch)?, len)?)?)),
        Expr::Neg(a) => unary_arith(true, &eval(a, batch)?)?,
        Expr::Abs(a) => unary_arith(false, &eval(a, batch)?)?,
        Expr::IsNull(a, negated) => {
            let array = eval(a, batch)?.broadcast(len)?;
            let mut r = boolean::is_null(array.as_ref())?;
            if let Some(nan) = nan_mask(&array)? {
                r = boolean::or(&r, &nan)?;
            }
            if *negated {
                r = boolean::not(&r)?;
            }
            Val::column(Arc::new(r))
        }
        Expr::IsIn(a, values, negated) => {
            Val::column(Arc::new(is_in(&eval(a, batch)?, values, len, *negated)?))
        }
        Expr::Regex(a, re) => {
            let array = eval(a, batch)?.broadcast(len)?;
            let r = eval_string_pred(array.as_ref(), false, |s| re.is_match(s))?;
            Val::column(Arc::new(r))
        }
        Expr::Where(c, a, b) => {
            let m = mask(&eval(c, batch)?, len)?;
            let (a, b) = unify(&eval(a, batch)?, &eval(b, batch)?)?;
            if a.dt() == &DataType::Float64
                && !a.scalar
                && !b.scalar
                && a.array.null_count() == 0
                && b.array.null_count() == 0
            {
                let av = a.array.as_primitive::<Float64Type>().values();
                let bv = b.array.as_primitive::<Float64Type>().values();
                let mut out = Vec::with_capacity(len);
                let chunks = m.values().bit_chunks();
                let mut idx = 0usize;
                for mut word in chunks.iter() {
                    for _ in 0..64 {
                        out.push(if (word & 1) != 0 { av[idx] } else { bv[idx] });
                        word >>= 1;
                        idx += 1;
                    }
                }
                let mut rem = chunks.remainder_bits();
                while idx < len {
                    out.push(if (rem & 1) != 0 { av[idx] } else { bv[idx] });
                    rem >>= 1;
                    idx += 1;
                }
                Val::column(Arc::new(Float64Array::from(out)))
            } else {
                Val::column(arrow_select::zip::zip(&m, &a, &b)?)
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{Field, Schema};
    use serde_json::json;

    fn batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, true),
            Field::new("f", DataType::Float64, true),
            Field::new("s", DataType::LargeUtf8, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![
                    Some(1),
                    None,
                    Some(3),
                    Some(4),
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(1.0),
                    Some(f64::NAN),
                    None,
                    Some(4.5),
                ])),
                Arc::new(arrow_array::LargeStringArray::from(vec![
                    Some("ab"),
                    Some("cd"),
                    None,
                    Some("abc"),
                ])),
            ],
        )
        .unwrap()
    }

    fn run(e: Json) -> Vec<bool> {
        let b = batch();
        let v = eval(&parse(&e).unwrap(), &b).unwrap();
        mask(&v, b.num_rows())
            .unwrap()
            .iter()
            .map(Option::unwrap)
            .collect()
    }

    fn op(name: &str, a: Json, b: Json) -> Json {
        json!({"op": name, "args": [a, b]})
    }

    /// NaN and missing values compare like pandas (`!=` true, everything else false).
    #[test]
    fn nan_and_missing_follow_pandas() {
        let f = || json!({"col": "f"});
        assert_eq!(
            run(op("eq", f(), json!({"value": 1}))),
            [true, false, false, false]
        );
        assert_eq!(
            run(op("ne", f(), json!({"value": 1}))),
            [false, true, true, true]
        );
        assert_eq!(
            run(op("gt", f(), json!({"value": 0}))),
            [true, false, false, true]
        );
        assert_eq!(run(op("ne", f(), f())), [false, true, true, false]);
        assert_eq!(
            run(json!({"op": "isnull", "args": [f()]})),
            [false, true, true, false]
        );
        let i = || json!({"col": "i"});
        assert_eq!(
            run(op("le", i(), json!({"value": 3}))),
            [true, false, true, false]
        );
        assert_eq!(
            run(json!({"op": "not", "args": [op("le", i(), json!({"value": 3}))]})),
            [false, true, false, true]
        );
    }

    /// A literal that does not fit the column type promotes the comparison instead of truncating.
    #[test]
    fn literals_cast_without_losing_precision() {
        let i = || json!({"col": "i"});
        // 2.5 does not fit Int32: compare as float instead of truncating to 2.
        assert_eq!(
            run(op("gt", i(), json!({"value": 2.5}))),
            [false, false, true, true]
        );
        // Out of Int32 range: no row matches, nothing overflows.
        assert_eq!(
            run(op("lt", i(), json!({"value": 5_000_000_000_i64}))),
            [true, false, true, true]
        );
    }

    /// String membership, regex search and `where` picking between a column and a literal.
    #[test]
    fn strings_isin_regex_and_where() {
        let s = || json!({"col": "s"});
        assert_eq!(
            run(json!({"op": "isin", "args": [s()], "values": ["ab", "zz"]})),
            [true, false, false, false]
        );
        assert_eq!(
            run(json!({"op": "isnotin", "args": [s()], "values": ["ab"]})),
            [false, true, true, true]
        );
        assert_eq!(
            run(json!({"op": "regex_match", "args": [s()], "pattern": "^ab"})),
            [true, false, false, true]
        );
        let picked = json!({"op": "where", "args": [
            op("gt", json!({"col": "i"}), json!({"value": 2})),
            json!({"col": "i"}),
            json!({"value": 0.5})
        ]});
        let b = batch();
        let v = eval(&parse(&picked).unwrap(), &b).unwrap();
        let got: Vec<Option<f64>> = v.array.as_primitive::<Float64Type>().iter().collect();
        assert_eq!(got, [Some(0.5), Some(0.5), Some(3.0), Some(4.0)]);
    }

    #[test]
    fn arithmetic_promotes_like_pandas() {
        let b = batch();
        let e = op("add", json!({"col": "i"}), json!({"value": 1}));
        let v = eval(&parse(&e).unwrap(), &b).unwrap();
        assert_eq!(v.dt(), &DataType::Int64);
        let e = op("div", json!({"col": "i"}), json!({"value": 2}));
        let v = eval(&parse(&e).unwrap(), &b).unwrap();
        let got: Vec<Option<f64>> = v.array.as_primitive::<Float64Type>().iter().collect();
        assert_eq!(got, [Some(0.5), None, Some(1.5), Some(2.0)]);
        let e = op("pow", json!({"col": "i"}), json!({"value": 2}));
        let v = eval(&parse(&e).unwrap(), &b).unwrap();
        let got: Vec<Option<i64>> = v.array.as_primitive::<Int64Type>().iter().collect();
        assert_eq!(got, [Some(1), None, Some(9), Some(16)]);
    }

    /// Malformed trees fail to parse; type errors fail at evaluation.
    #[test]
    fn rejects_bad_input() {
        for bad in [
            json!(1),
            json!({"op": "gt", "args": [{"col": "i"}]}),
            json!({"op": "bogus", "args": [{"col": "i"}, {"col": "i"}]}),
            json!({"op": "isin", "args": [{"col": "i"}]}),
            json!({"op": "regex_match", "args": [{"col": "s"}], "pattern": "("}),
        ] {
            assert!(parse(&bad).is_err(), "accepted {bad}");
        }
        let b = batch();
        for bad in [
            op("add", json!({"col": "s"}), json!({"value": 1})),
            op("gt", json!({"col": "s"}), json!({"value": 1})),
            op("gt", json!({"col": "nope"}), json!({"value": 1})),
        ] {
            assert!(eval(&parse(&bad).unwrap(), &b).is_err(), "evaluated {bad}");
        }
    }

    #[test]
    fn regex_fast_paths_match_regex_crate_including_newlines() {
        let patterns = [
            "foo", "^foo", "foo$", "^foo$", "7$", "a.b", "a+b", "a\\$b", "(ab|cd)", "", "^$",
        ];
        let inputs = [
            "",
            "foo",
            "foobar",
            "barfoo",
            "bar\nfoo",
            "foo\nbar",
            "ord-007",
            "ord-007\n",
            "a.b",
            "axb",
            "aab",
            "a$b",
            "ab",
            "cd",
        ];
        for pat in patterns {
            let matcher = RegexMatcher::compile(pat).unwrap();
            let reference = Regex::new(pat).unwrap();
            for s in inputs {
                assert_eq!(
                    matcher.is_match(s),
                    reference.is_match(s),
                    "pattern={pat:?} input={s:?}"
                );
            }
        }
    }

    #[test]
    fn dict_strings_and_fused_float_eval_match_reference() {
        use arrow_array::DictionaryArray;
        let dict: DictionaryArray<Int32Type> = vec![Some("AAA"), None, Some("BBB"), Some("AAA")]
            .into_iter()
            .collect();
        let a = Float64Array::from(vec![1.5, f64::NAN, -2.0, 4.0]);
        let b = Float64Array::from(vec![0.5, 1.0, 3.0, -1.0]);
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "t",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("a", DataType::Float64, false),
            Field::new("b", DataType::Float64, false),
        ]));
        let rb =
            RecordBatch::try_new(schema, vec![Arc::new(dict), Arc::new(a), Arc::new(b)]).unwrap();

        // Dict equality, inequality, isin, regex_match.
        let t = || json!({"col": "t"});
        let eval_mask = |j: Json| -> Vec<bool> {
            mask(&eval(&parse(&j).unwrap(), &rb).unwrap(), rb.num_rows())
                .unwrap()
                .iter()
                .map(Option::unwrap)
                .collect()
        };
        assert_eq!(
            eval_mask(op("eq", t(), json!({"value": "AAA"}))),
            [true, false, false, true]
        );
        assert_eq!(
            eval_mask(op("ne", t(), json!({"value": "AAA"}))),
            [false, true, true, false]
        );
        assert_eq!(
            eval_mask(json!({"op": "isin", "args": [t()], "values": ["BBB"]})),
            [false, false, true, false]
        );
        assert_eq!(
            eval_mask(json!({"op": "regex_match", "args": [t()], "pattern": "^A"})),
            [true, false, false, true]
        );

        // Fused `a * 2 + b` (including NaN) and non-null `where(a > 0, a, b)` spanning >64 rows.
        let fused = op(
            "add",
            op("mul", json!({"col": "a"}), json!({"value": 2.0})),
            json!({"col": "b"}),
        );
        let res = eval(&parse(&fused).unwrap(), &rb).unwrap();
        let vals = res.array.as_primitive::<Float64Type>();
        assert_eq!(vals.value(0), 3.5);
        assert!(vals.value(1).is_nan());
        assert_eq!(vals.value(2), -1.0);
        assert_eq!(vals.value(3), 7.0);

        let n = 135;
        let big_a = Float64Array::from_iter_values(
            (0..n).map(|i| if i % 3 == 0 { -(i as f64) } else { i as f64 }),
        );
        let big_b = Float64Array::from_iter_values((0..n).map(|i| 1000.0 + i as f64));
        let big = RecordBatch::try_from_iter(vec![
            ("a", Arc::new(big_a) as ArrayRef),
            ("b", Arc::new(big_b) as ArrayRef),
        ])
        .unwrap();
        let wh = json!({"op": "where", "args": [
            op("gt", json!({"col": "a"}), json!({"value": 0.0})),
            json!({"col": "a"}),
            json!({"col": "b"})
        ]});
        let picked = eval(&parse(&wh).unwrap(), &big).unwrap();
        let pv = picked.array.as_primitive::<Float64Type>();
        for i in 0..n {
            let expected = if i % 3 == 0 || i == 0 {
                1000.0 + i as f64
            } else {
                i as f64
            };
            assert_eq!(pv.value(i), expected, "row {i}");
        }
    }

    #[test]
    fn fused_mul_add_int_semantics_and_linear_nesting() {
        // `(int64 * int64) + float64` must wrap Int64 multiply before converting to Float64,
        // matching pandas and two-step evaluation (not converting ints to f64 before multiply).
        let a = Int64Array::from(vec![1i64 << 62, (1i64 << 53) + 1]);
        let b = Int64Array::from(vec![4i64, 3i64]);
        let c = Float64Array::from(vec![0.5, 0.0]);
        let rb = RecordBatch::try_from_iter(vec![
            ("a", Arc::new(a) as ArrayRef),
            ("b", Arc::new(b) as ArrayRef),
            ("c", Arc::new(c) as ArrayRef),
        ])
        .unwrap();
        let e = parse(&op(
            "add",
            op("mul", json!({"col": "a"}), json!({"col": "b"})),
            json!({"col": "c"}),
        ))
        .unwrap();
        let got = eval(&e, &rb).unwrap();
        let vals = got.array.as_primitive::<Float64Type>();
        assert_eq!(vals.value(0), 0.5);
        assert_eq!(vals.value(1), (((1i64 << 53) + 1).wrapping_mul(3)) as f64);

        // Deeply nested Horner polynomial `(((x * x + 1) * x + 1) ...)` must remain linear in
        // depth (not exponential O(2^d)).
        let x = Float64Array::from_iter_values((0..1024).map(|i| (i as f64) * 1e-4));
        let rb_x = RecordBatch::try_from_iter(vec![("x", Arc::new(x) as ArrayRef)]).unwrap();
        let mut horner = json!({"col": "x"});
        for _ in 0..30 {
            horner = op(
                "add",
                op("mul", horner, json!({"col": "x"})),
                json!({"value": 1.0}),
            );
        }
        let parsed = parse(&horner).unwrap();
        let out = eval(&parsed, &rb_x).unwrap();
        assert_eq!(out.array.len(), 1024);
        assert_eq!(out.array.as_primitive::<Float64Type>().value(0), 1.0);
    }

    #[test]
    fn dict_vs_dict_null_categorical_and_signed_zero_comparisons() {
        use arrow_array::DictionaryArray;
        use arrow_array::types::Int8Type;

        let d1: DictionaryArray<Int32Type> =
            vec![Some("AAA"), None, Some("BBB")].into_iter().collect();
        let d2: DictionaryArray<Int32Type> = vec![Some("AAA"), Some("AAA"), Some("CCC")]
            .into_iter()
            .collect();
        let cat: DictionaryArray<Int8Type> =
            vec![Some("red"), None, Some("blue")].into_iter().collect();
        let f64s = Float64Array::from(vec![-0.0, 0.0, f64::NAN]);
        let f32s = arrow_array::Float32Array::from(vec![-0.0f32, 0.0f32, f32::NAN]);
        let flag = BooleanArray::from(vec![true, false, true]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("d1", d1.data_type().clone(), true),
            Field::new("d2", d2.data_type().clone(), true),
            Field::new("cat", cat.data_type().clone(), true),
            Field::new("f64", DataType::Float64, true),
            Field::new("f32", DataType::Float32, true),
            Field::new("flag", DataType::Boolean, false),
        ]));
        let rb = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(d1),
                Arc::new(d2),
                Arc::new(cat),
                Arc::new(f64s),
                Arc::new(f32s),
                Arc::new(flag),
            ],
        )
        .unwrap();
        let run = |j: Json| -> Vec<bool> {
            mask(&eval(&parse(&j).unwrap(), &rb).unwrap(), rb.num_rows())
                .unwrap()
                .iter()
                .map(Option::unwrap)
                .collect()
        };
        // Dictionary vs Dictionary and Dictionary vs Null.
        assert_eq!(
            run(op("eq", json!({"col": "d1"}), json!({"col": "d2"}))),
            [true, false, false]
        );
        assert_eq!(
            run(op("eq", json!({"col": "d1"}), json!({"value": null}))),
            [false, false, false]
        );
        // `where(flag, dict1, dict2) == "AAA"`.
        let wh = json!({"op": "where", "args": [
            json!({"col": "flag"}),
            json!({"col": "d1"}),
            json!({"col": "d2"})
        ]});
        assert_eq!(
            run(op("eq", wh, json!({"value": "AAA"}))),
            [true, true, false]
        );
        // Int8-keyed Dictionary (pandas Categorical) works with ==, !=, <, isin, regex_match.
        assert_eq!(
            run(op("eq", json!({"col": "cat"}), json!({"value": "red"}))),
            [true, false, false]
        );
        assert_eq!(
            run(op("ne", json!({"col": "cat"}), json!({"value": "red"}))),
            [false, true, true]
        );
        assert_eq!(
            run(json!({"op": "isin", "args": [{"col": "cat"}], "values": ["blue"]})),
            [false, false, true]
        );
        assert_eq!(
            run(json!({"op": "regex_match", "args": [{"col": "cat"}], "pattern": "^b"})),
            [false, false, true]
        );
        // IEEE-754 signed zero semantics (`-0.0 == 0.0` is true, `-0.0 < 0.0` is false).
        for col in ["f64", "f32"] {
            assert_eq!(
                run(op("eq", json!({"col": col}), json!({"value": 0.0}))),
                [true, true, false]
            );
            assert_eq!(
                run(op("lt", json!({"col": col}), json!({"value": 0.0}))),
                [false, false, false]
            );
            assert_eq!(
                run(op("ne", json!({"col": col}), json!({"value": 0.0}))),
                [false, false, true]
            );
        }
    }
}
