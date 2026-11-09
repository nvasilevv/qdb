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

use std::collections::HashSet;
use std::sync::Arc;

use arrow_arith::arity::{binary, unary};
use arrow_arith::{boolean, numeric};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type, TimestampNanosecondType, UInt64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Datum, Float64Array, Int64Array, NullArray, RecordBatch,
    StringArray, TimestampNanosecondArray, UInt32Array, UInt64Array,
};
use arrow_cast::{CastOptions, cast, cast_with_options};
use arrow_ord::cmp;
use arrow_schema::{DataType, TimeUnit};
use regex::Regex;
use serde_json::Value as Json;

use crate::error::{QdbError, Result};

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
    Regex(Box<Expr>, Regex),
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
    let mut args: Vec<Expr> = match map.get("args") {
        Some(Json::Array(items)) => items.iter().map(parse).collect::<Result<_>>()?,
        None => Vec::new(),
        Some(other) => return Err(invalid(format!("'args' must be a list, got {other}"))),
    };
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
        "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
            let c = match op {
                "eq" => CmpOp::Eq,
                "ne" => CmpOp::Ne,
                "lt" => CmpOp::Lt,
                "le" => CmpOp::Le,
                "gt" => CmpOp::Gt,
                _ => CmpOp::Ge,
            };
            Expr::Cmp(c, next(), next())
        }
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
            let re = Regex::new(pattern).map_err(|e| invalid(format!("bad regex: {e}")))?;
            Expr::Regex(next(), re)
        }
        "where" => Expr::Where(next(), next(), next()),
        other => return Err(invalid(format!("unknown operator '{other}'"))),
    })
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
        Timestamp(..) => Kind::Ts,
        _ => Kind::Other,
    }
}

fn is_numeric(k: Kind) -> bool {
    matches!(k, Kind::Int | Kind::UInt | Kind::Float)
}

/// Nanoseconds per tick of `unit`.
fn unit_factor(unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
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
    let (ka, kb) = (kind(a), kind(b));
    Ok(match (ka, kb) {
        (Kind::Null, _) => b.clone(),
        (_, Kind::Null) => a.clone(),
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
    if a.dt() == b.dt() {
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

/// A comparison with pandas semantics: NaN and missing values are false, except for `!=`.
fn compare(op: CmpOp, a: &Val, b: &Val) -> Result<Val> {
    let (a, b) = unify(a, b)?;
    let mut r = match op {
        CmpOp::Eq => cmp::eq(&a, &b),
        CmpOp::Ne => cmp::neq(&a, &b),
        CmpOp::Lt => cmp::lt(&a, &b),
        CmpOp::Le => cmp::lt_eq(&a, &b),
        CmpOp::Gt => cmp::gt(&a, &b),
        CmpOp::Ge => cmp::gt_eq(&a, &b),
    }?;
    // Arrow orders NaN above everything; pandas says no comparison with NaN holds.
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

/// Whether each value is one of `values`, compared in the column's family; missing is false.
fn is_in(v: &Val, values: &[Scalar], len: usize) -> Result<Vec<bool>> {
    let array = v.broadcast(len)?;
    let dt = array.data_type().clone();
    Ok(match kind(&dt) {
        Kind::Str => {
            let set: HashSet<&str> = values
                .iter()
                .filter_map(|s| match s {
                    Scalar::Str(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            strings(array.as_ref())?
                .map(|s| s.is_some_and(|s| set.contains(s)))
                .collect()
        }
        Kind::Float => {
            let set: HashSet<u64> = values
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
            f.as_primitive::<Float64Type>()
                .iter()
                .map(|x| x.is_some_and(|x| set.contains(&(x + 0.0).to_bits())))
                .collect()
        }
        Kind::Int | Kind::UInt | Kind::Bool | Kind::Ts => {
            let factor = match &dt {
                DataType::Timestamp(unit, _) => unit_factor(*unit),
                _ => 1,
            };
            let set: HashSet<i128> = values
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
            let hit = |x: Option<i128>| x.is_some_and(|x| set.contains(&x));
            if kind(&dt) == Kind::UInt {
                let u = cast(&array, &DataType::UInt64)?;
                let u = u.as_primitive::<UInt64Type>();
                u.iter().map(|x| hit(x.map(i128::from))).collect()
            } else {
                let i = cast(&array, &DataType::Int64)?;
                let i = i.as_primitive::<Int64Type>();
                i.iter().map(|x| hit(x.map(i128::from))).collect()
            }
        }
        Kind::Null => vec![false; len],
        Kind::Other => return Err(invalid(format!("isin is not supported for {dt}"))),
    })
}

/// Evaluate `expr` over `batch`.
pub(crate) fn eval(expr: &Expr, batch: &RecordBatch) -> Result<Val> {
    let len = batch.num_rows();
    let bools = |b: Vec<bool>| Val::column(Arc::new(BooleanArray::from(b)));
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
        Expr::Arith(op, a, b) => arith(*op, &eval(a, batch)?, &eval(b, batch)?, len)?,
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
            let mut r = is_in(&eval(a, batch)?, values, len)?;
            if *negated {
                r.iter_mut().for_each(|x| *x = !*x);
            }
            bools(r)
        }
        Expr::Regex(a, re) => {
            let array = eval(a, batch)?.broadcast(len)?;
            bools(
                strings(array.as_ref())?
                    .map(|s| s.is_some_and(|s| re.is_match(s)))
                    .collect(),
            )
        }
        Expr::Where(c, a, b) => {
            let m = mask(&eval(c, batch)?, len)?;
            let (a, b) = unify(&eval(a, batch)?, &eval(b, batch)?)?;
            Val::column(arrow_select::zip::zip(&m, &a, &b)?)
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
}
