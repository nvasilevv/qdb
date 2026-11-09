//! JSON expression trees, the wire format between a Python `QueryBuilder` and the engine.
//!
//! ```json
//! {"op": "and", "args": [
//!     {"op": "gt", "args": [{"col": "price"}, {"lit": 100}]},
//!     {"op": "isin", "args": [{"col": "ticker"}], "values": ["AAPL", "MSFT"]}
//! ]}
//! ```
//!
//! Nodes: `{"col": name}`, `{"lit": json scalar}`, `{"ts": ns, "tz": optional}` and
//! `{"op": name, "args": [...]}` with ops `eq ne lt le gt ge and or not add sub mul truediv
//! isnull notnull isin isnotin regex_match` (`isin`/`isnotin` take `values`).

use datafusion::common::{Column, ScalarValue};
use datafusion::functions::regex::expr_fn::regexp_like;
use datafusion::logical_expr::{Expr, Operator, binary_expr, lit};
use qdb_core::{QdbError, Result};
use serde_json::Value;

/// A column reference by exact name (no relation or dot parsing).
pub fn column(name: &str) -> Expr {
    Expr::Column(Column::from_name(name))
}

fn invalid(msg: impl Into<String>) -> QdbError {
    QdbError::InvalidInput(msg.into())
}

fn scalar(value: &Value) -> Result<ScalarValue> {
    Ok(match value {
        Value::Null => ScalarValue::Null,
        Value::Bool(b) => ScalarValue::Boolean(Some(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                ScalarValue::Int64(Some(i))
            } else if let Some(u) = n.as_u64() {
                ScalarValue::UInt64(Some(u))
            } else {
                ScalarValue::Float64(n.as_f64())
            }
        }
        Value::String(s) => ScalarValue::Utf8(Some(s.clone())),
        other => return Err(invalid(format!("expected a scalar literal, got {other}"))),
    })
}

/// Parse a JSON expression tree into a DataFusion expression.
pub fn parse(node: &Value) -> Result<Expr> {
    let Value::Object(map) = node else {
        return Err(invalid(format!(
            "expected an expression object, got {node}"
        )));
    };
    if let Some(name) = map.get("col") {
        let name = name
            .as_str()
            .ok_or_else(|| invalid("'col' must be a string"))?;
        return Ok(column(name));
    }
    if let Some(value) = map.get("lit") {
        return Ok(lit(scalar(value)?));
    }
    if let Some(ns) = map.get("ts") {
        let ns = ns
            .as_i64()
            .ok_or_else(|| invalid("'ts' must be an integer (ns since the epoch)"))?;
        let tz = map.get("tz").and_then(Value::as_str).map(Into::into);
        return Ok(lit(ScalarValue::TimestampNanosecond(Some(ns), tz)));
    }
    let op = map.get("op").and_then(Value::as_str).ok_or_else(|| {
        invalid(format!(
            "expression needs 'col', 'lit', 'ts' or 'op': {node}"
        ))
    })?;
    let args: Vec<Expr> = match map.get("args") {
        Some(Value::Array(items)) => items.iter().map(parse).collect::<Result<_>>()?,
        None => Vec::new(),
        Some(other) => return Err(invalid(format!("'args' must be a list, got {other}"))),
    };
    let arity = |n: usize| -> Result<()> {
        if args.len() == n {
            Ok(())
        } else {
            Err(invalid(format!(
                "'{op}' takes {n} argument(s), got {}",
                args.len()
            )))
        }
    };
    let binary = |operator: Operator| -> Result<Expr> {
        arity(2)?;
        Ok(binary_expr(args[0].clone(), operator, args[1].clone()))
    };
    match op {
        "eq" => binary(Operator::Eq),
        "ne" => binary(Operator::NotEq),
        "lt" => binary(Operator::Lt),
        "le" => binary(Operator::LtEq),
        "gt" => binary(Operator::Gt),
        "ge" => binary(Operator::GtEq),
        "and" => binary(Operator::And),
        "or" => binary(Operator::Or),
        "add" => binary(Operator::Plus),
        "sub" => binary(Operator::Minus),
        "mul" => binary(Operator::Multiply),
        "truediv" => binary(Operator::Divide),
        "not" => {
            arity(1)?;
            Ok(Expr::Not(Box::new(args[0].clone())))
        }
        "isnull" => {
            arity(1)?;
            Ok(args[0].clone().is_null())
        }
        "notnull" => {
            arity(1)?;
            Ok(args[0].clone().is_not_null())
        }
        "isin" | "isnotin" => {
            arity(1)?;
            let values = match map.get("values") {
                Some(Value::Array(v)) => v
                    .iter()
                    .map(|v| scalar(v).map(lit))
                    .collect::<Result<Vec<_>>>()?,
                _ => return Err(invalid(format!("'{op}' needs a 'values' list"))),
            };
            Ok(args[0].clone().in_list(values, op == "isnotin"))
        }
        "regex_match" => {
            arity(2)?;
            Ok(regexp_like(args[0].clone(), args[1].clone(), None))
        }
        other => Err(invalid(format!("unknown operator '{other}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_malformed_trees() {
        for bad in [
            json!(1),
            json!({"op": "gt", "args": [{"col": "a"}]}),
            json!({"op": "bogus", "args": []}),
            json!({"op": "isin", "args": [{"col": "a"}]}),
            json!({"lit": [1, 2]}),
            json!({"col": 3}),
        ] {
            assert!(
                matches!(parse(&bad), Err(QdbError::InvalidInput(_))),
                "accepted {bad}"
            );
        }
    }

    #[test]
    fn parses_nested_tree() {
        let e = parse(&json!({"op": "and", "args": [
            {"op": "gt", "args": [{"col": "a"}, {"lit": 1}]},
            {"op": "isin", "args": [{"col": "b"}], "values": ["x", "y"]}
        ]}))
        .unwrap();
        assert_eq!(
            e.to_string(),
            "a > Int64(1) AND b IN ([Utf8(\"x\"), Utf8(\"y\")])"
        );
    }
}
