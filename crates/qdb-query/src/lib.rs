//! QDB query engine (spike): DataFusion over one version of a QDB symbol.
//!
//! [`SymbolTable`] is a DataFusion `TableProvider` pinned to one version. Its scan reads only
//! the column groups the plan needs and turns range conditions on the timeseries index into
//! a `date_range` read, so untouched row slices are never fetched. DataFusion re-applies
//! every filter above the scan, so pruning only has to be conservative, never exact.
//!
//! Queries arrive as a JSON expression tree ([`expr::parse`]), the shape a Python
//! `QueryBuilder` serialises to, or as SQL with the `sql` feature.

pub mod expr;

use std::fmt;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{Column, ScalarValue};
use datafusion::datasource::TableType;
use datafusion::datasource::memory::{DataSourceExec, MemorySourceConfig};
use datafusion::error::{DataFusionError, Result as DfResult};
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{BinaryExpr, Expr, Operator, TableProviderFilterPushDown};
use datafusion::physical_expr::expressions::Column as PhysicalColumn;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::SessionContext;
use qdb_core::{AsOf, Library, QdbError, ReadOptions, Result, VersionRecord};

/// One version of a symbol as a DataFusion table.
pub struct SymbolTable {
    library: Library,
    symbol: String,
    /// Reads go to exactly this version (or the snapshot that holds it).
    as_of: AsOf,
    version: VersionRecord,
    /// The stored schema without schema-level (pandas) metadata.
    schema: SchemaRef,
}

impl fmt::Debug for SymbolTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SymbolTable")
            .field("symbol", &self.symbol)
            .field("version", &self.version.version)
            .finish()
    }
}

impl SymbolTable {
    /// Resolve `as_of` once, so every scan of this table sees the same version.
    pub async fn open(library: &Library, symbol: &str, as_of: &AsOf) -> Result<Self> {
        let description = library.get_description(symbol, as_of).await?;
        let version = description.version;
        let as_of = match as_of {
            // The version may survive only inside the snapshot.
            AsOf::Snapshot(_) => as_of.clone(),
            _ => AsOf::Version(version.version),
        };
        let schema = Arc::new(Schema::new(description.schema.fields().clone()));
        Ok(Self {
            library: library.clone(),
            symbol: symbol.to_string(),
            as_of,
            version,
            schema,
        })
    }

    pub fn version(&self) -> &VersionRecord {
        &self.version
    }

    /// The inclusive `(start, end)` ns range on the index implied by `filters`, if any.
    fn index_range(&self, filters: &[Expr]) -> Option<(i64, i64)> {
        let index = self.version.index_column.as_deref()?;
        let mut range: Option<(i64, i64)> = None;
        for filter in filters {
            for part in split_conjunction(filter) {
                if let Some((lo, hi)) = index_bound(part, index) {
                    let (a, b) = range.unwrap_or((i64::MIN, i64::MAX));
                    range = Some((a.max(lo), b.min(hi)));
                }
            }
        }
        range
    }
}

/// The ns range a single comparison on the index column allows, or None if `expr` is not
/// such a comparison.
fn index_bound(expr: &Expr, index: &str) -> Option<(i64, i64)> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = expr else {
        return match expr {
            Expr::Between(b) if !b.negated && is_column(&b.expr, index) => {
                Some((timestamp_ns(&b.low)?, timestamp_ns(&b.high)?))
            }
            _ => None,
        };
    };
    let (value, op) = if is_column(left, index) {
        (timestamp_ns(right)?, *op)
    } else if is_column(right, index) {
        (timestamp_ns(left)?, op.swap()?)
    } else {
        return None;
    };
    match op {
        Operator::Eq => Some((value, value)),
        Operator::Gt => Some((value.checked_add(1)?, i64::MAX)),
        Operator::GtEq => Some((value, i64::MAX)),
        Operator::Lt => Some((i64::MIN, value.checked_sub(1)?)),
        Operator::LtEq => Some((i64::MIN, value)),
        _ => None,
    }
}

fn is_column(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Column(Column { name: n, .. }) if n == name)
}

fn timestamp_ns(expr: &Expr) -> Option<i64> {
    let Expr::Literal(value, _) = expr else {
        return None;
    };
    match value {
        ScalarValue::TimestampNanosecond(Some(v), _) => Some(*v),
        ScalarValue::TimestampMicrosecond(Some(v), _) => v.checked_mul(1_000),
        ScalarValue::TimestampMillisecond(Some(v), _) => v.checked_mul(1_000_000),
        ScalarValue::TimestampSecond(Some(v), _) => v.checked_mul(1_000_000_000),
        _ => None,
    }
}

fn external(e: QdbError) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}

fn from_datafusion(e: DataFusionError) -> QdbError {
    match e {
        DataFusionError::External(inner) => match inner.downcast::<QdbError>() {
            Ok(qdb) => *qdb,
            Err(other) => QdbError::InvalidInput(other.to_string()),
        },
        DataFusionError::Context(_, inner) => from_datafusion(*inner),
        DataFusionError::ArrowError(arrow, _) => QdbError::Arrow(*arrow),
        other => QdbError::InvalidInput(other.to_string()),
    }
}

#[async_trait]
impl TableProvider for SymbolTable {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        let index = self.version.index_column.as_deref();
        Ok(filters
            .iter()
            .map(|f| {
                let prunes = index.is_some_and(|i| {
                    split_conjunction(f)
                        .iter()
                        .any(|p| index_bound(p, i).is_some())
                });
                if prunes {
                    TableProviderFilterPushDown::Inexact
                } else {
                    TableProviderFilterPushDown::Unsupported
                }
            })
            .collect())
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        _limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let wanted: Vec<usize> = match projection {
            Some(p) => p.to_vec(),
            None => (0..self.schema.fields().len()).collect(),
        };
        let index = self.version.index_column.as_deref();
        let names: Vec<String> = wanted
            .iter()
            .map(|&i| self.schema.field(i).name().clone())
            .filter(|n| Some(n.as_str()) != index)
            .collect();
        let result = self
            .library
            .read(
                &self.symbol,
                ReadOptions {
                    as_of: self.as_of.clone(),
                    columns: Some(names),
                    date_range: self.index_range(filters),
                    row_range: None,
                    allow_views: false,
                },
            )
            .await
            .map_err(external)?;

        // The read returns the index first, then the requested columns; reorder to the plan.
        let out_schema = Arc::new(self.schema.project(&wanted)?);
        let positions: Vec<usize> = out_schema
            .fields()
            .iter()
            .map(|f| result.schema.index_of(f.name()))
            .collect::<std::result::Result<_, _>>()?;
        let batches: Vec<RecordBatch> = result
            .batches
            .iter()
            .map(|b| {
                RecordBatch::try_new_with_options(
                    out_schema.clone(),
                    positions.iter().map(|&p| b.column(p).clone()).collect(),
                    &RecordBatchOptions::new().with_row_count(Some(b.num_rows())),
                )
            })
            .collect::<std::result::Result<_, _>>()?;

        // Contiguous runs of row slices per partition, so filters and aggregates run in
        // parallel and each partition stays sorted on the index. A symbol without an index
        // has no column to restore row order from, so it stays in one partition (for now).
        let sorted_on = index.and_then(|i| out_schema.index_of(i).ok());
        let n = match sorted_on {
            Some(_) => state
                .config()
                .target_partitions()
                .clamp(1, batches.len().max(1)),
            None => 1,
        };
        let per = batches.len().div_ceil(n).max(1);
        let partitions: Vec<Vec<RecordBatch>> = if batches.is_empty() {
            vec![Vec::new()]
        } else {
            batches.chunks(per).map(<[RecordBatch]>::to_vec).collect()
        };
        let mut source = MemorySourceConfig::try_new(&partitions, out_schema.clone(), None)?;
        if let Some(pos) = sorted_on {
            let index_expr = Arc::new(PhysicalColumn::new(out_schema.field(pos).name(), pos));
            let ordering = LexOrdering::new([PhysicalSortExpr::new_default(index_expr)]);
            source = source.try_with_sort_information(ordering.into_iter().collect())?;
        }
        Ok(DataSourceExec::from_data_source(source))
    }
}

/// The result of a query: the version it ran against and the output table.
#[derive(Debug, Clone)]
pub struct QueryResult {
    pub version: VersionRecord,
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
}

/// Filter and project one symbol version.
///
/// Rows come back in index order for timeseries symbols and in stored order otherwise.
/// `filter` is a JSON expression tree (see [`expr::parse`]). `columns` selects output
/// columns; the timeseries index is always returned first, as with `Library::read`.
pub async fn query(
    library: &Library,
    symbol: &str,
    as_of: &AsOf,
    filter: Option<&serde_json::Value>,
    columns: Option<&[String]>,
) -> Result<QueryResult> {
    let table = SymbolTable::open(library, symbol, as_of).await?;
    let version = table.version.clone();
    let schema = table.schema.clone();
    let ctx = SessionContext::new();
    let mut df = ctx.read_table(Arc::new(table)).map_err(from_datafusion)?;
    if let Some(filter) = filter {
        df = df.filter(expr::parse(filter)?).map_err(from_datafusion)?;
    }
    if let Some(columns) = columns {
        let mut select: Vec<Expr> = Vec::new();
        if let Some(index) = &version.index_column {
            select.push(expr::column(index));
        }
        for name in columns {
            if schema.index_of(name).is_err() {
                return Err(QdbError::InvalidInput(format!(
                    "column '{name}' does not exist in '{symbol}'"
                )));
            }
            if Some(name) != version.index_column.as_ref() {
                select.push(expr::column(name));
            }
        }
        df = df.select(select).map_err(from_datafusion)?;
    }
    if let Some(index) = &version.index_column {
        // Rows come back in index order, as from `Library::read`. Partitions are already
        // sorted, so this plans as a merge, not a sort.
        df = df
            .sort(vec![expr::column(index).sort(true, false)])
            .map_err(from_datafusion)?;
    }
    collect(df, version).await
}

/// Run SQL against one symbol version, registered as a table named after the symbol.
#[cfg(feature = "sql")]
pub async fn sql(library: &Library, symbol: &str, as_of: &AsOf, sql: &str) -> Result<QueryResult> {
    let table = SymbolTable::open(library, symbol, as_of).await?;
    let version = table.version.clone();
    let ctx = SessionContext::new();
    ctx.register_table(
        datafusion::common::TableReference::bare(symbol),
        Arc::new(table),
    )
    .map_err(from_datafusion)?;
    let df = ctx.sql(sql).await.map_err(from_datafusion)?;
    collect(df, version).await
}

async fn collect(
    df: datafusion::dataframe::DataFrame,
    version: VersionRecord,
) -> Result<QueryResult> {
    let schema: SchemaRef = Arc::new(df.schema().as_arrow().clone());
    let batches = df.collect().await.map_err(from_datafusion)?;
    Ok(QueryResult {
        version,
        schema,
        batches,
    })
}
