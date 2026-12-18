"""Dataset loading and statistical inspection engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .llm import LLMConfig, generate_llm_text
from .state import ColumnProfile, DatasetProfile, InferredColumnKind, TaskType


TARGET_HINT_NAMES = {
    "target",
    "label",
    "y",
    "class",
    "churn",
    "outcome",
    "survived",
    "diagnosis",
    "price",
    "price_k",
    "salary",
    "score",
    "fraud",
    "default",
    "status",
}

ID_NAME_TOKENS = ("id", "uuid", "guid", "index", "key", "code")


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load a tabular dataset from CSV, TSV, Parquet, or JSON.

    Detects the file format from the extension and uses the appropriate
    pandas reader to load the data into a DataFrame.

    Args:
        path: Path to the dataset file. Supports relative or absolute paths.
            Must be one of: .csv, .tsv, .parquet, .pq, or .json.

    Returns:
        pd.DataFrame: The loaded dataset with inferred dtypes.

    Raises:
        FileNotFoundError: If the specified file path does not exist.
        ValueError: If the file extension is not a supported format.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p)
    if suffix == ".tsv":
        return pd.read_csv(p, sep="\t")
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    if suffix in {".json"}:
        return pd.read_json(p)
    raise ValueError(f"Unsupported dataset format '{suffix}'. Use CSV, TSV, Parquet, or JSON.")


def _safe_float(val: Any) -> float | None:
    """Convert a value to a rounded float, returning None for invalid values.

    Handles NaN, infinity, and type conversion errors gracefully by returning None.

    Args:
        val: Any value that can be converted to float.

    Returns:
        float | None: The rounded float value (4 decimal places), or None if the
        input is None, NaN, infinity, or cannot be converted to float.
    """
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    except (TypeError, ValueError):
        return None


def _looks_like_identifier(name: str, series: pd.Series, n_rows: int) -> bool:
    """Determine if a column appears to be an identifier based on name and pattern.

    Checks if the column name contains identifier-like tokens (id, uuid, etc.) and if
    the values have a high unique ratio, suggesting they are unique identifiers
    rather than predictive features.

    Args:
        name: The column name to check for identifier-like patterns.
        series: The column values to analyze for uniqueness.
        n_rows: Total number of rows in the DataFrame (for ratio calculation).

    Returns:
        bool: True if the column appears to be an identifier (should be dropped),
        False otherwise.
    """
    if n_rows < 20:
        return False
    lower = name.lower()
    nunique = series.nunique(dropna=True)
    unique_ratio = nunique / max(n_rows, 1)
    if unique_ratio >= 0.95 and (
        any(tok == lower or lower.endswith(f"_{tok}") or lower.startswith(f"{tok}_") for tok in ID_NAME_TOKENS)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return True
    if pd.api.types.is_integer_dtype(series) and unique_ratio >= 0.98 and (
        lower == "id" or lower.endswith("_id")
    ):
        return True
    return False


def _infer_column_kind(name: str, series: pd.Series, n_rows: int) -> InferredColumnKind:
    """Infer the semantic kind of a column based on name and data patterns.

    Categorizes columns into semantic types: CONSTANT, BOOLEAN, DATETIME,
    IDENTIFIER, NUMERIC, TEXT, or CATEGORICAL. Handles edge cases like
    datetime strings in object columns and high-cardinality text.

    Args:
        name: The column name (used for identifier pattern matching).
        series: The column's values to analyze.
        n_rows: Total number of rows in the DataFrame (for ratio calculations).

    Returns:
        InferredColumnKind: The inferred semantic kind of the column.
    """
    non_null = series.dropna()
    nunique = non_null.nunique()

    if nunique <= 1:
        return InferredColumnKind.CONSTANT

    if pd.api.types.is_bool_dtype(series):
        return InferredColumnKind.BOOLEAN

    if pd.api.types.is_datetime64_any_dtype(series):
        return InferredColumnKind.DATETIME

    if _looks_like_identifier(name, series, n_rows):
        return InferredColumnKind.IDENTIFIER

    if pd.api.types.is_numeric_dtype(series):
        return InferredColumnKind.NUMERIC

    # Check if string column parses cleanly as datetime
    if len(non_null) > 0 and (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        sample = non_null.astype(str).head(30)
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.85:
                return InferredColumnKind.DATETIME
        except Exception:
            pass

        avg_len = sample.str.len().mean()
        if nunique / max(len(non_null), 1) > 0.5 and avg_len > 35:
            return InferredColumnKind.TEXT

    return InferredColumnKind.CATEGORICAL


def infer_task_for_target(series: pd.Series) -> TaskType:
    """Infer whether predicting `series` is a classification or regression problem.

    Analyzes the target column's dtype, number of unique values, and value types
    to determine the appropriate task type for machine learning.

    Args:
        series: The target column values to analyze.

    Returns:
        TaskType: TaskType.CLASSIFICATION for discrete/boolean/string targets,
        TaskType.REGRESSION for continuous numeric targets with many unique values.
    """
    non_null = series.dropna()
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_object_dtype(series) or isinstance(
        series.dtype, pd.CategoricalDtype
    ) or pd.api.types.is_string_dtype(series):
        return TaskType.CLASSIFICATION

    nunique = non_null.nunique()
    if pd.api.types.is_integer_dtype(series) and nunique <= 15:
        return TaskType.CLASSIFICATION
    if nunique <= 10 and np.all(np.isclose(non_null.astype(float) % 1.0, 0.0)):
        return TaskType.CLASSIFICATION
    return TaskType.REGRESSION


def _suggest_target_column(df: pd.DataFrame, col_profiles: list[ColumnProfile]) -> str | None:
    """Suggest an appropriate target column based on naming hints and column profiles.

    Looks for columns with target-like names (target, label, y, etc.) first,
    then falls back to the last non-identifier column.

    Args:
        df: The DataFrame whose columns are being inspected.
        col_profiles: List of ColumnProfile objects with inferred kinds.

    Returns:
        str | None: The suggested target column name, or None if no suitable
        column is found.
    """
    non_id_cols = [
        cp.name
        for cp in col_profiles
        if cp.inferred_kind not in {InferredColumnKind.IDENTIFIER, InferredColumnKind.CONSTANT, InferredColumnKind.DATETIME}
    ]
    if not non_id_cols:
        return df.columns[-1] if len(df.columns) else None

    for col in reversed(non_id_cols):
        if col.lower() in TARGET_HINT_NAMES:
            return col
    return non_id_cols[-1]


def inspect_dataframe(
    df: pd.DataFrame,
    dataset_name: str = "dataset",
    source_path: str | None = None,
    target_override: str | None = None,
    llm_config: LLMConfig | None = None,
) -> DatasetProfile:
    """Inspect a DataFrame and produce a structured DatasetProfile.

    Performs comprehensive statistical analysis of all columns, detecting
    data types, missingness, outliers, skewness, and class balance. Generates
    warnings for data quality issues and suggests appropriate ML preprocessing.

    Args:
        df: The DataFrame to inspect. Must contain at least 1 row and 2 columns.
        dataset_name: Human-readable name for the dataset in reports.
        source_path: Optional path string for audit trail in the profile.
        target_override: Optional column name to use as target instead of
            automatic suggestion from naming patterns.
        llm_config: Optional LLMConfig for generating natural language
            data quality summary via LLM.

    Returns:
        DatasetProfile: A comprehensive profile containing column statistics,
        data quality warnings, and suggestions for target/task type.

    Raises:
        ValueError: If the DataFrame is empty or has fewer than 2 columns.
    """
    if df.empty or len(df.columns) < 2:
        raise ValueError("Dataset must contain at least 1 row and 2 columns.")

    n_rows, n_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4)

    col_profiles: list[ColumnProfile] = []
    warnings: list[str] = []

    if duplicate_rows > 0:
        warnings.append(f"Found {duplicate_rows} exact duplicate rows ({duplicate_rows / n_rows:.1%}).")
    if n_rows < 50:
        warnings.append(f"Small dataset ({n_rows} rows): cross-validation and model variance may be high.")

    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        non_null_count = int(non_null.shape[0])
        missing_count = int(s.isna().sum())
        missing_pct = round(100.0 * missing_count / max(n_rows, 1), 2)
        unique_count = int(non_null.nunique())
        unique_pct = round(100.0 * unique_count / max(n_rows, 1), 2)
        kind = _infer_column_kind(str(col), s, n_rows)

        samples = [
            v.item() if hasattr(v, "item") else v
            for v in non_null.head(4).tolist()
        ]

        profile_kwargs: dict[str, Any] = {
            "name": str(col),
            "dtype": str(s.dtype),
            "inferred_kind": kind,
            "non_null_count": non_null_count,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "unique_pct": unique_pct,
            "sample_values": samples,
        }

        if kind == InferredColumnKind.NUMERIC and non_null_count > 0:
            numeric_vals = pd.to_numeric(non_null, errors="coerce").dropna()
            if len(numeric_vals) > 0:
                q25 = float(numeric_vals.quantile(0.25))
                q75 = float(numeric_vals.quantile(0.75))
                iqr = q75 - q25
                if iqr > 0:
                    lower = q25 - 1.5 * iqr
                    upper = q75 + 1.5 * iqr
                    outlier_count = int(((numeric_vals < lower) | (numeric_vals > upper)).sum())
                else:
                    outlier_count = 0
                outlier_pct = round(100.0 * outlier_count / max(len(numeric_vals), 1), 2)
                skew = _safe_float(numeric_vals.skew()) if len(numeric_vals) >= 3 else None

                profile_kwargs.update(
                    {
                        "mean": _safe_float(numeric_vals.mean()),
                        "std": _safe_float(numeric_vals.std()),
                        "min": _safe_float(numeric_vals.min()),
                        "q25": _safe_float(q25),
                        "median": _safe_float(numeric_vals.median()),
                        "q75": _safe_float(q75),
                        "max": _safe_float(numeric_vals.max()),
                        "skewness": skew,
                        "iqr_outlier_count": outlier_count,
                        "iqr_outlier_pct": outlier_pct,
                    }
                )
                if outlier_pct >= 2.0:
                    warnings.append(
                        f"Column '{col}' has {outlier_count} IQR outliers ({outlier_pct:.1f}%)."
                    )
                if skew is not None and abs(skew) >= 1.5:
                    warnings.append(f"Column '{col}' is strongly skewed (skew={skew:.2f}).")

        elif kind in {InferredColumnKind.CATEGORICAL, InferredColumnKind.BOOLEAN} and non_null_count > 0:
            vc = non_null.astype(str).value_counts().head(8)
            profile_kwargs["top_categories"] = {str(k): int(v) for k, v in vc.items()}
            if unique_count > 30:
                warnings.append(
                    f"Categorical column '{col}' has high cardinality ({unique_count} unique values)."
                )

        if missing_pct >= 40.0:
            warnings.append(f"Column '{col}' has high missingness ({missing_pct:.1f}%).")
        elif missing_pct > 0:
            warnings.append(f"Column '{col}' has {missing_count} missing values ({missing_pct:.1f}%).")

        if kind == InferredColumnKind.CONSTANT:
            warnings.append(f"Column '{col}' is constant (only {unique_count} unique value) and adds no signal.")
        elif kind == InferredColumnKind.IDENTIFIER:
            warnings.append(f"Column '{col}' looks like an identifier and should likely be dropped.")

        col_profiles.append(ColumnProfile(**profile_kwargs))

    suggested_target = (
        target_override
        if target_override and target_override in df.columns
        else _suggest_target_column(df, col_profiles)
    )

    suggested_task = TaskType.CLASSIFICATION
    target_dist: dict[str, Any] = {}
    class_balance_ratio: float | None = None

    if suggested_target:
        t_series = df[suggested_target].dropna()
        suggested_task = infer_task_for_target(df[suggested_target])
        if df[suggested_target].isna().any():
            warnings.append(
                f"Target column '{suggested_target}' contains {int(df[suggested_target].isna().sum())} missing values (rows will be dropped)."
            )
        if suggested_task == TaskType.CLASSIFICATION and len(t_series) > 0:
            counts = t_series.astype(str).value_counts()
            target_dist = {str(k): int(v) for k, v in counts.items()}
            if len(counts) >= 2 and counts.max() > 0:
                class_balance_ratio = round(float(counts.min() / counts.max()), 3)
                if class_balance_ratio < 0.4:
                    warnings.append(
                        f"Class imbalance detected in '{suggested_target}' (minority/majority ratio={class_balance_ratio:.2f})."
                    )
        elif suggested_task == TaskType.REGRESSION and len(t_series) > 0:
            num_t = pd.to_numeric(t_series, errors="coerce").dropna()
            if len(num_t) > 0:
                target_dist = {
                    "min": _safe_float(num_t.min()),
                    "median": _safe_float(num_t.median()),
                    "mean": _safe_float(num_t.mean()),
                    "max": _safe_float(num_t.max()),
                    "std": _safe_float(num_t.std()),
                }

    profile = DatasetProfile(
        dataset_name=dataset_name,
        source_path=source_path,
        n_rows=n_rows,
        n_cols=n_cols,
        duplicate_rows=duplicate_rows,
        memory_mb=memory_mb,
        columns=col_profiles,
        suggested_target=suggested_target,
        suggested_task=suggested_task,
        target_distribution=target_dist,
        class_balance_ratio=class_balance_ratio,
        warnings=warnings,
    )

    if llm_config and llm_config.is_enabled:
        prompt = (
            f"Summarize key data quality observations and modeling considerations in 3-4 concise bullet points.\n"
            f"Dataset: {dataset_name}, rows={n_rows}, cols={n_cols}, duplicates={duplicate_rows}\n"
            f"Suggested target: {suggested_target} ({suggested_task.value})\n"
            f"Warnings: {warnings[:12]}"
        )
        profile.llm_summary = generate_llm_text(prompt, llm_config)

    return profile
