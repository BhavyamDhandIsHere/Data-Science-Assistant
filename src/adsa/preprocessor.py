"""Leak-free data cleaning, splitting, and scikit-learn preprocessing pipeline builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from .state import (
    CategoricalEncodingStrategy,
    CategoricalImputeStrategy,
    NumericImputeStrategy,
    OutlierStrategy,
    PreprocessingPlan,
    ProblemFraming,
    ScalingStrategy,
    TaskType,
)


class IQRClipper(BaseEstimator, TransformerMixin):
    """
    Clip numeric features to [Q1 - factor*IQR, Q3 + factor*IQR] learned strictly on train data.

    This transformer implements leak-free outlier clipping using the Interquartile Range (IQR)
    method. The bounds are computed exclusively from training data during ``fit``, then applied
    to both training and test data during ``transform``. This ensures no information from the
    test set leaks into the preprocessing pipeline.

    For columns with IQR of 0 (near-constant values), the bounds are left unbounded
    (-inf/inf) to avoid unnecessary transformation.

    Attributes:
        factor: The multiplier for IQR bounds. Default is 1.5 (Tukey's fences).
        lower_bounds_: Learned lower bounds for each feature (after fit).
        upper_bounds_: Learned upper bounds for each feature (after fit).
    """

    def __init__(self, factor: float = 1.5):
        """
        Initialize the IQR Clipper transformer.

        Args:
            factor: The multiplier for computing clipping bounds. Default is 1.5,
                corresponding to Tukey's fences (Q1 - 1.5*IQR, Q3 + 1.5*IQR).
        """
        self.factor = factor

    def fit(self, X: np.ndarray, y: Any = None) -> "IQRClipper":
        """
        Compute IQR-based clipping bounds from the input data.

        Bounds are computed using the formula:
        - Lower: Q1 - factor * IQR
        - Upper: Q3 + factor * IQR

        For near-constant columns (IQR = 0), bounds remain unbounded.

        Args:
            X: Input feature matrix of shape (n_samples, n_features).
            y: Ignored, present for API compatibility with sklearn transformers.

        Returns:
            self: The fitted transformer instance.
        """
        arr = np.asarray(X, dtype=float)
        q25 = np.nanpercentile(arr, 25, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        iqr = q75 - q25
        # Where IQR is 0 (near-constant), avoid collapsing bounds unnecessarily
        safe_iqr = np.where(iqr > 0, iqr, 1e9)
        self.lower_bounds_ = np.where(iqr > 0, q25 - self.factor * safe_iqr, -np.inf)
        self.upper_bounds_ = np.where(iqr > 0, q75 + self.factor * safe_iqr, np.inf)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Clip values to the learned IQR bounds.

        Args:
            X: Input feature matrix of shape (n_samples, n_features).

        Returns:
            Transformed array with values clipped to [lower_bounds_, upper_bounds_].
        """
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """
        Get output feature names for the transformer.

        Args:
            input_features: Optional list of input feature names. If None, returns
                generic names like ['x0', 'x1', ...].

        Returns:
            Array of feature names matching the input dimensionality.
        """
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"x{i}" for i in range(len(self.lower_bounds_))], dtype=object)


@dataclass
class PreparedData:
    """
    Container for fully preprocessed train/test datasets ready for model training.

    This dataclass holds all the artifacts produced by the preprocessing pipeline,
    including raw and transformed data, fitted transformers, and metadata needed
    for downstream tasks like model training and interpretation.

    Attributes:
        X_train_raw: Raw training features after row-level cleaning (before transformer).
        X_test_raw: Raw test features after row-level cleaning (before transformer).
        y_train: Training target values as numpy array.
        y_test: Test target values as numpy array.
        preprocessor_template: Unfitted ColumnTransformer template (useful for cloning).
        fitted_preprocessor: ColumnTransformer fitted on training data only.
        X_train_transformed: Training features after applying fitted_preprocessor.
        X_test_transformed: Test features after applying fitted_preprocessor.
        feature_names: List of feature names after transformation (may differ from input
            due to one-hot encoding expanding categorical columns).
        class_names: For classification tasks, the ordered list of class labels.
            Maps to y_train values via label_encoder.
        label_encoder: Fitted LabelEncoder for classification targets (None for regression).
        cleaning_summary: Dictionary summarizing data cleaning operations, including
            - initial_rows: Original dataset row count
            - dropped_target_na: Rows dropped due to missing target
            - dropped_duplicates: Number of duplicate rows removed
            - clean_rows: Total rows after cleaning
            - train_rows, test_rows: Split sizes
            - raw_features: Number of input features
            - transformed_features: Number of output features (after encoding)
    """

    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor_template: ColumnTransformer
    fitted_preprocessor: ColumnTransformer
    X_train_transformed: np.ndarray
    X_test_transformed: np.ndarray
    feature_names: list[str]
    class_names: list[str] | None = None
    label_encoder: LabelEncoder | None = None
    cleaning_summary: dict[str, Any] = field(default_factory=dict)


def build_column_transformer(plan: PreprocessingPlan) -> ColumnTransformer:
    """
    Construct an unfitted sklearn ColumnTransformer matching the approved PreprocessingPlan.

    This function builds a sklearn Pipeline-based ColumnTransformer that implements the
    full preprocessing strategy specified in the plan, including imputation, outlier
    clipping, encoding, and scaling.

    Args:
        plan: The preprocessing plan detailing which columns to transform, how to
            handle imputation, encoding, scaling, and outlier treatment.

    Returns:
        An unfitted ColumnTransformer that can be fit on training data.

    Raises:
        ValueError: If no numeric or categorical feature columns remain after applying
            the plan's column selections.

    Notes:
        - Numeric columns: Imputation (mean/median if specified) → IQR clipping (if enabled)
          → Standard/Robust/MinMax scaling (as specified)
        - Categorical columns: Imputation (most_frequent/constant) → OneHot or Ordinal encoding
        - Remainder columns ("drop" by default) are excluded from output
    """
    transformers: list[tuple[str, Any, list[str]]] = []

    if plan.numeric_columns:
        num_steps: list[tuple[str, Any]] = []
        if plan.numeric_impute != NumericImputeStrategy.NONE:
            num_steps.append(
                ("imputer", SimpleImputer(strategy=plan.numeric_impute.value))
            )
        if plan.outlier_strategy == OutlierStrategy.IQR_CLIP:
            num_steps.append(("outlier_clipper", IQRClipper(factor=1.5)))
        if plan.scaling == ScalingStrategy.STANDARD:
            num_steps.append(("scaler", StandardScaler()))
        elif plan.scaling == ScalingStrategy.ROBUST:
            num_steps.append(("scaler", RobustScaler()))
        elif plan.scaling == ScalingStrategy.MINMAX:
            num_steps.append(("scaler", MinMaxScaler()))

        if not num_steps:
            num_steps.append(("passthrough", "passthrough"))

        num_pipe = Pipeline(num_steps) if num_steps != [("passthrough", "passthrough")] else "passthrough"
        transformers.append(("num", num_pipe, list(plan.numeric_columns)))

    if plan.categorical_columns:
        cat_steps: list[tuple[str, Any]] = []
        if plan.categorical_impute == CategoricalImputeStrategy.MOST_FREQUENT:
            cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
        elif plan.categorical_impute == CategoricalImputeStrategy.CONSTANT_MISSING:
            cat_steps.append(("imputer", SimpleImputer(strategy="constant", fill_value="missing")))

        if plan.categorical_encoding == CategoricalEncodingStrategy.ONEHOT:
            cat_steps.append(
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                )
            )
        else:
            cat_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                )
            )

        transformers.append(("cat", Pipeline(cat_steps), list(plan.categorical_columns)))

    if not transformers:
        raise ValueError("No numeric or categorical feature columns remain after drops.")

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def _extract_feature_names(ct: ColumnTransformer, fallback_cols: list[str]) -> list[str]:
    """
    Extract feature names from a fitted ColumnTransformer.

    Attempts to retrieve feature names using sklearn's get_feature_names_out method,
    falling back to the provided column names if that fails. This is needed because
    ColumnTransformer may change feature dimensionality (e.g., one-hot encoding).

    Args:
        ct: A fitted or unfitted ColumnTransformer.
        fallback_cols: List of original feature names to use if extraction fails.

    Returns:
        List of feature names after transformation.
    """
    try:
        names = ct.get_feature_names_out()
        return [str(n) for n in names]
    except Exception:
        return list(fallback_cols)


def prepare_datasets(
    df: pd.DataFrame,
    framing: ProblemFraming,
    plan: PreprocessingPlan,
) -> PreparedData:
    """
    Apply row-level cleaning, train/test split, and fit the approved preprocessor on train only.

    This is the main preprocessing orchestration function that:
    1. Removes rows with missing target values
    2. Optionally removes duplicates
    3. Filters to active numeric/categorical columns (excluding target and dropped columns)
    4. Coerces types and handles missing values appropriately
    5. Splits data into train/test sets (with stratification for classification)
    6. Fits column transformer on training data only
    7. Transforms both train and test sets
    8. Returns all artifacts needed for model training

    Args:
        df: Input DataFrame containing all features and target column.
        framing: Problem framing specifying the target column and task type.
        plan: Preprocessing plan detailing column selections, imputation, encoding,
            scaling, and outlier handling strategies.

    Returns:
        PreparedData containing raw and transformed train/test splits, fitted
        preprocessor, feature names, and cleaning summary metadata.

    Raises:
        ValueError: If target column not found in dataset.
        ValueError: If preprocessing plan leaves 0 active feature columns.

    Notes:
        - Stratification is applied for classification when all classes have sufficient
          samples and the test set can hold at least one sample per class.
        - For regression, targets with NaN values are filtered out before splitting.
        - Imputation is done in a leak-free manner: statistics computed during fit
          are applied to both train and test sets.
    """
    target_col = framing.target_column
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    initial_rows = len(df)
    work_df = df.dropna(subset=[target_col]).copy()
    dropped_target_na = initial_rows - len(work_df)

    dropped_dups = 0
    if plan.drop_duplicates:
        before_dup = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        dropped_dups = before_dup - len(work_df)

    active_num = [c for c in plan.numeric_columns if c in work_df.columns and c != target_col and c not in plan.drop_columns]
    active_cat = [c for c in plan.categorical_columns if c in work_df.columns and c != target_col and c not in plan.drop_columns]

    if not active_num and not active_cat:
        raise ValueError("Preprocessing plan leaves 0 active feature columns.")

    # Coerce numeric columns cleanly and normalize categoricals to object/string for sklearn imputers
    X = work_df[active_num + active_cat].copy()
    for c in active_num:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in active_cat:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)

    y_raw = work_df[target_col]
    label_encoder: LabelEncoder | None = None
    class_names: list[str] | None = None

    if framing.task_type == TaskType.CLASSIFICATION:
        label_encoder = LabelEncoder()
        y_arr = label_encoder.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]
        # Stratify only when every class has >= 2 samples and test split can hold at least 1 per class
        counts = np.bincount(y_arr)
        can_stratify = len(counts) >= 2 and counts.min() >= 2 and int(len(y_arr) * plan.test_size) >= len(counts)
        stratify_arg = y_arr if can_stratify else None
    else:
        y_arr = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        valid_mask = ~np.isnan(y_arr)
        if not np.all(valid_mask):
            X = X.loc[valid_mask].reset_index(drop=True)
            y_arr = y_arr[valid_mask]
        stratify_arg = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_arr,
        test_size=plan.test_size,
        random_state=plan.random_state,
        stratify=stratify_arg,
    )

    resolved_plan = plan.model_copy(
        update={"numeric_columns": active_num, "categorical_columns": active_cat}
    )
    ct_template = build_column_transformer(resolved_plan)
    fitted_ct = build_column_transformer(resolved_plan)

    X_train_t = np.asarray(fitted_ct.fit_transform(X_train), dtype=np.float32)
    X_test_t = np.asarray(fitted_ct.transform(X_test), dtype=np.float32)
    feature_names = _extract_feature_names(fitted_ct, active_num + active_cat)

    summary = {
        "initial_rows": initial_rows,
        "dropped_target_na": dropped_target_na,
        "dropped_duplicates": dropped_dups,
        "clean_rows": len(X),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "raw_features": len(active_num) + len(active_cat),
        "transformed_features": int(X_train_t.shape[1]),
    }

    return PreparedData(
        X_train_raw=X_train,
        X_test_raw=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor_template=ct_template,
        fitted_preprocessor=fitted_ct,
        X_train_transformed=X_train_t,
        X_test_transformed=X_test_t,
        feature_names=feature_names,
        class_names=class_names,
        label_encoder=label_encoder,
        cleaning_summary=summary,
    )
