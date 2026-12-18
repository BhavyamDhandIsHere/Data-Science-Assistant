"""Autonomous rule-based advisor with optional LLM narrative enrichment."""

from __future__ import annotations

from .llm import LLMConfig, generate_llm_text
from .state import (
    CategoricalEncodingStrategy,
    CategoricalImputeStrategy,
    DatasetProfile,
    InferredColumnKind,
    ModelCandidateConfig,
    ModelFamily,
    NumericImputeStrategy,
    OutlierStrategy,
    PreprocessingPlan,
    ProblemFraming,
    ScalingStrategy,
    TaskType,
    TrainingResult,
)


def suggest_problem_framing(
    profile: DatasetProfile,
    target_override: str | None = None,
    task_override: TaskType | None = None,
) -> ProblemFraming:
    """Suggest target column, task type, ignored columns, and primary evaluation metric.

    Analyzes the dataset profile to automatically determine the most appropriate
    target column and task type (classification or regression), identifies columns
    that should be ignored (identifiers, constants, datetimes, text), and selects
    a primary evaluation metric based on the task.

    Args:
        profile: DatasetProfile object containing column metadata and type inference
            results from data inspection.
        target_override: Optional column name to use as the target instead of the
            automated suggestion.
        task_override: Optional TaskType to use instead of the automated inference
            (e.g., TaskType.CLASSIFICATION or TaskType.REGRESSION).

    Returns:
        ProblemFraming: A dataclass containing:
            - target_column: The selected target column name
            - task_type: CLASSIFICATION or REGRESSION
            - ignored_columns: List of column names excluded from features
            - primary_metric: "f1_weighted" for classification, "r2" for regression
            - rationale: Explanation of the framing decisions
    """
    target = target_override or profile.suggested_target or profile.columns[-1].name
    task = task_override or profile.suggested_task

    ignored = [
        col.name
        for col in profile.columns
        if col.name != target
        and col.inferred_kind
        in {
            InferredColumnKind.IDENTIFIER,
            InferredColumnKind.CONSTANT,
            InferredColumnKind.DATETIME,
            InferredColumnKind.TEXT,
        }
    ]

    if task == TaskType.CLASSIFICATION:
        primary_metric = "f1_weighted"
        rationale = (
            f"Target '{target}' is framed as classification. Using 'f1_weighted' as primary metric "
            "to balance precision and recall across classes."
        )
    else:
        primary_metric = "r2"
        rationale = (
            f"Target '{target}' is framed as continuous regression. Using 'r2' (with RMSE/MAE "
            "reported alongside) as primary ranking metric."
        )

    if ignored:
        rationale += f" Recommended ignoring non-predictive/unsupported columns: {ignored}."

    return ProblemFraming(
        target_column=target,
        task_type=task,
        ignored_columns=ignored,
        primary_metric=primary_metric,
        rationale=rationale,
    )


def suggest_preprocessing_plan(
    profile: DatasetProfile,
    framing: ProblemFraming,
    llm_config: LLMConfig | None = None,
) -> PreprocessingPlan:
    """Analyze DatasetProfile and ProblemFraming to propose a leak-free preprocessing plan.

    Examines the dataset columns, their characteristics (missingness, type, cardinality),
    and the problem framing to generate a comprehensive preprocessing strategy. Handles
    column dropping decisions, imputation strategies, outlier treatment, scaling, and
    encoding choices. Optionally enhances the rationale with LLM-generated explanations.

    Args:
        profile: DatasetProfile object containing column metadata, missing statistics,
            skewness, and uniqueness information.
        framing: ProblemFraming specifying target column, task type, and ignored columns.
        llm_config: Optional LLMConfig for generating enriched natural language
            explanations of the preprocessing choices.

    Returns:
        PreprocessingPlan: A dataclass containing:
            - drop_duplicates: Whether to remove duplicate rows
            - drop_columns: Columns to exclude from features
            - numeric_columns: List of numeric feature column names
            - categorical_columns: List of categorical feature column names
            - numeric_impute: Strategy (MEDIAN by default, or as decided)
            - categorical_impute: Strategy (MOST_FREQUENT or as decided)
            - outlier_strategy: IQR_CLIP or NONE based on skewness detection
            - scaling: ROBUST (if outliers) or STANDARD otherwise
            - categorical_encoding: ORDINAL (high cardinality) or ONEHOT (low cardinality)
            - test_size: 0.25 (small) or 0.2 (standard) based on dataset size
            - cv_folds: 3 (small) or 5 (standard) based on dataset size
            - random_state: Fixed seed for reproducibility
            - use_class_weight: True if classification with class imbalance
            - rationale: List of explanatory strings for each decision
            - llm_notes: Optional LLM-generated explanation if enabled
    """
    rationale: list[str] = []
    drop_cols = list(dict.fromkeys(framing.ignored_columns))

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    has_skew_or_outliers = False
    has_numeric_missing = False
    has_categorical_missing = False
    max_cat_cardinality = 0

    for col in profile.columns:
        if col.name == framing.target_column or col.name in drop_cols:
            continue

        if col.missing_pct >= 60.0:
            drop_cols.append(col.name)
            rationale.append(f"Drop '{col.name}' due to excessive missingness ({col.missing_pct:.1f}%).")
            continue

        if col.inferred_kind == InferredColumnKind.NUMERIC:
            numeric_cols.append(col.name)
            if col.missing_count > 0:
                has_numeric_missing = True
            if col.iqr_outlier_pct >= 1.5 or (col.skewness is not None and abs(col.skewness) >= 1.5):
                has_skew_or_outliers = True
        elif col.inferred_kind in {InferredColumnKind.CATEGORICAL, InferredColumnKind.BOOLEAN}:
            categorical_cols.append(col.name)
            max_cat_cardinality = max(max_cat_cardinality, col.unique_count)
            if col.missing_count > 0:
                has_categorical_missing = True
        else:
            drop_cols.append(col.name)
            rationale.append(f"Drop '{col.name}' (inferred kind={col.inferred_kind.value}).")

    drop_duplicates = profile.duplicate_rows > 0
    if drop_duplicates:
        rationale.append(f"Remove {profile.duplicate_rows} exact duplicate rows before splitting.")

    num_impute = NumericImputeStrategy.MEDIAN
    if has_numeric_missing:
        rationale.append("Impute missing numeric features with median (robust to skewed distributions).")

    cat_impute = CategoricalImputeStrategy.MOST_FREQUENT
    if has_categorical_missing:
        rationale.append("Impute missing categorical features with most frequent category.")

    outlier_strategy = OutlierStrategy.IQR_CLIP if has_skew_or_outliers else OutlierStrategy.NONE
    scaling = ScalingStrategy.ROBUST if has_skew_or_outliers else ScalingStrategy.STANDARD
    if has_skew_or_outliers:
        rationale.append(
            "Detected skewness or IQR outliers: recommend IQR clipping and RobustScaler for linear/SVM/MLP stability."
        )
    else:
        rationale.append("Recommend StandardScaler on numeric features for linear, SVM, and neural network models.")

    encoding = (
        CategoricalEncodingStrategy.ORDINAL
        if max_cat_cardinality > 25
        else CategoricalEncodingStrategy.ONEHOT
    )
    if categorical_cols:
        rationale.append(
            f"Encode {len(categorical_cols)} categorical column(s) using {encoding.value} encoding."
        )

    use_class_weight = (
        framing.task_type == TaskType.CLASSIFICATION
        and profile.class_balance_ratio is not None
        and profile.class_balance_ratio < 0.5
    )
    if use_class_weight:
        rationale.append(
            f"Class imbalance ratio is {profile.class_balance_ratio:.2f}: enable balanced class weights where supported."
        )

    cv_folds = 3 if profile.n_rows < 200 else 5
    test_size = 0.25 if profile.n_rows < 250 else 0.2

    plan = PreprocessingPlan(
        drop_duplicates=drop_duplicates,
        drop_columns=drop_cols,
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        numeric_impute=num_impute,
        categorical_impute=cat_impute,
        outlier_strategy=outlier_strategy,
        scaling=scaling,
        categorical_encoding=encoding,
        test_size=test_size,
        cv_folds=cv_folds,
        random_state=42,
        use_class_weight=use_class_weight,
        rationale=rationale,
    )

    if llm_config and llm_config.is_enabled:
        prompt = (
            "Review this proposed ML preprocessing plan and provide 2-3 concise sentences explaining "
            "why these choices fit the dataset and any caveat a human reviewer should check:\n"
            f"Dataset rows={profile.n_rows}, task={framing.task_type.value}, target={framing.target_column}\n"
            f"Dropped={drop_cols}, numeric={len(numeric_cols)}, categorical={len(categorical_cols)}, "
            f"outliers={outlier_strategy.value}, scaling={scaling.value}, encoding={encoding.value}"
        )
        plan.llm_notes = generate_llm_text(prompt, llm_config, max_tokens=220)

    return plan


def suggest_candidate_models(
    profile: DatasetProfile,
    framing: ProblemFraming,
    plan: PreprocessingPlan,
) -> list[ModelCandidateConfig]:
    """Recommend a balanced suite of Classical ML models and a PyTorch Tabular MLP.

    Generates a curated list of model candidates appropriate for the dataset size,
    task type, and preprocessing plan. Includes linear models (fast baselines),
    ensemble methods (Random Forest, HistGradientBoosting), kernel methods (SVM),
    and a deep learning option (PyTorch MLP) for non-linear representation learning.

    Args:
        profile: DatasetProfile providing row count and dataset characteristics for
            model suitability decisions (e.g., SVM only enabled for n_rows <= 5000).
        framing: ProblemFraming specifying the task type (classification vs regression)
            and whether class weighting may be needed.
        plan: PreprocessingPlan revealing available features, encodings, and whether
            class weighting is recommended.

    Returns:
        list[ModelCandidateConfig]: A list of model configurations, each containing:
            - model_id: Unique identifier for the model type
            - display_name: Human-readable model name for reports
            - family: ModelFamily enum categorizing the algorithm
            - enabled: Boolean indicating if the model is suitable for this dataset
            - hyperparams: Dictionary of tuned hyperparameter values
            - rationale: Explanation of why this model fits the task
    """
    n_rows = profile.n_rows
    mlp_hidden = [128, 64] if n_rows >= 400 else [64, 32]
    mlp_epochs = 60 if n_rows >= 300 else 45

    if framing.task_type == TaskType.CLASSIFICATION:
        cw = "balanced" if plan.use_class_weight else None
        return [
            ModelCandidateConfig(
                model_id="logistic_regression",
                display_name="Logistic Regression",
                family=ModelFamily.LOGISTIC_REGRESSION,
                enabled=True,
                hyperparams={"C": 1.0, "max_iter": 1000, "class_weight": cw},
                rationale="Fast, interpretable linear baseline with calibrated probabilities.",
            ),
            ModelCandidateConfig(
                model_id="random_forest",
                display_name="Random Forest Classifier",
                family=ModelFamily.RANDOM_FOREST,
                enabled=True,
                hyperparams={"n_estimators": 200, "max_depth": 12, "class_weight": cw},
                rationale="Strong non-linear ensemble resilient to interactions and mixed feature types.",
            ),
            ModelCandidateConfig(
                model_id="hist_gradient_boosting",
                display_name="HistGradientBoosting Classifier",
                family=ModelFamily.HIST_GRADIENT_BOOSTING,
                enabled=True,
                hyperparams={"max_iter": 150, "learning_rate": 0.08, "max_depth": 6},
                rationale="High-accuracy boosted trees well suited for tabular classification.",
            ),
            ModelCandidateConfig(
                model_id="svm",
                display_name="Support Vector Machine (RBF)",
                family=ModelFamily.SVM,
                enabled=n_rows <= 5000,
                hyperparams={"C": 1.5, "kernel": "rbf", "class_weight": cw},
                rationale="Effective margin-based kernel classifier on scaled tabular datasets.",
            ),
            ModelCandidateConfig(
                model_id="pytorch_mlp",
                display_name="PyTorch Tabular MLP (Neural Net)",
                family=ModelFamily.PYTORCH_MLP,
                enabled=True,
                hyperparams={
                    "hidden_dims": mlp_hidden,
                    "dropout": 0.2,
                    "lr": 0.002,
                    "epochs": mlp_epochs,
                    "batch_size": 32,
                    "weight_decay": 1e-4,
                },
                rationale=(
                    "Deep learning baseline (PyTorch MLP with LayerNorm, ReLU, Dropout, AdamW, "
                    "and early stopping) for smooth non-linear representations."
                ),
            ),
        ]

    return [
        ModelCandidateConfig(
            model_id="ridge_regression",
            display_name="Ridge Regression",
            family=ModelFamily.RIDGE_REGRESSION,
            enabled=True,
            hyperparams={"alpha": 1.0},
            rationale="Regularized linear baseline to measure purely additive linear signal.",
        ),
        ModelCandidateConfig(
            model_id="random_forest",
            display_name="Random Forest Regressor",
            family=ModelFamily.RANDOM_FOREST,
            enabled=True,
            hyperparams={"n_estimators": 200, "max_depth": 14},
            rationale="Robust bagged tree ensemble handling non-linearities and feature interactions.",
        ),
        ModelCandidateConfig(
            model_id="hist_gradient_boosting",
            display_name="HistGradientBoosting Regressor",
            family=ModelFamily.HIST_GRADIENT_BOOSTING,
            enabled=True,
            hyperparams={"max_iter": 180, "learning_rate": 0.07, "max_depth": 6},
            rationale="State-of-the-art histogram boosted trees for structured tabular regression.",
        ),
        ModelCandidateConfig(
            model_id="svm",
            display_name="Support Vector Regressor (RBF)",
            family=ModelFamily.SVM,
            enabled=n_rows <= 5000,
            hyperparams={"C": 2.0, "epsilon": 0.1, "kernel": "rbf"},
            rationale="Smooth kernel regressor effective on scaled moderate-sized datasets.",
        ),
        ModelCandidateConfig(
            model_id="pytorch_mlp",
            display_name="PyTorch Tabular MLP (Neural Net)",
            family=ModelFamily.PYTORCH_MLP,
            enabled=True,
            hyperparams={
                "hidden_dims": mlp_hidden,
                "dropout": 0.15,
                "lr": 0.003,
                "epochs": mlp_epochs,
                "batch_size": 32,
                "weight_decay": 1e-4,
            },
            rationale=(
                "PyTorch neural network regressor with LayerNorm, ReLU, Dropout, AdamW, "
                "and validation early stopping."
            ),
        ),
    ]


def build_executive_summary(
    profile: DatasetProfile,
    framing: ProblemFraming,
    results: list[TrainingResult],
    chosen_model_id: str,
    llm_config: LLMConfig | None = None,
) -> str:
    """Build a crisp executive summary from observed results (optionally enhanced by LLM).

    Synthesizes the dataset profile, problem framing, training results, and chosen
    model into a concise natural language summary. Can optionally use an LLM to
    generate a more narrative summary comparing model performances.

    Args:
        profile: DatasetProfile containing the dataset name, shape, and memory usage.
        framing: ProblemFraming with target column and task type information.
        results: List of TrainingResult objects from all evaluated models.
        chosen_model_id: The model_id string of the selected champion model.
        llm_config: Optional LLMConfig for generating enriched natural language
            summary. If not enabled, returns a deterministic summary format.

    Returns:
        str: An executive summary paragraph (or deterministic multi-sentence string)
            describing the data science workflow outcome, key metrics, and
            model performance comparison.
    """
    successful = [r for r in results if not r.error]
    chosen = next((r for r in successful if r.model_id == chosen_model_id), None)
    if not chosen and successful:
        chosen = successful[0]

    if not chosen:
        return "No candidate models completed training successfully."

    metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in chosen.metrics.items())
    deterministic = (
        f"On dataset **{profile.dataset_name}** ({profile.n_rows} rows, {profile.n_cols} columns) "
        f"predicting **{framing.target_column}** ({framing.task_type.value}), "
        f"{len(successful)} candidate model(s) were trained and compared. "
        f"The selected champion model is **{chosen.display_name}**, achieving "
        f"**{chosen.primary_metric_name} = {chosen.primary_metric_value:.4f}** ({metrics_str}) "
        f"in {chosen.train_time_sec:.2f}s."
    )

    if llm_config and llm_config.is_enabled:
        leaderboard = [
            f"- {r.display_name}: {r.primary_metric_name}={r.primary_metric_value:.4f}, time={r.train_time_sec:.2f}s"
            for r in successful
        ]
        prompt = (
            "Write a concise 1-paragraph executive summary comparing these ML & PyTorch MLP results. "
            "Cite ONLY the exact numbers below:\n"
            f"Dataset: {profile.dataset_name} ({profile.n_rows} rows), Task: {framing.task_type.value}, "
            f"Target: {framing.target_column}\n"
            f"Selected champion: {chosen.display_name} ({metrics_str})\n"
            "All models:\n" + "\n".join(leaderboard)
        )
        llm_text = generate_llm_text(prompt, llm_config, max_tokens=300)
        if llm_text:
            return llm_text

    return deterministic
