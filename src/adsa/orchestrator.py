"""Human-in-the-loop workflow orchestrator with explicit approval gates."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from .advisor import (
    build_executive_summary,
    suggest_candidate_models,
    suggest_preprocessing_plan,
    suggest_problem_framing,
)
from .inspector import infer_task_for_target, inspect_dataframe
from .llm import LLMConfig
from .preprocessor import PreparedData, prepare_datasets
from .reporter import generate_report
from .state import (
    ApprovalRecord,
    ModelCandidateConfig,
    PreprocessingPlan,
    ProblemFraming,
    RunArtifacts,
    TaskType,
    WorkflowSession,
    WorkflowStage,
)
from .trainer import train_and_evaluate_candidates


class AssistantOrchestrator:
    """Stateful step-gated orchestrator for the Autonomous Data Science Assistant.

    Manages the complete end-to-end machine learning workflow with explicit human
    approval gates. Each stage must be approved before proceeding to the next,
    ensuring transparency and control over automated decisions. Supports both
    interactive mode (with prompts) and non-interactive mode (auto-approve).

    Attributes:
        df (pd.DataFrame): Copy of the input dataset (never modified in place).
        output_root (Path): Root directory for all outputs and reports.
        llm_config (LLMConfig): Configuration for optional LLM enhancements.
        session (WorkflowSession): Current workflow state and stage.
        dataset_name (str): Human-readable dataset identifier.
        source_path (str | None): Original data source path for audit trails.
        prepared_data (PreparedData | None): Transformed train/test splits after
            preprocessing completes.

    Args:
        df: Input DataFrame containing the dataset to be processed.
        dataset_name: Human-readable name for the dataset in reports.
        source_path: Optional path string for audit trail in the session log.
        output_root: Root directory for reports, model artifacts, and charts.
        llm_config: Optional LLM configuration for narrative generation. If None,
            uses default configuration from environment variables.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_name: str = "dataset",
        source_path: str | None = None,
        output_root: str | Path = "outputs",
        llm_config: LLMConfig | None = None,
    ):
        self.df = df.copy()
        self.output_root = Path(output_root)
        self.llm_config = llm_config or LLMConfig.from_env()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_id = uuid4().hex[:6]
        run_id = f"{ts}_{short_id}"
        self.output_dir = self.output_root / run_id
        self.session = WorkflowSession(run_id=run_id, stage=WorkflowStage.INIT)
        self.dataset_name = dataset_name
        self.source_path = source_path
        self.prepared_data: PreparedData | None = None

    def _require_stage(self, expected: WorkflowStage) -> None:
        """Validate that the current workflow stage matches the expected stage.

        Ensures state machine transitions are valid and prevents operating on
        data that isn't ready for the requested operation.

        Args:
            expected: The WorkflowStage that is required for the upcoming operation.

        Raises:
            RuntimeError: If the current session stage doesn't match the expected stage.
        """
        if self.session.stage != expected:
            raise RuntimeError(
                f"Invalid workflow transition: expected stage '{expected.value}', "
                f"but current stage is '{self.session.stage.value}'."
            )

    def _persist_session(self) -> None:
        """Persist the current workflow session state to a JSON file.

        Creates the output directory if needed and writes the session state
        (including all approvals, profiles, and results) to session.json.
        This enables workflow resumption and provides an audit trail.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "session.json").write_text(
            self.session.model_dump_json(indent=2), encoding="utf-8"
        )

    def start_inspection(self, target_override: str | None = None) -> WorkflowSession:
        """Stage 1: Inspect the dataset and propose problem framing for Gate 1.

        Analyzes the raw DataFrame to detect column types, missing values,
        outliers, and suggest an appropriate target column and task type.
        This is the first step in the automated workflow.

        Args:
            target_override: Optional column name to use as target instead of
            automatic suggestion from naming patterns.

        Returns:
            WorkflowSession: Updated session with dataset_profile and
            problem_framing populated, and stage set to
            AWAITING_PROBLEM_APPROVAL.
        """
        profile = inspect_dataframe(
            self.df,
            dataset_name=self.dataset_name,
            source_path=self.source_path,
            target_override=target_override,
            llm_config=self.llm_config,
        )
        framing = suggest_problem_framing(profile, target_override=target_override)
        self.session.dataset_profile = profile
        self.session.problem_framing = framing
        self.session.stage = WorkflowStage.AWAITING_PROBLEM_APPROVAL
        return self.session

    def approve_problem_framing(
        self,
        approved_framing: ProblemFraming | None = None,
        reviewer_note: str = "",
        approve: bool = True,
    ) -> WorkflowSession:
        """Gate 1: Human approves/modifies target column, task type, and ignored columns.

        Records the reviewer's decision about the problem framing and transitions
        to the preprocessing stage. If rejected, the workflow is aborted.

        Args:
            approved_framing: Optional modified ProblemFraming from human review.
                If None, uses the original proposed framing.
            reviewer_note: Optional note from the reviewer explaining their
                decision or any concerns.
            approve: If True, accepts the framing; if False, rejects and aborts.

        Returns:
            WorkflowSession: Updated session with stage set to
            AWAITING_PREPROCESSING_APPROVAL (if approved) or
            ABORTED (if rejected).
        """
        self._require_stage(WorkflowStage.AWAITING_PROBLEM_APPROVAL)
        assert self.session.dataset_profile is not None
        assert self.session.problem_framing is not None

        if not approve:
            self.session.approvals.append(
                ApprovalRecord(
                    gate="Gate 1: Problem Framing",
                    decision="rejected",
                    reviewer_note=reviewer_note or "Aborted by reviewer at problem framing gate.",
                )
            )
            self.session.stage = WorkflowStage.ABORTED
            return self.session

        proposed = self.session.problem_framing
        chosen = approved_framing or proposed

        # Ensure task type & metric stay valid if user switched target without changing task
        if chosen.target_column != proposed.target_column and approved_framing is not None:
            if chosen.target_column in self.df.columns and chosen.task_type == proposed.task_type:
                inferred = infer_task_for_target(self.df[chosen.target_column])
                if approved_framing.task_type == proposed.task_type:
                    chosen = chosen.model_copy(
                        update={
                            "task_type": inferred,
                            "primary_metric": (
                                "f1_weighted" if inferred == TaskType.CLASSIFICATION else "r2"
                            ),
                        }
                    )

        changes: list[str] = []
        if chosen.target_column != proposed.target_column:
            changes.append(f"target: {proposed.target_column} -> {chosen.target_column}")
        if chosen.task_type != proposed.task_type:
            changes.append(f"task: {proposed.task_type.value} -> {chosen.task_type.value}")
        if set(chosen.ignored_columns) != set(proposed.ignored_columns):
            changes.append(f"ignored_columns: {proposed.ignored_columns} -> {chosen.ignored_columns}")
        if chosen.primary_metric != proposed.primary_metric:
            changes.append(f"primary_metric: {proposed.primary_metric} -> {chosen.primary_metric}")

        self.session.problem_framing = chosen
        self.session.approvals.append(
            ApprovalRecord(
                gate="Gate 1: Problem Framing",
                decision="modified" if changes else "approved",
                reviewer_note=reviewer_note,
                changes_summary=changes,
            )
        )

        # Generate Stage 2 preprocessing plan
        plan = suggest_preprocessing_plan(
            self.session.dataset_profile, chosen, llm_config=self.llm_config
        )
        self.session.preprocessing_plan = plan
        self.session.stage = WorkflowStage.AWAITING_PREPROCESSING_APPROVAL
        return self.session

    def approve_preprocessing_plan(
        self,
        approved_plan: PreprocessingPlan | None = None,
        reviewer_note: str = "",
        approve: bool = True,
    ) -> WorkflowSession:
        """Gate 2: Human approves/modifies preprocessing steps, split, and CV folds.

        Records the reviewer's decision about the preprocessing plan and transitions
        to the model candidate selection stage. If rejected, the workflow is aborted.

        Args:
            approved_plan: Optional modified PreprocessingPlan from human review.
                If None, uses the original proposed plan.
            reviewer_note: Optional note from the reviewer explaining their
                decision or any concerns.
            approve: If True, accepts the plan; if False, rejects and aborts.

        Returns:
            WorkflowSession: Updated session with stage set to
            AWAITING_MODEL_APPROVAL (if approved) or ABORTED (if rejected).
        """
        self._require_stage(WorkflowStage.AWAITING_PREPROCESSING_APPROVAL)
        assert self.session.dataset_profile is not None
        assert self.session.problem_framing is not None
        assert self.session.preprocessing_plan is not None

        if not approve:
            self.session.approvals.append(
                ApprovalRecord(
                    gate="Gate 2: Preprocessing Plan",
                    decision="rejected",
                    reviewer_note=reviewer_note or "Aborted by reviewer at preprocessing gate.",
                )
            )
            self.session.stage = WorkflowStage.ABORTED
            return self.session

        proposed = self.session.preprocessing_plan
        chosen = approved_plan or proposed

        changes: list[str] = []
        for field in (
            "drop_duplicates",
            "drop_columns",
            "numeric_impute",
            "categorical_impute",
            "outlier_strategy",
            "scaling",
            "categorical_encoding",
            "test_size",
            "cv_folds",
            "use_class_weight",
        ):
            old_v = getattr(proposed, field)
            new_v = getattr(chosen, field)
            if old_v != new_v:
                changes.append(f"{field}: {old_v} -> {new_v}")

        self.session.preprocessing_plan = chosen
        self.session.approvals.append(
            ApprovalRecord(
                gate="Gate 2: Preprocessing Plan",
                decision="modified" if changes else "approved",
                reviewer_note=reviewer_note,
                changes_summary=changes,
            )
        )

        # Generate Stage 3 candidate models
        candidates = suggest_candidate_models(
            self.session.dataset_profile, self.session.problem_framing, chosen
        )
        self.session.model_candidates = candidates
        self.session.stage = WorkflowStage.AWAITING_MODEL_APPROVAL
        return self.session

    def approve_and_train_models(
        self,
        approved_candidates: list[ModelCandidateConfig] | None = None,
        reviewer_note: str = "",
        approve: bool = True,
        progress_callback: Any | None = None,
    ) -> WorkflowSession:
        """Gate 3: Human approves candidate models & hyperparameters, then runs training.

        Records the reviewer's decision about model selection and initiates
        the actual model training and evaluation process. If rejected, the workflow
        is aborted before any training begins.

        Args:
            approved_candidates: Optional modified list of ModelCandidateConfig
                objects. If None, uses the originally proposed candidates.
            reviewer_note: Optional note from the reviewer explaining their
                decision or any concerns.
            approve: If True, proceeds with training; if False, rejects and aborts.
            progress_callback: Optional callable invoked during training to report
                progress as (current_index, total, model_name).

        Returns:
            WorkflowSession: Updated session with training_results populated,
            stage set to AWAITING_REPORT_APPROVAL (if approved) or
            ABORTED (if rejected).
        """
        self._require_stage(WorkflowStage.AWAITING_MODEL_APPROVAL)
        assert self.session.problem_framing is not None
        assert self.session.preprocessing_plan is not None

        if not approve:
            self.session.approvals.append(
                ApprovalRecord(
                    gate="Gate 3: Candidate Models",
                    decision="rejected",
                    reviewer_note=reviewer_note or "Aborted by reviewer before model training.",
                )
            )
            self.session.stage = WorkflowStage.ABORTED
            return self.session

        proposed = self.session.model_candidates
        chosen = approved_candidates if approved_candidates is not None else proposed

        changes: list[str] = []
        prop_map = {c.model_id: c for c in proposed}
        for c in chosen:
            prev = prop_map.get(c.model_id)
            if prev is None:
                changes.append(f"added {c.model_id}")
            else:
                if prev.enabled != c.enabled:
                    changes.append(f"{c.model_id}.enabled: {prev.enabled} -> {c.enabled}")
                if prev.hyperparams != c.hyperparams:
                    changes.append(f"{c.model_id}.hyperparams updated")

        self.session.model_candidates = chosen
        self.session.approvals.append(
            ApprovalRecord(
                gate="Gate 3: Candidate Models",
                decision="modified" if changes else "approved",
                reviewer_note=reviewer_note,
                changes_summary=changes,
            )
        )

        # Execute approved preprocessing + training
        self.prepared_data = prepare_datasets(
            self.df, self.session.problem_framing, self.session.preprocessing_plan
        )
        results = train_and_evaluate_candidates(
            prepared=self.prepared_data,
            framing=self.session.problem_framing,
            plan=self.session.preprocessing_plan,
            candidates=chosen,
            models_dir=self.output_dir / "models",
            progress_callback=progress_callback,
        )
        self.session.training_results = results
        valid = [r for r in results if not r.error]
        self.session.recommended_model_id = valid[0].model_id if valid else None
        self.session.selected_model_id = self.session.recommended_model_id
        self.session.stage = WorkflowStage.AWAITING_REPORT_APPROVAL
        return self.session

    def approve_and_generate_report(
        self,
        selected_model_id: str | None = None,
        reviewer_note: str = "",
        approve: bool = True,
    ) -> WorkflowSession:
        """Gate 4: Human confirms final champion model and approves report/artifact export.

        Final approval gate that selects the champion model and generates all
        output artifacts (Markdown report, HTML report, model bundle). If rejected,
        the workflow is aborted before any reports are generated.

        Args:
            selected_model_id: Optional model_id of the selected champion. If None,
                uses the recommended model from training results.
            reviewer_note: Optional note from the reviewer explaining their
                decision or any concerns.
            approve: If True, generates reports and artifacts; if False, rejects.

        Returns:
            WorkflowSession: Updated session with artifacts populated,
            stage set to COMPLETED (if approved) or ABORTED (if rejected).

        Raises:
            RuntimeError: If no valid trained models are available to select.
        """
        self._require_stage(WorkflowStage.AWAITING_REPORT_APPROVAL)
        assert self.session.dataset_profile is not None
        assert self.session.problem_framing is not None
        assert self.session.preprocessing_plan is not None

        if not approve:
            self.session.approvals.append(
                ApprovalRecord(
                    gate="Gate 4: Champion & Report",
                    decision="rejected",
                    reviewer_note=reviewer_note or "Aborted by reviewer at report approval gate.",
                )
            )
            self.session.stage = WorkflowStage.ABORTED
            return self.session

        chosen_id = selected_model_id or self.session.recommended_model_id
        if not chosen_id:
            raise RuntimeError("No valid trained model is available to finalize the report.")

        changes: list[str] = []
        if (
            self.session.recommended_model_id
            and chosen_id != self.session.recommended_model_id
        ):
            changes.append(
                f"champion override: {self.session.recommended_model_id} -> {chosen_id}"
            )

        self.session.selected_model_id = chosen_id
        self.session.approvals.append(
            ApprovalRecord(
                gate="Gate 4: Champion & Report",
                decision="modified" if changes else "approved",
                reviewer_note=reviewer_note,
                changes_summary=changes,
            )
        )

        summary = build_executive_summary(
            profile=self.session.dataset_profile,
            framing=self.session.problem_framing,
            results=self.session.training_results,
            chosen_model_id=chosen_id,
            llm_config=self.llm_config,
        )
        self.session.llm_report_narrative = summary

        artifacts: RunArtifacts = generate_report(
            run_id=self.session.run_id,
            output_dir=self.output_dir,
            profile=self.session.dataset_profile,
            framing=self.session.problem_framing,
            plan=self.session.preprocessing_plan,
            results=self.session.training_results,
            chosen_model_id=chosen_id,
            approvals=self.session.approvals,
            executive_summary=summary,
            cleaning_summary=self.prepared_data.cleaning_summary if self.prepared_data else None,
        )
        self.session.artifacts = artifacts
        self.session.stage = WorkflowStage.COMPLETED
        self._persist_session()
        return self.session
