from __future__ import annotations

import json
import uuid
from pathlib import Path

from datasets import Dataset

from groundcortex.buffer.db import Database
from groundcortex.pipeline.generator import ExampleGenerator, GenerateFn
from groundcortex.pipeline.models import TrainingExample

_STATIC_DIR = Path(__file__).parent.parent / "static"
_REGULARIZATION_PATH = _STATIC_DIR / "regularization.json"


def _load_regularization(run_id: str) -> list[TrainingExample]:
    data = json.loads(_REGULARIZATION_PATH.read_text(encoding="utf-8"))
    return [
        TrainingExample(
            run_id=run_id,
            experience_id=None,
            variant="regularization",
            messages=[
                {"role": "user", "content": item["q"]},
                {"role": "assistant", "content": item["a"]},
            ],
        )
        for item in data
    ]


class CurriculumManager:
    """Builds the HuggingFace Dataset for a training run.

    For trained experiences: reloads the full set of training rows from the
    most recent run that trained each one (never the held-out validation
    probe), so an unchanged experience is trained on the same examples every
    run.
    For pending experiences: generates new rows via ExampleGenerator.
    Always appends static regularization examples (never cached).
    Validation probes are generated only for experiences that have none and are
    never part of the training dataset.
    """

    def __init__(self, db: Database, generate_fn: GenerateFn | None = None) -> None:
        self._db = db
        self._generator = ExampleGenerator(generate_fn)
        # Experience id of each row of the last dataset built (None for
        # regularization rows), in dataset order. Bookkeeping only: build()'s
        # return value does not depend on it.
        self.dataset_experience_ids: list[str | None] = []

    def build(
        self, run_id: str, train_ids: list[str] | None = None,
    ) -> tuple[Dataset, list[TrainingExample], list[TrainingExample]]:
        """Return (hf_dataset, training_rows, validation_rows).

        The caller is responsible for saving all returned rows to the DB after
        the run_id is committed (to maintain FK integrity). Validation rows are
        returned separately so the caller can re-stamp them with the real run_id
        before saving - they must be in the DB before evaluate_adapter() runs.

        train_ids=None is the default scope: every pending + trained experience.
        An explicit list (from a scope strategy) trains only those experiences;
        see _build_subset().
        """
        if train_ids is not None:
            return self._build_subset(run_id, train_ids)

        scope = self._db.get_training_scope()
        pending_ids = {exp.id for exp in scope if exp.status == "pending"}
        trained_ids = [exp.id for exp in scope if exp.status == "trained"]

        # Reload every training row (no validation probes) of each trained
        # experience from the latest run that trained it
        cached = self._db.get_cached_examples(trained_ids)

        # Generate new examples for pending experiences; re-stamp with new run_id
        new_examples: list[TrainingExample] = []
        for exp in scope:
            if exp.id not in pending_ids:
                continue
            generated = self._generator.generate(exp, run_id)
            new_examples.extend(generated)

        # Regularization (always fresh, not cached)
        regularization = _load_regularization(run_id)

        all_examples = cached + new_examples + regularization

        # Re-stamp cached examples with the current run_id for the audit trail;
        # once saved, they become the latest run's rows for these experiences
        stamped: list[TrainingExample] = []
        for ex in cached:
            stamped.append(
                TrainingExample(
                    id=str(uuid.uuid4()),
                    run_id=run_id,
                    experience_id=ex.experience_id,
                    variant=ex.variant,
                    messages=ex.messages,
                )
            )
        all_rows = stamped + new_examples + regularization

        # Ensure every experience in scope has a held-out validation example.
        # Check which ones are missing and generate+save them now.
        all_exp_ids = [exp.id for exp in scope]
        existing_val = {
            ex.experience_id
            for ex in self._db.get_validation_examples(all_exp_ids)
        }
        new_val: list[TrainingExample] = []
        for exp in scope:
            if exp.id not in existing_val:
                new_val.append(self._generator.generate_validation(exp, run_id))

        # Build HuggingFace dataset from messages lists (validation rows excluded)
        hf_data = [{"messages": ex.messages} for ex in all_examples]
        dataset = Dataset.from_list(hf_data)
        self.dataset_experience_ids = [ex.experience_id for ex in all_examples]

        return dataset, all_rows, new_val

    def _build_subset(
        self, run_id: str, train_ids: list[str],
    ) -> tuple[Dataset, list[TrainingExample], list[TrainingExample]]:
        """Explicit scope: the dataset holds only train_ids' examples + regularization.

        Bookkeeping matches the default path, so the training_examples cache stays
        complete whatever the selection: examples are generated (and returned for
        saving) for every pending experience, selected or not, and every current
        experience gets a held-out validation example. Selected trained
        experiences reuse all training rows of their most recent run (never the
        validation probe); a selected experience with no stored rows is generated.
        """
        scope = self._db.get_training_scope()
        selected = set(train_ids)
        trained_sel = [exp.id for exp in scope if exp.status == "trained" and exp.id in selected]

        cached = self._db.get_cached_examples(trained_sel)
        have_cache = {ex.experience_id for ex in cached}

        new_examples: list[TrainingExample] = []
        for exp in scope:
            needs = exp.status == "pending" or (exp.id in selected and exp.id not in have_cache)
            if needs:
                new_examples.extend(self._generator.generate(exp, run_id))

        regularization = _load_regularization(run_id)

        stamped = [
            TrainingExample(
                id=str(uuid.uuid4()),
                run_id=run_id,
                experience_id=ex.experience_id,
                variant=ex.variant,
                messages=ex.messages,
            )
            for ex in cached
        ]
        train_new = [ex for ex in new_examples if ex.experience_id in selected]
        all_examples = cached + train_new + regularization
        all_rows = stamped + new_examples + regularization

        existing_val = {
            ex.experience_id
            for ex in self._db.get_validation_examples([exp.id for exp in scope])
        }
        new_val = [
            self._generator.generate_validation(exp, run_id)
            for exp in scope if exp.id not in existing_val
        ]

        dataset = Dataset.from_list([{"messages": ex.messages} for ex in all_examples])
        self.dataset_experience_ids = [ex.experience_id for ex in all_examples]
        return dataset, all_rows, new_val
