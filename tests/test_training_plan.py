import pytest

from docrlvr.training_plan import estimate_training_plan


def test_two_thousand_documents_do_not_complete_200_step_warmup():
    plan = estimate_training_plan(num_rows=2000, batch_size=32, epochs=1, warmup_steps=200)
    assert plan.updates_per_epoch == 62
    assert plan.total_updates == 62
    assert not plan.warmup_completed
    assert plan.peak_lr_fraction_at_end == pytest.approx(0.31)


def test_warmup_completes_when_steps_are_sufficient():
    plan = estimate_training_plan(num_rows=6400, batch_size=32, epochs=1, warmup_steps=200)
    assert plan.total_updates == 200
    assert plan.warmup_completed
    assert plan.peak_lr_fraction_at_end == 1.0


def test_training_plan_rejects_dataset_smaller_than_one_batch():
    with pytest.raises(ValueError):
        estimate_training_plan(num_rows=10, batch_size=32)
