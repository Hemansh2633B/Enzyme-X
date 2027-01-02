"""WP4: PCA-width sensitivity must carry explicit positive/negative controls."""

from __future__ import annotations

import pytest

from enzyme_x.prediction.evaluation.controls import GroupedDesign, pca_width_sweep


def test_sweep_runs_both_controls_at_each_requested_width() -> None:
    design = GroupedDesign(
        n_proteins=40,
        n_publications=10,
        blocks_per_protein=5,
        embedding_dim=8,
    )
    rows = pca_width_sweep(
        design=design,
        embedding_dim=8,
        widths=(2, None),
        seed=5,
        n_seeds=1,
        n_perm=20,
    )

    assert [row["pca_components"] for row in rows] == [2, None]
    assert all(row["embedding_dim"] == 8 for row in rows)
    for row in rows:
        assert len(row["positive_control"]["permutation_p_values"]) == 1
        assert len(row["negative_control"]["permutation_p_values"]) == 1
        assert 0.0 <= row["positive_control"]["recovered_fraction"] <= 1.0
        assert 0.0 <= row["negative_control"]["passed_fraction"] <= 1.0
    assert rows[0]["width_note"].startswith("requested width")
    assert rows[1]["width_note"] == "raw features (no PCA)"


def test_raw_width_control_can_recover_the_planted_signal() -> None:
    design = GroupedDesign(
        n_proteins=40,
        n_publications=10,
        blocks_per_protein=5,
        embedding_dim=8,
    )
    row = pca_width_sweep(
        design=design,
        embedding_dim=8,
        widths=(None,),
        seed=5,
        n_seeds=1,
        n_perm=100,
    )[0]
    assert row["positive_control"]["recovered"] is True
    assert row["negative_control"]["passed"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embedding_dim": 0},
        {"n_seeds": 0},
        {"n_perm": 0},
        {"widths": ()},
        {"widths": (0,)},
    ],
)
def test_invalid_sweep_parameters_are_refused(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        pca_width_sweep(**kwargs)
