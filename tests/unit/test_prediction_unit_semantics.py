"""Regression tests for dimension-safe prediction units and conditions.

All values here are synthetic unit examples, not experimental evidence.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from enzyme_x.prediction.data.conditions import (
    CONDITION_FEATURE_SCHEMA_VERSION,
    CONDITION_NUMERIC_FEATURES,
    extract_conditions,
)
from enzyme_x.prediction.data.units import convert, dimension_of
from enzyme_x.prediction.features import derived as derived_features
from enzyme_x.prediction.features.matrix import assemble_matrix
from enzyme_x.prediction.targets.registry import (
    RATE_DERIVATION_FORMULAS,
    get_target,
    map_endpoint,
    rate_derivation_formula,
    resolve_target_transform,
)


@pytest.mark.parametrize(
    "unit,expected",
    [
        ("umol/ml", 1.0),
        ("µmol/mL", 1.0),
        ("nmol/ml", 0.001),
        ("nmol/mL", 0.001),
        ("mmol/ml", 1000.0),
        ("mmol/mL", 1000.0),
    ],
)
def test_molar_per_ml_units_are_exact(unit: str, expected: float) -> None:
    result = convert(1.0, unit, expected_dimension="molar_concentration")
    assert result.ok
    assert result.normalized_value == pytest.approx(expected)
    assert result.canonical_unit == "mM"


def test_umol_per_ml_method_records_the_equivalence() -> None:
    result = convert(1.0, "µmol/mL", expected_dimension="molar_concentration")
    assert result.method_id == "micromolar_per_ml_to_millimolar"
    assert "µmol/mL = mmol/L = mM" in result.method
    assert result.method_description == "µmol/mL = mmol/L = mM"


@pytest.mark.parametrize(
    "unit,expected",
    [("ug/l", 0.000001), ("g/ml", 1000.0), ("mg/l", 0.001), ("g/l", 1.0)],
)
def test_mass_concentration_units_are_exact(unit: str, expected: float) -> None:
    result = convert(1.0, unit, expected_dimension="mass_concentration")
    assert result.ok
    assert result.normalized_value == pytest.approx(expected)
    assert result.canonical_unit == "mg/mL"


@pytest.mark.parametrize(
    "unit,expected",
    [("nm", 0.001), ("um", 1.0), ("µm", 1.0), ("mm", 1000.0), ("cm", 10000.0), ("m", 1_000_000.0)],
)
def test_length_units_require_explicit_length_context(unit: str, expected: float) -> None:
    result = convert(1.0, unit, expected_dimension="length")
    assert result.ok
    assert result.normalized_value == pytest.approx(expected)
    assert result.canonical_unit == "µm"
    assert dimension_of(unit, expected_dimension="length") == "length"


def test_ambiguous_short_units_keep_legacy_molar_default() -> None:
    # The raw registry spellings nM/uM/mM/M remain molar.  Lowercase ambiguous
    # spellings retain their historical default unless a caller declares length.
    assert convert(
        1.0, "nM", expected_dimension="molar_concentration"
    ).normalized_value == pytest.approx(1e-6)
    assert convert(
        1.0, "nm", expected_dimension="molar_concentration"
    ).normalized_value == pytest.approx(1e-6)
    assert convert(1.0, "nm").dimension == "molar_concentration"
    assert not convert(1.0, "nM", expected_dimension="length").ok


@pytest.mark.parametrize(
    "unit,expected",
    [("da", 1.0), ("g/mol", 1.0), ("kda", 1000.0), ("mda", 1_000_000.0), ("kg/mol", 1000.0)],
)
def test_molar_mass_units_are_exact(unit: str, expected: float) -> None:
    result = convert(1.0, unit, expected_dimension="molar_mass")
    assert result.ok
    assert result.normalized_value == pytest.approx(expected)
    assert result.canonical_unit == "Da"


@pytest.mark.parametrize(
    "unit,expected",
    [("m2/g", 1.0), ("m²/g", 1.0), ("cm2/g", 0.0001), ("cm²/g", 0.0001), ("m2/kg", 0.001)],
)
def test_specific_surface_area_units_are_exact(unit: str, expected: float) -> None:
    result = convert(1.0, unit, expected_dimension="specific_surface_area")
    assert result.ok
    assert result.normalized_value == pytest.approx(expected)
    assert result.canonical_unit == "m²/g"


def test_mass_to_molar_uses_recorded_analyte_molar_mass() -> None:
    result = convert(
        166.13,
        "mg/L",
        expected_dimension="molar_concentration",
        molar_mass_g_mol=166.13,
    )
    assert result.ok
    assert result.normalized_value == pytest.approx(1.0)
    assert result.method == "mass_to_molar_via_molar_mass_166.13"
    assert result.dimension == "molar_concentration"
    assert result.canonical_unit == "mM"
    one = convert(1.0, "mg/L", expected_dimension="molar_concentration", molar_mass_g_mol=166.13)
    assert one.normalized_value == pytest.approx(1.0 / 166.13)


def test_cross_dimension_conversion_requires_molar_mass() -> None:
    result = convert(1.0, "mg/L", expected_dimension="molar_concentration")
    assert not result.ok
    assert result.reason == "dimension_mismatch"
    assert not convert(1.0, "not-a-unit").ok


def _condition_experiment(**overrides) -> SimpleNamespace:
    values = {
        "conditions": {},
        "substrate_properties": {},
        "duration_value": None,
        "duration_unit": None,
        "temperature_c": None,
        "ph": None,
        "enzyme_concentration_value": None,
        "enzyme_concentration_unit": None,
        "assay_method": None,
        "material_category": "polymer",
        "material_name": "PET",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_v3_mass_reported_enzyme_loading_lands_in_mass_field() -> None:
    conditions = extract_conditions(
        _condition_experiment(enzyme_concentration_value=2.0, enzyme_concentration_unit="mg/mL")
    )
    assert CONDITION_FEATURE_SCHEMA_VERSION == "exp-conditions-v3"
    assert conditions["enzyme_loading_mg_ml"] == pytest.approx(2.0)
    assert conditions["enzyme_loading_molar_mm"] is None
    assert conditions["enzyme_loading_normalized"] == pytest.approx(2.0)
    assert conditions["enzyme_loading_dimension"] == "mass_concentration"
    assert conditions["enzyme_loading_value_raw"] == 2.0
    assert conditions["enzyme_loading_unit_raw"] == "mg/mL"
    assert "enzyme_loading_normalized" not in CONDITION_NUMERIC_FEATURES
    assert "substrate_concentration_normalized" not in CONDITION_NUMERIC_FEATURES


def test_v3_molar_enzyme_loading_uses_only_supplied_protein_mw() -> None:
    experiment = _condition_experiment(
        enzyme_concentration_value=1.0, enzyme_concentration_unit="µM"
    )
    with_mw = extract_conditions(experiment, protein_molecular_weight_da=30000.0)
    assert with_mw["enzyme_loading_molar_mm"] == pytest.approx(0.001)
    assert with_mw["enzyme_loading_mg_ml"] == pytest.approx(0.03)
    assert (
        "molar_to_mass_via_protein_molecular_weight"
        in with_mw["enzyme_loading_mass_conversion_method"]
    )
    assert with_mw["enzyme_loading_source_dimension"] == "molar_concentration"
    without_mw = extract_conditions(experiment)
    assert without_mw["enzyme_loading_molar_mm"] == pytest.approx(0.001)
    assert without_mw["enzyme_loading_mg_ml"] is None
    assert without_mw["enzyme_loading_normalized"] == pytest.approx(0.001)


def test_v3_particle_length_and_material_conversions() -> None:
    conditions = extract_conditions(
        _condition_experiment(
            substrate_properties={
                "particle_size_value": 100.0,
                "particle_size_unit": "nm",
                "mw_value": 2.0,
                "mw_unit": "kDa",
                "mn_value": 1.0,
                "mn_unit": "g/mol",
                "thickness_value": 0.25,
                "thickness_unit": "mm",
                "surface_area_value": 1.0,
                "surface_area_unit": "cm²/g",
            }
        )
    )
    assert conditions["particle_size_um"] == pytest.approx(0.1)
    assert conditions["particle_size"] == 100.0
    assert conditions["mw_da"] == pytest.approx(2000.0)
    assert conditions["mn_da"] == pytest.approx(1.0)
    assert conditions["thickness_um"] == pytest.approx(250.0)
    assert conditions["surface_area_m2_g"] == pytest.approx(0.0001)


def test_v3_crystallinity_does_not_guess_generic_unitless_values() -> None:
    generic = extract_conditions(
        _condition_experiment(substrate_properties={"crystallinity": 0.25})
    )
    assert generic["crystallinity_percent"] is None
    assert generic["crystallinity_raw"] == 0.25
    fraction = extract_conditions(
        _condition_experiment(substrate_properties={"crystallinity_fraction": 0.25})
    )
    assert fraction["crystallinity_percent"] == pytest.approx(25.0)
    assert fraction["crystallinity_conversion_method"] == "fraction_to_percent"
    percent = extract_conditions(
        _condition_experiment(substrate_properties={"crystallinity_percent": 8.5})
    )
    assert percent["crystallinity_percent"] == pytest.approx(8.5)


def test_v3_explicit_crystallinity_percent_takes_precedence_over_generic_alias() -> None:
    conditions = extract_conditions(
        _condition_experiment(
            substrate_properties={"crystallinity": 0.25, "crystallinity_percent": 8.5}
        )
    )
    assert conditions["crystallinity_percent"] == pytest.approx(8.5)
    assert conditions["crystallinity_conversion_method"] == "identity"


def test_v3_substrate_percent_requires_a_literal_percent_unit() -> None:
    percent = extract_conditions(
        _condition_experiment(conditions={"substrate_loading": 10.0, "substrate_loading_unit": "%"})
    )
    assert percent["substrate_loading_percent"] == pytest.approx(10.0)
    ambiguous = extract_conditions(
        _condition_experiment(
            conditions={"substrate_loading": 10.0, "substrate_loading_unit": "% w/v"}
        )
    )
    assert ambiguous["substrate_loading_percent"] is None
    assert ambiguous["substrate_loading_value_raw"] == 10.0


def test_v2_artifact_rows_assemble_through_dimension_aware_fallback() -> None:
    pd = pytest.importorskip("pandas")
    rows = [
        {
            "conditions": {
                "enzyme_loading_normalized": 2.0,
                "enzyme_loading_dimension": "mass_concentration",
                "enzyme_loading_canonical_unit": "mg/mL",
                "substrate_concentration_normalized": 4.0,
                "substrate_concentration_unit": "mg/mL",
                "particle_size": 100.0,
                "particle_size_unit": "nm",
            },
            "descriptors": {},
        },
        {
            "conditions": {
                "enzyme_loading_normalized": 0.001,
                "enzyme_loading_dimension": "molar_concentration",
                "enzyme_loading_unit": "mM",
                "substrate_concentration_normalized": 0.002,
                "substrate_concentration_unit": "mM",
                "particle_size": 100.0,
                "particle_size_unit": "furlong",
            },
            "descriptors": {},
        },
    ]
    frame, _ = assemble_matrix(rows, blocks=["conditions"])
    assert frame.loc[0, "cond_enzyme_loading_mg_ml"] == pytest.approx(2.0)
    assert pd.isna(frame.loc[0, "cond_enzyme_loading_molar_mm"])
    assert frame.loc[0, "cond_substrate_loading_mass_mg_ml"] == pytest.approx(4.0)
    assert frame.loc[0, "cond_particle_size_um"] == pytest.approx(0.1)
    assert frame.loc[1, "cond_enzyme_loading_molar_mm"] == pytest.approx(0.001)
    assert pd.isna(frame.loc[1, "cond_enzyme_loading_mg_ml"])
    assert frame.loc[1, "cond_substrate_loading_molar_mm"] == pytest.approx(0.002)
    assert pd.isna(frame.loc[1, "cond_particle_size_um"])


def test_v2_substrate_dimension_is_used_without_a_unit_alias() -> None:
    pd = pytest.importorskip("pandas")
    row = {
        "conditions": {
            "substrate_concentration_normalized": 0.002,
            "substrate_concentration_dimension": "molar_concentration",
        },
        "descriptors": {},
    }
    frame, _ = assemble_matrix([row], blocks=["conditions"])
    assert frame.loc[0, "cond_substrate_loading_molar_mm"] == pytest.approx(0.002)
    assert pd.isna(frame.loc[0, "cond_substrate_loading_mass_mg_ml"])


def test_zero_particle_size_is_preserved_as_raw_and_normalized_zero() -> None:
    conditions = extract_conditions(
        _condition_experiment(
            substrate_properties={"particle_size_value": 0.0, "particle_size_unit": "nm"}
        )
    )
    assert conditions["particle_size_value_raw"] == 0.0
    assert conditions["particle_size_um"] == 0.0


def test_v3_explicit_missing_loading_is_not_overwritten_by_legacy_alias() -> None:
    pd = pytest.importorskip("pandas")
    row = {
        "conditions": {
            "enzyme_loading_normalized": 99.0,
            "enzyme_loading_mg_ml": None,
            "enzyme_loading_molar_mm": 0.001,
        },
        "descriptors": {},
    }
    frame, _ = assemble_matrix([row], blocks=["conditions"])
    assert pd.isna(frame.loc[0, "cond_enzyme_loading_mg_ml"])
    assert frame.loc[0, "cond_enzyme_loading_molar_mm"] == pytest.approx(0.001)


def test_derived_features_are_row_wise_and_numerically_correct() -> None:
    conditions = {
        "duration_hours": 4.0,
        "enzyme_loading_mg_ml": 2.0,
        "substrate_loading_mass_mg_ml": 8.0,
        "temperature_c": 30.0,
        "ph": 7.0,
        "crystallinity_percent": 50.0,
        "surface_area_m2_g": 2.0,
        "particle_size_um": 100.0,
    }
    descriptors = {"theoretical_pi": 5.0}
    derived = derived_features.derive_features(conditions, descriptors)
    assert derived["log_duration_hours"] == pytest.approx(math.log(4.0))
    assert derived["log_enzyme_loading_mg_ml"] == pytest.approx(math.log(2.0))
    assert derived["enzyme_exposure_mg_ml_h"] == pytest.approx(8.0)
    assert derived["enzyme_per_substrate"] == pytest.approx(0.25)
    assert derived["substrate_per_enzyme"] == pytest.approx(4.0)
    assert derived["temp_duration"] == pytest.approx(120.0)
    assert derived["ph_minus_pi"] == pytest.approx(2.0)
    assert derived["crystallinity_surface_proxy"] == pytest.approx(100.0)
    assert derived["log_particle_size_um"] == pytest.approx(math.log(100.0))


def test_derived_features_propagate_none_and_invalid_zero_cases() -> None:
    empty = derived_features.derive_features({})
    assert set(empty) == set(derived_features.DERIVED_FEATURE_NAMES)
    assert all(value is None for value in empty.values())
    assert derived_features.log_duration_hours({"duration_hours": 0.0}) is None
    assert derived_features.log_enzyme_loading_mg_ml({"enzyme_loading_mg_ml": -1.0}) is None
    assert derived_features.log_particle_size_um({"particle_size_um": 0.0}) is None
    assert (
        derived_features.enzyme_exposure_mg_ml_h(
            {"enzyme_loading_mg_ml": 2.0, "duration_hours": 0.0}
        )
        == 0.0
    )
    assert (
        derived_features.enzyme_exposure_mg_ml_h(
            {"enzyme_loading_mg_ml": -2.0, "duration_hours": 2.0}
        )
        is None
    )
    assert (
        derived_features.enzyme_per_substrate(
            {"enzyme_loading_mg_ml": 2.0, "substrate_loading_mass_mg_ml": 0.0}
        )
        is None
    )
    assert (
        derived_features.substrate_per_enzyme(
            {"enzyme_loading_mg_ml": 0.0, "substrate_loading_mass_mg_ml": 2.0}
        )
        is None
    )
    assert (
        derived_features.enzyme_per_substrate(
            {"enzyme_loading_molar_mm": 2.0, "substrate_loading_mass_mg_ml": 2.0}
        )
        is None
    )


def test_derived_zero_and_negative_guards_are_explicit() -> None:
    assert derived_features.temp_duration({"temperature_c": 30.0, "duration_hours": 0.0}) == 0.0
    assert derived_features.temp_duration({"temperature_c": 30.0, "duration_hours": -1.0}) is None
    assert derived_features.ph_minus_pi({"ph": 7.0}, {}) is None
    assert (
        derived_features.crystallinity_surface_proxy(
            {"crystallinity_percent": 0.0, "surface_area_m2_g": 2.0}
        )
        == 0.0
    )
    assert (
        derived_features.crystallinity_surface_proxy(
            {"crystallinity_percent": 50.0, "surface_area_m2_g": 0.0}
        )
        == 0.0
    )
    assert (
        derived_features.crystallinity_surface_proxy(
            {"crystallinity_percent": -1.0, "surface_area_m2_g": 2.0}
        )
        is None
    )
    assert (
        derived_features.enzyme_per_substrate(
            {"enzyme_loading_mg_ml": 0.0, "substrate_loading_mass_mg_ml": 2.0}
        )
        == 0.0
    )
    assert (
        derived_features.substrate_per_enzyme(
            {"enzyme_loading_mg_ml": 2.0, "substrate_loading_mass_mg_ml": 0.0}
        )
        == 0.0
    )
    assert (
        derived_features.enzyme_per_substrate(
            {"enzyme_loading_mg_ml": -1.0, "substrate_loading_mass_mg_ml": 2.0}
        )
        is None
    )


def test_conditions_matrix_includes_derived_interaction_block() -> None:
    row = {
        "conditions": {
            "duration_hours": 4.0,
            "enzyme_loading_mg_ml": 2.0,
            "substrate_loading_mass_mg_ml": 8.0,
            "ph": 7.0,
            "polymer_architecture": "linear",
        },
        "descriptors": {"theoretical_pi": 5.0},
    }
    frame, blocks = assemble_matrix([row], blocks=["conditions"])
    assert "cond_derived_log_duration_hours" in blocks["conditions"]
    assert "cond_derived_ph_minus_pi" in blocks["conditions"]
    assert "cond_polymer_architecture" in blocks["conditions"]
    assert frame.loc[0, "cond_derived_enzyme_per_substrate"] == pytest.approx(0.25)
    assert frame.loc[0, "cond_derived_ph_minus_pi"] == pytest.approx(2.0)


def test_pls_and_knn_catalog_entries_have_requested_parameters() -> None:
    pytest.importorskip("sklearn")
    from enzyme_x.prediction.models.catalog import create_estimator

    pls = create_estimator("pls")
    knn = create_estimator("knn")
    assert pls.__class__.__name__ == "PLSRegression"
    assert pls.n_components == 5
    assert pls.max_iter == 1000
    assert knn.__class__.__name__ == "KNeighborsRegressor"
    assert knn.n_neighbors == 5
    assert knn.weights == "distance"


def test_log1p_cross_validation_metrics_are_original_scale() -> None:
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from enzyme_x.prediction.models.training import run_cross_validation

    class LogScalePipeline:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.log1p(X["x"].to_numpy())

    frame = pd.DataFrame({"x": [1.0, 3.0, 5.0, 7.0]})
    target = frame["x"].to_numpy()
    splits = [
        (np.array([0, 1]), np.array([2, 3])),
        (np.array([2, 3]), np.array([0, 1])),
    ]
    result = run_cross_validation(
        lambda _: LogScalePipeline(), frame, target, splits, target_transform="log1p"
    )
    assert result["oof_metrics"]["rmse"] == pytest.approx(0.0)
    assert result["prediction_scale"] == "original_target_units"


def test_log1p_inverse_clips_negative_predictions_and_avoids_double_inverse() -> None:
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from enzyme_x.prediction.models.pipelines import (
        build_pipeline,
        inverse_transform_predictions,
        predict_original_scale,
    )

    assert inverse_transform_predictions(np.array([-100.0]), "log1p")[0] == 0.0
    frame = pd.DataFrame({"x": [1.0, 2.0, 4.0]})
    pipeline = build_pipeline(
        "dummy_mean",
        numeric_cols=["x"],
        categorical_cols=[],
        target_transform="log1p",
    )
    pipeline.fit(frame, np.array([1.0, 2.0, 4.0]))
    wrapped = pipeline.predict(frame)
    original = predict_original_scale(pipeline, frame, target_transform="log1p")
    assert np.allclose(original, wrapped)


def test_concentration_registry_declares_fixed_molar_masses_and_defaults() -> None:
    tpa = get_target("tpa_release")
    mhet = get_target("mhet_release")
    mass_loss = get_target("pet_mass_loss")
    assert tpa is not None and mhet is not None and mass_loss is not None
    assert tpa.molar_mass_g_mol == 166.13
    assert mhet.molar_mass_g_mol == 194.18
    assert tpa.default_transformation == "log1p"
    assert mhet.default_transformation == "log1p"
    assert mass_loss.default_transformation == "identity"
    required_units = {
        "mg/L",
        "mg/mL",
        "ug/L",
        "ug/l",
        "ug/mL",
        "g/L",
        "g/mL",
        "g/ml",
        "umol/mL",
        "umol/ml",
        "µmol/mL",
        "µmol/ml",
        "nmol/mL",
        "nmol/ml",
        "mmol/mL",
        "mmol/ml",
    }
    assert required_units <= set(tpa.supported_units)
    assert required_units <= set(mhet.supported_units)
    assert "166.13" in tpa.eligibility_notes
    assert "194.18" in mhet.eligibility_notes


def test_auto_transform_uses_registry_default_then_first_permitted() -> None:
    tpa = get_target("tpa_release")
    assert tpa is not None
    assert resolve_target_transform(tpa, "auto") == "log1p"
    fallback = tpa.model_copy(
        update={
            "default_transformation": None,
            "permitted_transformations": ["log1p", "identity"],
        }
    )
    assert resolve_target_transform(fallback, "auto") == "log1p"
    assert resolve_target_transform(fallback, "identity") == "identity"
    assert resolve_target_transform(None, "auto") == "identity"


def test_rate_targets_are_derived_not_raw_endpoint_aliases() -> None:
    expected = {
        "tpa_release_rate": ("tpa_release", "mM/h"),
        "tpa_per_enzyme_rate": ("tpa_release", "mM/h per mg/mL"),
        "mhet_release_rate": ("mhet_release", "mM/h"),
        "pet_mass_loss_rate": ("pet_mass_loss", "%/h"),
    }
    for target_id, (base_id, canonical_unit) in expected.items():
        target = get_target(target_id)
        assert target is not None
        assert target.rate_of == base_id
        assert target.canonical_unit == canonical_unit
        assert target.rate_requires
        assert rate_derivation_formula(target) == RATE_DERIVATION_FORMULAS[target_id]
    mapped, _ = map_endpoint(
        "TPA_concentration", substrate_abbreviation="PET", material_category="polymer"
    )
    assert mapped is not None and mapped.id == "tpa_release"


def test_percent_fraction_bounds_are_retained() -> None:
    assert convert(
        0.25, "fraction", expected_dimension="percent"
    ).normalized_value == pytest.approx(25.0)
    assert not convert(1.5, "fraction", expected_dimension="percent").ok
    assert convert(150.0, "%", expected_dimension="percent").normalized_value == pytest.approx(
        150.0
    )
