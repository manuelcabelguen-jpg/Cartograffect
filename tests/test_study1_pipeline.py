#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Tests unitaires, d'hygiène lexicale et adversariaux du Lot 3 (Étude 1 / Stage 1 RR).

Structure compatible `compendium-ci.yml` :
  - Tests stdlib purs (TOUJOURS exécutés, même sous `pytest` minimal sans JAX/NumPyro) :
    parité 100 % `CANON86` / Voie B (`TaxonomyVoieB246.lean`), audit 0-mot-d'émotion
    des vignettes bilingues FR/EN, parité verbatim JSON <-> Markdown, alignement `v3.1.0`
    du protocole, profils MCMC `fast` vs `full`.
  - Tests statistiques et bayésiens hiérarchiques (exécutés dès que `numpy`/`pandas`/
    `scipy`/`jax`/`numpyro`/`arviz` sont installés, via `pytest.importorskip`).
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import re
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from protocols.study1_analysis_pipeline import (  # noqa: E402
    DEFAULT_TAXONOMY_LEAN_PATH,
    DEFAULT_VIGNETTES_PATH,
    MCMC_PROFILES,
    ROLLS_EXPECTED_MAP,
    ROLLS_ORIGINAL_EXPECTED_MAP,
    audit_vignette_text,
    audit_vignettes_file,
    build_table1b_design,
    compute_overall_verdict,
    get_mcmc_profile,
)

PROTOCOL_MD = REPO_ROOT / "protocols" / "STAGE1_REGISTERED_REPORT_STUDY1.md"
LEAN_PAIR_RE = re.compile(
    r'⟨(\d+),\s*⟨\(?(-?\d+)\)?,\s*(\d+)⟩,\s*⟨\(?(-?\d+)\)?,\s*(\d+)⟩,\s*"([^"]+)",\s*"([^"]+)",\s*\.(canon86|dyadR|dyadT),\s*"([^"]+)",\s*"([^"]+)"⟩'
)


def _antagonist_frac(x: Fraction, y: Fraction) -> tuple[Fraction, Fraction]:
    if x == 0 or y == 0 or abs(x) == abs(y):
        return -x, -y
    sx = 1 if x > 0 else -1
    sy = 1 if y > 0 else -1
    return -sx * abs(y), -sy * abs(x)


def _load_lean_lookup() -> tuple[dict[tuple[int, str], tuple[int, int]], dict[tuple[int, str], tuple[Fraction, Fraction, str, str]]]:
    text = DEFAULT_TAXONOMY_LEAN_PATH.read_text(encoding="utf-8")
    m_c = re.search(r"def centres : List.*?\[(.*?)\]", text, re.S)
    m_p = re.search(r"def pairsVoieB : List Pair := \[(.*?)\n\]", text, re.S)
    assert m_c and m_p
    centres = {
        (int(z), lab): (0, 0)
        for z, lab in re.findall(r'\((\d+),\s*"([^"]+)"\)', m_c.group(1))
    }
    kind_map = {"canon86": "CANON86", "dyadR": "DYAD_R", "dyadT": "DYAD_T"}
    poles: dict[tuple[int, str], tuple[Fraction, Fraction, str, str]] = {}
    for z, xn, xd, yn, yd, left, right, k, fam, _frac in LEAN_PAIR_RE.findall(m_p.group(1)):
        zi = int(z)
        lx, ly = Fraction(int(xn), int(xd)), Fraction(int(yn), int(yd))
        rx, ry = _antagonist_frac(lx, ly)
        poles[(zi, left)] = (lx, ly, kind_map[k], fam)
        poles[(zi, right)] = (rx, ry, kind_map[k], fam)
    return centres, poles


# =============================================================================
# 1. TESTS STDLIB PURS (COMPATIBLES CI MINIMALISTE `compendium-ci.yml`)
# =============================================================================

def test_table1b_design_aligned_with_taxonomy_voie_b_lean() -> None:
    centres, poles = _load_lean_lookup()
    items = build_table1b_design()
    assert len(items) == 110
    assert len({it.item_id for it in items}) == 110
    assert len({it.label_fr for it in items}) == 110

    forbidden_labels = {
        "Rage", "Excitation", "Alarme", "Délivrance", "Lâcher-prise", "Stoïcisme",
        "Endurance active", "Optimisme actif", "Appréhension diffuse", "Mépris froid",
        "Consentement lucide",
    }
    for it in items:
        assert it.label_fr not in forbidden_labels, f"Libellé obsolète détecté : {it.label_fr}"
        if it.lattice_kind == "CENTRE":
            assert (it.z_stratum, it.label_fr) in centres
            assert it.x_num == 0 and it.y_num == 0 and it.r1_theory == 0.0
        else:
            key = (it.z_stratum, it.label_fr)
            assert key in poles, f"Absent de TaxonomyVoieB246.lean : {key}"
            px, py, pkind, pfam = poles[key]
            assert Fraction(it.x_num, it.x_den) == px, it.label_fr
            assert Fraction(it.y_num, it.y_den) == py, it.label_fr
            assert it.lattice_kind == pkind, it.label_fr
            assert it.pair_code == pfam, it.label_fr
            expected_r1 = float(abs(px) + abs(py)) / float(2 * it.z_stratum - 2)
            assert abs(it.r1_theory - expected_r1) < 1e-5, it.label_fr
            assert abs(abs(it.ux_theory) + abs(it.uy_theory) - 1.0) < 1e-6

    # Arbitrage 2A : Calme (+1, -1, 2) sur périmètre r₁ = 1 (inclus en 1B/P1) avec A bas
    calme = next(it for it in items if it.label_fr == "Calme")
    assert (calme.z_stratum, calme.x_num, calme.y_num) == (2, 1, -1)
    assert calme.r1_theory == 1.0
    assert calme.radial_tier == "perimeter_r1_1"
    assert calme.a_theory <= 0.30

    # Arbitrage 1A : points emblématiques
    det = next(it for it in items if it.label_fr == "Détachement")
    assert (det.z_stratum, det.x_num, det.y_num, det.pair_code) == (5, -6, -2, "L2")
    crisp = next(it for it in items if it.label_fr == "Crispation")
    assert (crisp.z_stratum, crisp.lattice_kind, crisp.r1_theory) == (3, "DYAD_R", 0.5)
    ser = next(it for it in items if it.label_fr == "Sérénité")
    assert (ser.z_stratum, ser.lattice_kind, ser.r1_theory, ser.pair_code) == (4, "DYAD_T", 1.0, "L2")

    # 25 paires latérales uniques (aucune duplication)
    lat_pairs = {it.pair_group_id for it in items if it.pair_code.startswith("L")}
    assert len(lat_pairs) == 25

    # Découplage a_theory vs r1_theory et uy_theory (|r| < 0.35)
    def _corr(xs: list[float], ys: list[float]) -> float:
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** 0.5
        return num / den

    assert abs(_corr([i.r1_theory for i in items], [i.a_theory for i in items])) < 0.35
    assert abs(_corr([i.uy_theory for i in items], [i.a_theory for i in items])) < 0.35


def test_vignettes_zero_emotion_words_fr_en() -> None:
    report = audit_vignettes_file(DEFAULT_VIGNETTES_PATH, DEFAULT_TAXONOMY_LEAN_PATH)
    assert report["n_texts_checked"] == 36  # (8 Rolls + 4 P4b + 6 P5) * 2 langues
    assert report["violations"] == [], f"Mots d'émotion détectés : {report['violations']}"
    assert report["word_count_issues"] == [], f"Longueurs hors 45-85 mots : {report['word_count_issues']}"
    assert report["passed"] is True

    # Auto-test du détecteur (ne doit pas être vide sur des textes lexicalisés)
    assert audit_vignette_text("Il ressent une forte colère et de la peur.", "fr")
    assert audit_vignette_text("She felt sudden anger and disgust.", "en")

    vdata = json.loads(DEFAULT_VIGNETTES_PATH.read_text(encoding="utf-8"))
    assert vdata["V3_empirical_validation"] == 0
    assert vdata["spdx_license_identifier"] == "CC-BY-4.0"
    assert vdata["validation_status"] == "PENDING_AUTHOR_CLINICAL_VALIDATION_BEFORE_OSF_FREEZE"


def test_vignettes_verbatim_parity_with_protocol_md() -> None:
    vdata = json.loads(DEFAULT_VIGNETTES_PATH.read_text(encoding="utf-8"))
    md_text = PROTOCOL_MD.read_text(encoding="utf-8")
    for entry in vdata["rolls_2x2"]:
        assert entry["text_fr"] in md_text, f"FR manquant dans le protocole : {entry['id']}"
        assert entry["text_en"] in md_text, f"EN manquant dans le protocole : {entry['id']}"
    for entry in vdata["p4b_scenarios"]:
        assert entry["text_fr"] in md_text, f"FR manquant dans le protocole : {entry['id']}"
        assert entry["text_en"] in md_text, f"EN manquant dans le protocole : {entry['id']}"
    for pset in vdata["p5_mediation"]:
        for key in ("t1_anchor", "t2_p5a_Y_up", "t2_p5b_Y_down"):
            assert pset[key]["text_fr"] in md_text, f"FR manquant : {pset['set_id']}.{key}"
            assert pset[key]["text_en"] in md_text, f"EN manquant : {pset['set_id']}.{key}"


def test_protocol_md_v31_alignment_and_hygiene() -> None:
    md_text = PROTOCOL_MD.read_text(encoding="utf-8")
    low = md_text.lower()
    for required in (
        "v3.1.0", "162", "183", "rolls", "2005", "2014", "2025",
        "pad 3d", "htmt", "0,85", "procrustes", "tucker", "p4-b", "p5a", "p5b",
        "attente certaine", "sécurité épistémique", "croyance aveugle", "révision défensive",
        "cc-by-4.0", "agpl-3.0-or-later", "v3 = 0", "validation clinique",
        "arviz", "numpyro", "k̂", "psis-loo",
    ):
        assert required in low, f"Mention obligatoire manquante dans STAGE1_REGISTERED_REPORT_STUDY1.md : {required}"

    # Interdictions strictes
    assert "canal autonome" not in low
    assert "3 canaux" not in low
    assert not re.search(r"CC[- ]?BY[- ]?NC[- ]?SA", md_text, re.I)
    assert not re.search(r"C:\\Users|file:///c:/|dr" + r"cab", md_text, re.I)
    assert not re.search(r"Likert\s*`?1[–-]7|Likert\s*\[1,\s*7\]", md_text, re.I)


def test_mcmc_profiles_fast_vs_full() -> None:
    fast = get_mcmc_profile("fast")
    full = get_mcmc_profile("full")
    assert fast.num_chains == 2
    assert full.num_chains == 4
    assert full.num_warmup >= 1000 and full.num_samples >= 1000
    assert set(MCMC_PROFILES) == {"fast", "full"}
    assert ROLLS_EXPECTED_MAP["Pun+"] == "Dégoût"
    assert ROLLS_ORIGINAL_EXPECTED_MAP["Pun+"] == ("Peur",)


def test_overall_verdict_logic_zero_blind_spots() -> None:
    all_cor = {"1A": "CORROBORATED", "1B": "CORROBORATED", "1C": "CORROBORATED", "1D": "CORROBORATED", "1E": "CORROBORATED"}
    assert compute_overall_verdict(all_cor, invariance_passed=True, all_khat_lt_07=True) == "CORROBORATED"
    assert compute_overall_verdict(all_cor, invariance_passed=False, all_khat_lt_07=True) == "INCONCLUSIVE"
    assert compute_overall_verdict(all_cor, invariance_passed=True, all_khat_lt_07=False) == "INCONCLUSIVE"
    for key in ("1A", "1B", "1C", "1D", "1E"):
        bad = dict(all_cor)
        bad[key] = "REFUTED"
        assert compute_overall_verdict(bad, invariance_passed=True, all_khat_lt_07=True) == "REFUTED"


# =============================================================================
# 2. TESTS STATISTIQUES & BAYÉSIENS (EXÉCUTÉS SI PILE BAYÉSIENNE PRÉSENTE)
# =============================================================================

def _import_bayes_stack():
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("jax")
    pytest.importorskip("numpyro")
    pytest.importorskip("arviz")
    return np, pd


def test_vas_validation_and_zero_likert() -> None:
    np, pd = _import_bayes_stack()
    from protocols.study1_analysis_pipeline import validate_vas_ranges

    df_ok = pd.DataFrame({"rating_X": [-100.0, 0.0, 100.0], "rating_A": [0.0, 50.0, 100.0]})
    validate_vas_ranges(df_ok, ("rating_X",), ("rating_A",))
    with pytest.raises(ValueError):
        validate_vas_ranges(pd.DataFrame({"rating_X": [105.0]}), ("rating_X",), ())
    with pytest.raises(ValueError):
        validate_vas_ranges(pd.DataFrame({"rating_A": [-1.0]}), (), ("rating_A",))


def test_qc_four_filters_exact() -> None:
    np, pd = _import_bayes_stack()
    from protocols.study1_analysis_pipeline import apply_preregistered_qc

    # 10 participants de base (5 FR, 5 EN) avec durées ~1000s, puis 4 cas exclus distincts + 1 cas 10% NA conservé
    rows = []
    for i in range(10):
        pid = f"P{i}"
        coh = "FR" if i < 5 else "EN"
        att_fails = 2 if i == 1 else 0
        dur = 300.0 if i == 2 else 1000.0  # < 400s speeder
        for j in range(10):
            if i == 3 and j < 3:  # 30% missing > 20%
                rx = ry = ra = rv = np.nan
            elif i == 4 and j == 0:  # 10% missing <= 20% -> DOIT ÊTRE CONSERVÉ
                rx = np.nan
                ry = float(-50 + 10 * j)
                ra = float(10 * j)
                rv = float(-40 + 8 * j)
            elif i == 5:  # straight-lining VAS SD < 5.0
                rx = 10.0 + (1.0 if j % 2 else -1.0)
                ry = -5.0 + (1.0 if j % 2 else -1.0)
                ra = 50.0
                rv = 0.0
            else:
                rx = float(-80 + 18 * j)
                ry = float(75 - 16 * j)
                ra = float(5 + 9 * j)
                rv = float(-70 + 15 * j)
            rows.append({
                "participant_id": pid, "cohort": coh, "attention_fails": att_fails,
                "duration_sec": dur, "rating_X": rx, "rating_Y": ry, "rating_A": ra, "rating_V": rv,
            })
    df_1b = pd.DataFrame(rows)
    empty_r = pd.DataFrame(columns=["participant_id", "rating_X", "rating_Y", "rating_A", "rating_V"])
    c1b, _, _, _, qc = apply_preregistered_qc(df_1b, empty_r, empty_r, empty_r)
    assert qc["excluded_by_filter"]["attention_fails_ge_2"] == 1
    assert qc["excluded_by_filter"]["speeders_lt_40pct_cohort_median"] == 1
    assert qc["excluded_by_filter"]["missing_data_gt_20pct"] == 1
    assert qc["excluded_by_filter"]["straight_lining_vas_sd_lt_5"] == 1
    assert qc["n_participants_analysed"] == 6
    assert "P4" in set(c1b["participant_id"].unique())


def test_htmt_discriminant_validity_pass_and_fail() -> None:
    np, pd = _import_bayes_stack()
    from protocols.study1_analysis_pipeline import compute_htmt_discriminant_test

    rng = np.random.default_rng(7)
    n = 400
    pids = [f"S{i // 4}" for i in range(n)]
    lx = rng.normal(0, 1, size=n)
    lv_dist = 0.35 * lx + rng.normal(0, 0.94, size=n)
    lv_coll = 0.96 * lx + rng.normal(0, 0.28, size=n)

    def _mk(lv):
        return pd.DataFrame({
            "participant_id": pids,
            "rating_X1": np.clip(40 * (0.85 * lx + rng.normal(0, 0.25, n)), -100, 100),
            "rating_X2": np.clip(40 * (0.85 * lx + rng.normal(0, 0.25, n)), -100, 100),
            "rating_X3": np.clip(40 * (0.85 * lx + rng.normal(0, 0.25, n)), -100, 100),
            "rating_V1": np.clip(40 * (0.85 * lv + rng.normal(0, 0.25, n)), -100, 100),
            "rating_V2": np.clip(40 * (0.85 * lv + rng.normal(0, 0.25, n)), -100, 100),
            "rating_V3": np.clip(40 * (0.85 * lv + rng.normal(0, 0.25, n)), -100, 100),
        })

    r_pass = compute_htmt_discriminant_test(_mk(lv_dist), bootstrap_reps=200, seed=1)
    r_fail = compute_htmt_discriminant_test(_mk(lv_coll), bootstrap_reps=200, seed=1)
    assert r_pass["status"] == "CORROBORATED" and r_pass["htmt"] < 0.85
    assert r_fail["status"] == "REFUTED" and r_fail["htmt"] >= 0.85


def test_fr_en_invariance_tucker_procrustes() -> None:
    _import_bayes_stack()
    from protocols.study1_analysis_pipeline import compute_fr_en_invariance, simulate_pilot_dataset

    df_1b, _, _, _ = simulate_pilot_dataset(scenario="cartograffect_v3", n_participants=240, seed=99)
    inv = compute_fr_en_invariance(df_1b)
    assert inv["available"] is True
    assert inv["tucker_phi_overall"] >= 0.90
    assert inv["passed"] is True
    assert inv["procrustes_correlation_r"] >= 0.90


def test_verdict_blind_spots_adversarial() -> None:
    np, _pd = _import_bayes_stack()
    from protocols.study1_analysis_pipeline import (
        run_test_1a,
        run_test_1b,
        run_test_1c,
        run_test_1d,
        run_test_1e,
        simulate_pilot_dataset,
    )

    df_1b, df_rolls, df_p4b, df_p5 = simulate_pilot_dataset(
        scenario="cartograffect_v3", n_participants=160, seed=12345
    )

    # 1. Perturbation isolée 1A-iv (valence accommodation <= 0) -> REFUTED
    d1 = df_1b.copy()
    d1.loc[d1["semantic_group"] == "accommodative_low_control", "rating_V"] = -55.0
    r1 = run_test_1a(d1, MCMC_PROFILES["fast"], seed=11)
    assert r1["accommodation_vs_mastery_1A_iv"]["refuted"] is True
    assert r1["status"] == "REFUTED"

    # 2. Perturbation isolée 3A HTMT >= 0.85 (X1..3 == V1..3) -> REFUTED
    d2 = df_1b.copy()
    for k in ("1", "2", "3"):
        d2[f"rating_V{k}"] = d2[f"rating_X{k}"]
    r2 = run_test_1a(d2, MCMC_PROFILES["fast"], seed=12)
    assert r2["discriminant_validity_X_vs_V_HTMT_3A"]["refuted"] is True
    assert r2["status"] == "REFUTED"

    # 3. Perturbation isolée 1B (Corr(|X|, |Y|) >= 0 sur la frontière -> L_inf) -> REFUTED
    d3 = df_1b.copy()
    perim_mask = d3["radial_tier"] == "perimeter_r1_1"
    rng = np.random.default_rng(3)
    d3.loc[perim_mask, "rating_X"] = np.clip(rng.uniform(40, 95, perim_mask.sum()), -100, 100)
    d3.loc[perim_mask, "rating_Y"] = d3.loc[perim_mask, "rating_X"] + rng.normal(0, 4, perim_mask.sum())
    d3.loc[perim_mask, "rating_Y"] = np.clip(d3.loc[perim_mask, "rating_Y"], -100, 100)
    r3 = run_test_1b(d3, MCMC_PROFILES["fast"], seed=13)
    assert r3["corr_absX_absY_boundary_items"] >= 0.0
    assert r3["status"] == "REFUTED"

    # 4. Perturbation isolée 1C-i (1 seule cellule Rolls Pun+ -> Peur) -> REFUTED
    d4 = df_rolls.copy()
    d4.loc[d4["contingency"] == "Pun+", "chosen_prototype"] = "Peur"
    r4 = run_test_1c(df_1b, d4, MCMC_PROFILES["fast"], seed=14)
    assert r4["rolls_2x2_z2"]["cells"]["Pun+"]["top1_match"] is False
    assert r4["status"] == "REFUTED"

    # 5. Perturbation isolée 1D (P4-b V <= 0) -> REFUTED
    d5 = df_p4b.copy()
    d5.loc[d5["condition"] == "P4b_target", "rating_V"] = -45.0
    r5 = run_test_1d(d5, MCMC_PROFILES["fast"], seed=15)
    assert r5["status"] == "REFUTED"

    # 6. Perturbation isolée 1E (P5b -> Tristesse) -> P5b REFUTED & 1E REFUTED
    d6 = df_p5.copy()
    d6.loc[d6["condition"] == "P5b_Y_down", "chosen_prototype"] = "Tristesse"
    r6 = run_test_1e(d6, MCMC_PROFILES["fast"], seed=16)
    assert r6["P5a_Peur_Y_up_to_Colere"]["status"] == "CORROBORATED"
    assert r6["P5b_Peur_Y_down_to_Degout_vs_Tristesse"]["status"] == "REFUTED"
    assert r6["status"] == "REFUTED"


def test_double_dry_run_end_to_end_khat_lt_07() -> None:
    """Double dry-run poolé bout-en-bout (`N=480`) sous mondes CARTOGRAFFECT v3 et rival.

    La réplication complète FR/EN séparée à `N=660` s'exécute via
    `run_pilot_dry_run(n_participants=660)` / CLI `--dry-run --profile fast`.
    """
    _import_bayes_stack()
    from protocols.study1_analysis_pipeline import analyze_study1_tables, simulate_pilot_dataset

    df_1b_v3, df_r_v3, df_p4_v3, df_p5_v3 = simulate_pilot_dataset(
        scenario="cartograffect_v3", n_participants=480, seed=20261127
    )
    v3 = analyze_study1_tables(
        df_1b_v3, df_r_v3, df_p4_v3, df_p5_v3,
        run_label="pytest_double_dry_run_v3",
        profile="fast",
        run_cohort_replications=False,
    )
    df_1b_r, df_r_r, df_p4_r, df_p5_r = simulate_pilot_dataset(
        scenario="rival_world", n_participants=480, seed=20261128
    )
    riv = analyze_study1_tables(
        df_1b_r, df_r_r, df_p4_r, df_p5_r,
        run_label="pytest_double_dry_run_rival",
        profile="fast",
        run_cohort_replications=False,
    )
    assert v3["overall_study1_verdict"] == "CORROBORATED"
    assert riv["overall_study1_verdict"] == "REFUTED"
    for k in ("1A", "1B", "1C", "1D", "1E"):
        assert v3["pooled_analysis"]["statuses"][k] == "CORROBORATED", k
        assert riv["pooled_analysis"]["statuses"][k] == "REFUTED", k
    assert v3["all_khat_lt_07"] is True
    assert riv["all_khat_lt_07"] is True
    assert v3["fr_en_invariance"]["tucker_phi_overall"] >= 0.90
    assert v3["fr_en_invariance"]["passed"] is True
