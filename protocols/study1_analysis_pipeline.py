#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
study1_analysis_pipeline.py — Preregistered Confirmatory Analysis Pipeline
for Study 1 (CARTOGRAFFECT v3.1.0, Stage 1 Registered Report / OSF).

STATUT ÉPISTÉMIQUE STRICT (`V3 = 0` avant collecte humaine) :
    Ce script est le pipeline d'analyse confirmatoire destiné à être gelé sur OSF
    (https://osf.io/z89sg) AVANT toute collecte de données humaines et après
    validation clinique des vignettes bilingues (`protocols/study1_vignettes.json`).
    En mode `--dry-run`, il s'exécute exclusivement sur deux jeux pilotes simulés
    explicitement étiquetés `pilot_pipeline_dry_run` (`V3 = 0`) afin de vérifier :
      1. la corroboration sous processus générateur CARTOGRAFFECT v3.1.0 ;
      2. la RÉFUTATION EFFECTIVE sous processus générateur rival complet
         (Russell L2 p=2, anneau plat, couplage Y/A, X≡V HTMT >= 0.85,
         inversion centrale pure (-X,-Y), mapping Rolls original 2005/2014/2025,
         modèle additif P4-b et bifurcation P5b vers Tristesse/Impuissance).

Alignement normatif (`v3.1.0` / Arbitrages `1A–5A`) :
    - `1A` : 110 repères `Z = 2..5` alignés à 100 % sur `Cartograffect/TaxonomyVoieB246.lean`
      (`CANON86` + compagnons `DYAD_R` en Bloc A / `DYAD_T` en Bloc B + paire emblématique
      `Sérénité ↔ Angoisse` en `Z = 4 L2 3/4`).
    - `2A` : Distinction explicite entre engagement attentionnel radial
      `r₁ = (|X| + |Y|) / R(Z) ∈ [0, 1]` et mobilisation allostatique transversale `A`
      (`allostaticMobilization` A1 / `(M_t, L_t)` A2-β), découplée du rayon.
      `Calme (+1, −1, 2)` est classé sur le périmètre `r₁ = 1` (inclus dans Test 1B / P1)
      avec `A` bas.
    - `3A` : Test de validité discriminante `X` vs Valence `V` par `HTMT < 0,85`
      (multi-indicateurs VAS `X1–X3`, `V1–V3`).
    - Option A PAD 3D : comparaison explicite à la fois au PAD canonique indépendant
      `(V, A, D)` (curseur VAS Dominance dédié) et à l'ablation imbriquée `(V, A, Y)`.
    - Inférence bayésienne hiérarchique : NumPyro + JAX + ArviZ 1.3 (`arviz.loo` exact
      par marginalisation par participant Woodbury / Gauss-Hermite 11 points, `k̂ < 0,7`),
      Facteurs de Bayes JZS / Beta-Binomial / Bridge Sampling (zéro BIC naïf).
    - Invariance FR/EN sans pseudoréplication : réplication séparée FR et EN,
      congruence de Tucker `φ >= 0,90` et analyse de Procrustes orthogonale.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
import re
import time
import unicodedata
from typing import Any

# Détection non bloquante de la pile scientifique/bayésienne (compatibilité CI pytest seul).
try:
    import numpy as np
    import pandas as pd
    import scipy
    from scipy import integrate, spatial, special, stats

    HAS_SCIPY_STACK = True
except ImportError:  # pragma: no cover - déclenché uniquement en CI minimaliste
    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]
    scipy = None  # type: ignore[assignment]
    integrate = spatial = special = stats = None  # type: ignore[assignment]
    HAS_SCIPY_STACK = False

try:
    import arviz as az
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS

    HAS_BAYESIAN_STACK = HAS_SCIPY_STACK
except ImportError:  # pragma: no cover - déclenché uniquement en CI minimaliste
    az = jax = jnp = numpyro = dist = MCMC = NUTS = None  # type: ignore[assignment]
    HAS_BAYESIAN_STACK = False


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIGNETTES_PATH = REPO_ROOT / "protocols" / "study1_vignettes.json"
DEFAULT_TAXONOMY_LEAN_PATH = REPO_ROOT / "Cartograffect" / "TaxonomyVoieB246.lean"


# =============================================================================
# 1. CONSTANTES NORMATIVES & PROFILS MCMC (IMPORTABLES EN STDLIB PUR)
# =============================================================================

CANONICAL_Z2_PROTOTYPES: tuple[str, ...] = (
    "Désir",
    "Colère",
    "Dégoût",
    "Calme",
    "Joie",
    "Tristesse",
    "Courage",
    "Peur",
)

ROLLS_EXPECTED_MAP: dict[str, str] = {
    "Rew+": "Désir",
    "Rew-": "Colère",
    "Pun+": "Dégoût",
    "Pun-": "Calme",
}

# Mapping original de Rolls (2005, 2014, 2025) utilisé comme modèle rival explicite.
ROLLS_ORIGINAL_EXPECTED_MAP: dict[str, tuple[str, ...]] = {
    "Rew+": ("Joie", "Désir"),
    "Rew-": ("Colère", "Tristesse"),
    "Pun+": ("Peur",),
    "Pun-": ("Calme",),
}

ROLLS_EXPECTED_SIGNS: dict[str, tuple[int, int]] = {
    "Rew+": (+1, +1),
    "Rew-": (-1, +1),
    "Pun+": (-1, -1),
    "Pun-": (+1, -1),
}

# 9 classes directionnelles fonctionnelles pour Test 1A-iii (centre + 8 secteurs).
SECTOR_CLASS_NAMES: tuple[str, ...] = (
    "center",
    "axial_X_pos",
    "axial_X_neg",
    "axial_Y_pos",
    "axial_Y_neg",
    "Q1_pos_pos",
    "Q2_neg_pos",
    "Q3_neg_neg",
    "Q4_pos_neg",
)

# Échelles VAS natives (zéro Likert [1, 7]).
VAS_BIPOLAR_MIN = -100.0
VAS_BIPOLAR_MAX = +100.0
VAS_UNIPOLAR_MIN = 0.0
VAS_UNIPOLAR_MAX = 100.0
VAS_STRAIGHTLINE_SD_THRESHOLD = 5.0  # 2,5 % de l'étendue bipolaire 200 pts
QC_ATTENTION_FAIL_THRESHOLD = 2      # >= 2/4 échecs
QC_SPEEDER_MEDIAN_RATIO = 0.40       # < 40 % de la médiane de la cohorte
QC_MAX_MISSING_RATE = 0.20           # > 20 % de données manquantes


@dataclass(frozen=True)
class MCMCProfile:
    """Profil d'échantillonnage NUTS configurable (`fast` dry-run vs `full` empirique)."""

    name: str
    num_chains: int
    num_warmup: int
    num_samples: int
    max_tree_depth: int
    chain_method: str
    htmt_bootstrap_reps: int
    bridge_draws: int
    gh_nodes: int


MCMC_PROFILES: dict[str, MCMCProfile] = {
    "fast": MCMCProfile(
        name="fast",
        num_chains=2,
        num_warmup=150,
        num_samples=250,
        max_tree_depth=5,
        chain_method="vectorized",
        htmt_bootstrap_reps=300,
        bridge_draws=600,
        gh_nodes=3,
    ),
    "full": MCMCProfile(
        name="full",
        num_chains=4,
        num_warmup=1000,
        num_samples=1000,
        max_tree_depth=10,
        chain_method="vectorized",
        htmt_bootstrap_reps=2000,
        bridge_draws=4000,
        gh_nodes=11,
    ),
}


def get_mcmc_profile(profile: str | MCMCProfile) -> MCMCProfile:
    if isinstance(profile, MCMCProfile):
        return profile
    if profile not in MCMC_PROFILES:
        raise ValueError(f"Profil MCMC inconnu : {profile!r} (attendu : {tuple(MCMC_PROFILES)})")
    return MCMC_PROFILES[profile]


# =============================================================================
# 2. DÉFINITION NORMATIVE ALIGNÉE `CANON86` / VOIE B (`1A + 2A`, 110 REPÈRES Z=2..5)
# =============================================================================

@dataclass(frozen=True)
class Table1bLandmark:
    """Repère du Tableau 1b (`Z = 2..5`) aligné 100 % sur `TaxonomyVoieB246.lean`."""

    item_id: str
    pair_group_id: str      # identifiant unique de paire antagoniste (25 paires latérales uniques)
    pair_code: str          # A1, A2, D1, D2, L1, L2, L3, L4, CENTER
    pole_side: str          # first, second, center
    subsector_lean: str     # 17 FunctionalSubsector Lean 4
    z_stratum: int
    x_num: int
    x_den: int
    y_num: int
    y_den: int
    lattice_kind: str       # CENTRE, CANON86, DYAD_R, DYAD_T
    r1_theory: float        # engagement attentionnel radial (|x|+|y|)/R(Z) in {0.0, 0.5, 1.0}
    radial_tier: str        # center, interior_r1_half, perimeter_r1_1
    label_fr: str
    label_en: str
    semantic_group: str
    sector_class: str
    ux_theory: float        # direction unitaire L1 X : x / (|x|+|y|)
    uy_theory: float        # direction unitaire L1 Y : y / (|x|+|y|)
    a_theory: float         # mobilisation allostatique transversale A in (0, 1] (découplée de r1)

    @property
    def x_exact(self) -> float:
        return self.x_num / self.x_den

    @property
    def y_exact(self) -> float:
        return self.y_num / self.y_den


def _antagonist_frac(xn: int, xd: int, yn: int, yd: int) -> tuple[int, int, int, int]:
    """Involution exacte par morceaux `A(x, y)` miroir de `TaxonomyVoieB246.lean`."""
    if xn == 0 or yn == 0 or abs(xn) * yd == abs(yn) * xd:
        return (-xn, xd, -yn, yd)
    sx = 1 if xn > 0 else -1
    sy = 1 if yn > 0 else -1
    return (-sx * abs(yn), yd, -sy * abs(xn), xd)


def _classify_semantic_group(x: float, y: float) -> str:
    if x == 0.0 and y == 0.0:
        return "neutral_center"
    if x < 0.0 and y > 0.0:
        return "agentic_opposition"
    if (x < 0.0 and y < 0.0) or (x == 0.0 and y < 0.0):
        return "aversive_low_control"
    if x > 0.0 and y < 0.0:
        return "accommodative_low_control"
    if (x > 0.0 and y > 0.0) or (x == 0.0 and y > 0.0):
        return "positive_mastery"
    if x > 0.0 and y == 0.0:
        return "epistemic_axial_pos"
    return "epistemic_axial_neg"


def _classify_sector_9(x: float, y: float) -> str:
    if x == 0.0 and y == 0.0:
        return "center"
    if y == 0.0:
        return "axial_X_pos" if x > 0.0 else "axial_X_neg"
    if x == 0.0:
        return "axial_Y_pos" if y > 0.0 else "axial_Y_neg"
    if x > 0.0 and y > 0.0:
        return "Q1_pos_pos"
    if x < 0.0 and y > 0.0:
        return "Q2_neg_pos"
    if x < 0.0 and y < 0.0:
        return "Q3_neg_neg"
    return "Q4_pos_neg"


_SUBSECTOR_MAP: dict[tuple[str, str], str] = {
    ("A1", "first"): "axialExpectationPos",
    ("A1", "second"): "axialExpectationNeg",
    ("A2", "first"): "axialControlPos",
    ("A2", "second"): "axialControlNeg",
    ("D1", "first"): "diagonalSynergyPos",
    ("D1", "second"): "diagonalSynergyNeg",
    ("D2", "first"): "diagonalAgenticConfront",
    ("D2", "second"): "diagonalAccommodation",
    ("L1", "first"): "lateralEpistemicMastery",
    ("L1", "second"): "lateralAversiveDistress",
    ("L2", "first"): "lateralApproachSynergy",
    ("L2", "second"): "lateralEpistemicClosure",
    ("L3", "first"): "lateralAgenticConfront",
    ("L3", "second"): "lateralReceptiveAccomm",
    ("L4", "first"): "lateralActiveContest",
    ("L4", "second"): "lateralSecondaryAccomm",
    ("CENTER", "center"): "centralOperator",
}


def build_table1b_design() -> list[Table1bLandmark]:
    """Construit les 110 repères `Z = 2..5` alignés à 100 % sur `TaxonomyVoieB246.lean` + Tableau 1b.

    Composition exacte :
      - 4 centres (`Z = 2..5`) : `Anticipation`, `Émoi`, `Réserve`, `Recul` (`r₁ = 0`).
      - 8 prototypes canoniques `Z = 2` (`CANON86`, tous `r₁ = 1`, incluant `Calme (+1,-1,2)`
        sur le périmètre `r₁ = 1` avec `A = 0.25` bas).
      - 48 repères Bloc A `Z = 3..5` (`A1, A2, D1, D2`) : 24 `CANON86` (`r₁ = 1`) + 24 `DYAD_R` (`r₁ = 1/2`).
      - 48 repères Bloc B `Z = 3..5` (`L1..L4`, tous `r₁ = 1`) : 40 `CANON86` + 8 `DYAD_T` `1/2` (`Z = 3`).
      - 2 repères emblématiques `DYAD_T (3/4)` `Z = 4 L2` cités en note du Tableau 1b :
        `Sérénité (+3/4, +21/4, 4)` (`A = 0.24`) ↔ `Angoisse (-21/4, -3/4, 4)` (`A = 0.90`).
    Total : 4 + 8 + 48 + 48 + 2 = 110 repères (`25` paires latérales uniques `L1..L4`).
    """
    items: list[Table1bLandmark] = []

    # 4 centres opérateurs (Z = 2..5)
    for z, fr, en, a_val in (
        (2, "Anticipation", "Anticipation", 0.22),
        (3, "Émoi", "Stir", 0.34),
        (4, "Réserve", "Reserve", 0.26),
        (5, "Recul", "Stepping back", 0.20),
    ):
        items.append(
            Table1bLandmark(
                item_id=f"Z{z}_CENTER",
                pair_group_id=f"Z{z}_CENTER",
                pair_code="CENTER",
                pole_side="center",
                subsector_lean="centralOperator",
                z_stratum=z,
                x_num=0,
                x_den=1,
                y_num=0,
                y_den=1,
                lattice_kind="CENTRE",
                r1_theory=0.0,
                radial_tier="center",
                label_fr=fr,
                label_en=en,
                semantic_group="neutral_center",
                sector_class="center",
                ux_theory=0.0,
                uy_theory=0.0,
                a_theory=a_val,
            )
        )

    # Spécification exacte des 53 paires (106 pôles) depuis `TaxonomyVoieB246.lean` :
    # (pair_group_id, z, pair_code, lattice_kind, xn, xd, yn, yd, left_fr, left_en, a_left, right_fr, right_en, a_right)
    pair_specs: list[tuple[str, int, str, str, int, int, int, int, str, str, float, str, str, float]] = [
        # --- Z = 2 : Fondation canonique (4 paires = 8 pôles, tous r1 = 1) ---
        ("Z2_A1_c", 2, "A1", "CANON86", 2, 1, 0, 1, "Courage", "Courage", 0.72, "Peur", "Fear", 0.86),
        ("Z2_A2_c", 2, "A2", "CANON86", 0, 1, 2, 1, "Joie", "Joy", 0.62, "Tristesse", "Sadness", 0.60),
        ("Z2_D1_c", 2, "D1", "CANON86", 1, 1, 1, 1, "Désir", "Desire", 0.80, "Dégoût", "Disgust", 0.76),
        ("Z2_D2_c", 2, "D2", "CANON86", -1, 1, 1, 1, "Colère", "Anger", 0.88, "Calme", "Calm", 0.25),

        # --- Z = 3 : Bloc A (4 paires CANON86 r1=1 + 4 paires DYAD_R r1=1/2) ---
        ("Z3_A1_c", 3, "A1", "CANON86", 4, 1, 0, 1, "Curiosité", "Curiosity", 0.56, "Crainte", "Fear / Dread", 0.78),
        ("Z3_A1_r", 3, "A1", "DYAD_R", 2, 1, 0, 1, "Audace", "Boldness", 0.68, "Appréhension", "Apprehension", 0.58),
        ("Z3_A2_c", 3, "A2", "CANON86", 0, 1, 4, 1, "Enthousiasme", "Enthusiasm", 0.84, "Ennui", "Boredom", 0.22),
        ("Z3_A2_r", 3, "A2", "DYAD_R", 0, 1, 2, 1, "Plaisir", "Pleasure", 0.44, "Déplaisir", "Displeasure", 0.66),
        ("Z3_D1_c", 3, "D1", "CANON86", 2, 1, 2, 1, "Attrait", "Attraction", 0.66, "Répulsion", "Repulsion", 0.80),
        ("Z3_D1_r", 3, "D1", "DYAD_R", 1, 1, 1, 1, "Ardeur", "Ardor", 0.74, "Écœurement", "Loathing", 0.60),
        ("Z3_D2_c", 3, "D2", "CANON86", -2, 1, 2, 1, "Exaspération", "Exasperation", 0.82, "Détente", "Relaxation", 0.24),
        ("Z3_D2_r", 3, "D2", "DYAD_R", -1, 1, 1, 1, "Crispation", "Crispation / Tension", 0.66, "Relaxation", "Release", 0.26),

        # --- Z = 3 : Bloc B latérales (4 paires CANON86 + 4 paires DYAD_T 1/2, tous r1=1) ---
        ("Z3_L1_c", 3, "L1", "CANON86", 3, 1, 1, 1, "Gaieté", "Cheerfulness", 0.50, "Chagrin", "Grief / Sorrow", 0.66),
        ("Z3_L1_t", 3, "L1", "DYAD_T", 7, 2, 1, 2, "Liesse", "Jubilation / Glee", 0.84, "Détresse", "Distress", 0.86),
        ("Z3_L2_c", 3, "L2", "CANON86", 1, 1, 3, 1, "Euphorie", "Euphoria", 0.88, "Effroi", "Dread", 0.90),
        ("Z3_L2_t", 3, "L2", "DYAD_T", 3, 2, 5, 2, "Allégresse", "Elation", 0.72, "Panique", "Panic", 0.94),
        ("Z3_L3_c", 3, "L3", "CANON86", -1, 1, 3, 1, "Fureur", "Fury", 0.88, "Émerveillement", "Wonder", 0.52),
        ("Z3_L3_t", 3, "L3", "DYAD_T", -3, 2, 5, 2, "Irritation", "Irritation", 0.64, "Fascination", "Fascination", 0.52),
        ("Z3_L4_c", 3, "L4", "CANON86", -3, 1, 1, 1, "Agacement", "Annoyance", 0.58, "Soulagement", "Relief", 0.30),
        ("Z3_L4_t", 3, "L4", "DYAD_T", -5, 2, 3, 2, "Dépit", "Spite / Pique", 0.54, "Réconfort", "Comfort", 0.28),

        # --- Z = 4 : Bloc A (4 paires CANON86 r1=1 + 4 paires DYAD_R r1=1/2) ---
        ("Z4_A1_c", 4, "A1", "CANON86", 6, 1, 0, 1, "Assurance", "Assurance", 0.48, "Doute", "Doubt", 0.52),
        ("Z4_A1_r", 4, "A1", "DYAD_R", 3, 1, 0, 1, "Croyance", "Belief", 0.42, "Incertitude", "Uncertainty", 0.62),
        ("Z4_A2_c", 4, "A2", "CANON86", 0, 1, 6, 1, "Exaltation", "Exaltation", 0.72, "Langueur", "Languor", 0.36),
        ("Z4_A2_r", 4, "A2", "DYAD_R", 0, 1, 3, 1, "Félicité", "Bliss", 0.36, "Affliction", "Affliction", 0.76),
        ("Z4_D1_c", 4, "D1", "CANON86", 3, 1, 3, 1, "Estime", "Esteem", 0.38, "Aversion", "Aversion", 0.78),
        ("Z4_D1_r", 4, "D1", "DYAD_R", 3, 2, 3, 2, "Passion", "Passion", 0.76, "Répugnance", "Repugnance", 0.74),
        ("Z4_D2_c", 4, "D2", "CANON86", -3, 1, 3, 1, "Frustration", "Frustration", 0.78, "Acceptation", "Acceptance", 0.26),
        ("Z4_D2_r", 4, "D2", "DYAD_R", -3, 2, 3, 2, "Vexation", "Vexation", 0.64, "Légèreté", "Lightness", 0.34),

        # --- Z = 4 : Bloc B latérales (8 paires CANON86 + 1 paire DYAD_T 3/4 emblématique) ---
        ("Z4_L1_c1", 4, "L1", "CANON86", 4, 1, 2, 1, "Fierté", "Pride", 0.64, "Honte", "Shame", 0.76),
        ("Z4_L1_c2", 4, "L1", "CANON86", 5, 1, 1, 1, "Épanouissement", "Flourishing", 0.46, "Vide", "Emptiness", 0.34),
        ("Z4_L2_c1", 4, "L2", "CANON86", 1, 1, 5, 1, "Ferveur", "Fervor", 0.64, "Défiance", "Wariness", 0.72),
        ("Z4_L2_c2", 4, "L2", "CANON86", 2, 1, 4, 1, "Amour", "Love", 0.56, "Mépris", "Contempt", 0.62),
        ("Z4_L2_t3q", 4, "L2", "DYAD_T", 3, 4, 21, 4, "Sérénité", "Serenity", 0.24, "Angoisse", "Anguish", 0.90),
        ("Z4_L3_c1", 4, "L3", "CANON86", -1, 1, 5, 1, "Hostilité", "Hostility", 0.84, "Admiration", "Admiration", 0.48),
        ("Z4_L3_c2", 4, "L3", "CANON86", -2, 1, 4, 1, "Haine", "Hatred", 0.84, "Affection", "Affection", 0.40),
        ("Z4_L4_c1", 4, "L4", "CANON86", -4, 1, 2, 1, "Rancœur", "Rancor", 0.66, "Attendrissement", "Tenderness", 0.34),
        ("Z4_L4_c2", 4, "L4", "CANON86", -5, 1, 1, 1, "Indignation", "Indignation", 0.82, "Apaisement", "Appeasement / Soothing", 0.24),

        # --- Z = 5 : Bloc A (4 paires CANON86 r1=1 + 4 paires DYAD_R r1=1/2) ---
        ("Z5_A1_c", 5, "A1", "CANON86", 8, 1, 0, 1, "Confiance", "Trust / Confidence", 0.38, "Méfiance", "Distrust", 0.64),
        ("Z5_A1_r", 5, "A1", "DYAD_R", 4, 1, 0, 1, "Foi", "Faith", 0.46, "Suspicion", "Suspicion", 0.62),
        ("Z5_A2_c", 5, "A2", "CANON86", 0, 1, 8, 1, "Puissance", "Potency / Power", 0.62, "Impuissance", "Helplessness", 0.64),
        ("Z5_A2_r", 5, "A2", "DYAD_R", 0, 1, 4, 1, "Exubérance", "Exuberance", 0.68, "Mélancolie", "Melancholy", 0.52),
        ("Z5_D1_c", 5, "D1", "CANON86", 4, 1, 4, 1, "Intérêt", "Interest", 0.48, "Désintérêt", "Disinterest", 0.26),
        ("Z5_D1_r", 5, "D1", "DYAD_R", 2, 1, 2, 1, "Appétence", "Appetence", 0.54, "Désabusement", "Disillusionment", 0.42),
        ("Z5_D2_c", 5, "D2", "CANON86", -4, 1, 4, 1, "Insatisfaction", "Dissatisfaction", 0.60, "Satisfaction", "Satisfaction", 0.30),
        ("Z5_D2_r", 5, "D2", "DYAD_R", -2, 1, 2, 1, "Mécontentement", "Discontent", 0.58, "Contentement", "Contentment", 0.28),

        # --- Z = 5 : Bloc B latérales (8 paires CANON86, tous r1=1) ---
        ("Z5_L1_c1", 5, "L1", "CANON86", 6, 1, 2, 1, "Optimisme", "Optimism", 0.46, "Pessimisme", "Pessimism", 0.52),
        ("Z5_L1_c2", 5, "L1", "CANON86", 7, 1, 1, 1, "Espoir", "Hope", 0.48, "Désespoir", "Despair", 0.72),
        ("Z5_L2_c1", 5, "L2", "CANON86", 1, 1, 7, 1, "Paix", "Peace", 0.22, "Tourment", "Torment", 0.90),
        ("Z5_L2_c2", 5, "L2", "CANON86", 2, 1, 6, 1, "Attachement", "Attachment", 0.42, "Détachement", "Detachment", 0.38),
        ("Z5_L3_c1", 5, "L3", "CANON86", -1, 1, 7, 1, "Révolte", "Revolt", 0.88, "Respect", "Respect", 0.34),
        ("Z5_L3_c2", 5, "L3", "CANON86", -2, 1, 6, 1, "Détestation", "Loathing / Hatred", 0.76, "Adoration", "Adoration", 0.52),
        ("Z5_L4_c1", 5, "L4", "CANON86", -6, 1, 2, 1, "Aigreur", "Bitterness / Acrimony", 0.52, "Tranquillité", "Tranquility", 0.22),
        ("Z5_L4_c2", 5, "L4", "CANON86", -7, 1, 1, 1, "Impatience", "Impatience", 0.74, "Patience", "Patience", 0.26),
    ]

    for pgid, z, pcode, lkind, xn, xd, yn, yd, lfr, len_, al, rfr, ren, ar in pair_specs:
        axn, axd, ayn, ayd = _antagonist_frac(xn, xd, yn, yd)
        max_r = float(2 * z - 2)
        for side, cxn, cxd, cyn, cyd, fr, en, aval in (
            ("first", xn, xd, yn, yd, lfr, len_, al),
            ("second", axn, axd, ayn, ayd, rfr, ren, ar),
        ):
            xf = cxn / cxd
            yf = cyn / cyd
            l1 = abs(xf) + abs(yf)
            r1 = l1 / max_r
            tier = "perimeter_r1_1" if r1 >= 0.999 else "interior_r1_half"
            items.append(
                Table1bLandmark(
                    item_id=f"{pgid}_{side}",
                    pair_group_id=pgid,
                    pair_code=pcode,
                    pole_side=side,
                    subsector_lean=_SUBSECTOR_MAP[(pcode, side)],
                    z_stratum=z,
                    x_num=cxn,
                    x_den=cxd,
                    y_num=cyn,
                    y_den=cyd,
                    lattice_kind=lkind,
                    r1_theory=round(r1, 6),
                    radial_tier=tier,
                    label_fr=fr,
                    label_en=en,
                    semantic_group=_classify_semantic_group(xf, yf),
                    sector_class=_classify_sector_9(xf, yf),
                    ux_theory=xf / l1,
                    uy_theory=yf / l1,
                    a_theory=aval,
                )
            )
    return items


# =============================================================================
# 3. AUDIT 0-MOT-D'ÉMOTION DES VIGNETTES (STDLIB PUR — EXECUTÉ EN CI MINIMALE)
# =============================================================================

_FORBIDDEN_AFFECT_FR: frozenset[str] = frozenset({
    "alarme", "alerte", "emotion", "emotionnel", "emotionnelle", "sentiment", "affect", "affectif",
    "affective", "humeur", "heureux", "heureuse", "malheureux", "malheureuse", "triste", "fache",
    "fachee", "furieux", "furieuse", "enrage", "effraye", "apeure", "inquiet", "inquiete",
    "anxieux", "anxieuse", "angoisse", "stresse", "stressee", "degoute", "degoutant", "degoutante",
    "ecoeure", "ecoeurant", "ecoeurante", "repoussant", "repoussante", "calme", "serein", "sereine",
    "soulage", "soulagee", "detendu", "detendue", "apaise", "apaisee", "frustre", "frustree",
    "irrite", "irritee", "agace", "agacee", "exaspere", "exasperee", "choque", "choquee",
    "surpris", "surprise", "fier", "fiere", "honteux", "honteuse", "coupable", "impuissant",
    "impuissante", "desespere", "desesperee", "agreable", "desagreable", "plaisir", "deplaisir",
    "douloureux", "douleur", "souffrance", "souffrir", "aimer", "detester", "hair", "craindre",
    "redouter", "apprehender", "paniquer", "terrifier", "horrifier", "rejouir", "enchanter",
    "passionner", "ennuyer", "lasser", "epuiser", "resigner", "accepter", "nerveux", "nerveuse",
    "tendu", "tendue", "crispant", "crispante", "irritant", "irritante", "agacant", "agacante",
    "frustrant", "frustrante", "effrayant", "effrayante", "terrifiant", "terrifiante", "horrible",
    "terrible", "affreux", "affreuse", "odieux", "odieuse", "infect", "nauseabond", "nauseabonde",
    "repugnant", "repugnante", "confortable", "inconfortable", "rassurant", "rassurante",
    "apaisant", "apaisante", "reposant", "reposante", "satisfait", "satisfaite", "insatisfait",
    "insatisfaite", "mecontent", "mecontente", "content", "contente", "enthousiaste", "euphorique",
    "melancolique", "deprime", "deprimee", "abattu", "abattue", "accable", "accablee", "humilie",
    "humiliee", "jaloux", "jalouse", "envieux", "envieuse", "rancunier", "rancuniere", "hostile",
    "meprisant", "meprisante", "indigne", "indignee", "revolte", "revoltee", "brave", "courageux",
    "courageuse", "audacieux", "audacieuse", "mefiant", "mefiante", "confiant", "confiante",
    "patient", "patiente", "impatient", "impatiente", "optimiste", "pessimiste", "apathique",
    "lethargique", "genial", "merveilleux", "merveilleuse", "fascinant", "fascinante", "admirable",
    "adorable", "tendre", "affectueux", "affectueuse", "sympathique", "antipathique",
    "bienveillant", "malveillant", "genereux", "genereuse", "cruel", "cruelle", "aimable",
    "affable", "tranquille", "paisible", "serenite", "securite", "insecurite", "peur", "colere",
    "joie", "tristesse", "desir", "degout", "courage", "haine", "amour", "honte", "fierte",
    "espoir", "desespoir", "panique", "anxiete", "detresse", "chagrin", "effroi", "fureur",
    "rage", "ressentir", "ressenti", "eprouver", "eprouve", "subir", "reserve",
})

_FORBIDDEN_AFFECT_EN: frozenset[str] = frozenset({
    "emotion", "emotional", "emotionally", "feeling", "feel", "feels", "felt", "affect",
    "affective", "mood", "sentiment", "happy", "unhappy", "happiness", "sad", "sadness", "angry",
    "anger", "mad", "furious", "fury", "rage", "annoyed", "annoying", "annoyance", "irritated",
    "irritating", "irritation", "frustrated", "frustrating", "frustration", "scared", "afraid",
    "fear", "fearful", "fright", "frightened", "frightening", "terrified", "terrifying", "terror",
    "dread", "dreadful", "horror", "horrified", "horrifying", "panic", "panicked", "alarm",
    "alarmed", "alarming", "alert", "worried", "worry", "anxious", "anxiety", "anguish", "nervous",
    "stress", "stressed", "stressful", "tense", "tension", "upset", "distressed", "distress",
    "disgust", "disgusted", "disgusting", "repulsed", "repulsive", "repugnant", "loathing",
    "sickened", "sickening", "nauseous", "nausea", "gross", "vile", "foul", "rotting", "calm",
    "calmly", "peace", "peaceful", "serenity", "serene", "relaxed", "relaxing", "relaxation",
    "relief", "relieved", "comfort", "comfortable", "uncomfortable", "soothing", "soothed",
    "pleased", "pleasure", "displeasure", "pleasant", "unpleasant", "glad", "joy", "joyful",
    "cheerful", "elated", "euphoric", "excited", "exciting", "thrilled", "delighted", "proud",
    "pride", "ashamed", "shame", "guilty", "guilt", "humiliated", "regret", "remorse", "sorry",
    "grief", "sorrow", "helpless", "helplessness", "hopeful", "hope", "hopeless", "despair",
    "despairing", "bored", "boring", "boredom", "lonely", "gloomy", "melancholy", "miserable",
    "awful", "terrible", "horrendous", "hate", "hated", "hatred", "hateful", "love", "loved",
    "fond", "affection", "affectionate", "tender", "tenderness", "kind", "kindness", "cruel",
    "cruelty", "jealous", "jealousy", "envy", "envious", "bitter", "bitterness", "resent",
    "resentful", "resentment", "hostile", "hostility", "contempt", "scorn", "indignant",
    "indignation", "revolt", "revolting", "disdain", "aversion", "courage", "courageous", "brave",
    "bold", "boldness", "curious", "curiosity", "trust", "distrust", "suspicion", "suspicious",
    "doubt", "doubtful", "uncertain", "uncertainty", "confident", "confidence", "safe", "safety",
    "security", "insecurity", "insecure", "secure", "satisfied", "satisfaction", "dissatisfied",
    "dissatisfaction", "content", "contented", "contentment", "discontent", "grateful",
    "gratitude", "thankful", "admire", "admiration", "adore", "adoration", "respect", "sympathy",
    "empathy", "compassion", "patience", "patient", "impatient", "impatience", "optimism",
    "optimistic", "pessimism", "pessimistic", "apathy", "apathetic", "lethargic", "desire",
    "desired", "eager", "eagerness", "passion", "passionate", "pain", "painful", "suffering",
    "hurt", "ache", "enjoy", "enjoyable", "welcome", "reassuring", "shock", "shocked", "shocking",
    "surprise", "surprised", "surprising", "astonished", "wonder", "amazed", "fascinated",
    "interest", "interested", "interesting", "disinterest", "reserve", "reserved", "anticipation",
    "anticipate", "power", "powerless", "potent", "impotent", "faith", "belief", "believe",
    "accept", "acceptance", "openness", "closure", "emptiness", "empty", "lack", "rest", "resting",
    "release", "released", "tranquil", "tranquility", "harmonious", "harmony", "spite", "pique",
    "suffer", "dismay", "misery", "agony", "torment", "agitation", "agitated", "uneasy", "unease",
})


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn"
    )


def load_voie_b_labels(lean_path: Path = DEFAULT_TAXONOMY_LEAN_PATH) -> set[str]:
    """Extrait les 246 libellés français normalisés (sans accents) depuis `TaxonomyVoieB246.lean`."""
    lean_text = lean_path.read_text(encoding="utf-8")
    m_c = re.search(r"def centres : List.*?\[(.*?)\]", lean_text, re.S)
    m_p = re.search(r"def pairsVoieB : List Pair := \[(.*?)\n\]", lean_text, re.S)
    if not m_c or not m_p:
        raise ValueError(f"Impossible de parser centres/pairsVoieB dans {lean_path}")
    labels: set[str] = set()
    for lab in re.findall(r'"([^"]+)"', m_c.group(1)):
        labels.add(_strip_accents(lab.lower()))
    for left, right in re.findall(r'"([^"]+)",\s*"([^"]+)",\s*\.(?:canon86|dyadR|dyadT)', m_p.group(1)):
        labels.add(_strip_accents(left.lower()))
        labels.add(_strip_accents(right.lower()))
    return labels


def audit_vignette_text(
    text: str,
    lang: str,
    voie_b_labels: set[str] | None = None,
) -> list[str]:
    """Retourne la liste triée des mots d'émotion / labels Voie B détectés (doit être vide)."""
    forbidden = set(_FORBIDDEN_AFFECT_FR if lang == "fr" else _FORBIDDEN_AFFECT_EN)
    if lang == "fr":
        if voie_b_labels is None and DEFAULT_TAXONOMY_LEAN_PATH.is_file():
            voie_b_labels = load_voie_b_labels(DEFAULT_TAXONOMY_LEAN_PATH)
        if voie_b_labels:
            forbidden |= voie_b_labels
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", text.lower())
    hits = sorted({tok for tok in tokens if _strip_accents(tok) in forbidden or tok in forbidden})
    return hits


def audit_vignettes_file(
    vignettes_path: Path = DEFAULT_VIGNETTES_PATH,
    lean_path: Path = DEFAULT_TAXONOMY_LEAN_PATH,
) -> dict[str, Any]:
    """Audite l'intégralité de `protocols/study1_vignettes.json` (0 mot d'émotion, 45–85 mots)."""
    data = json.loads(vignettes_path.read_text(encoding="utf-8"))
    voie_b = load_voie_b_labels(lean_path)
    violations: list[dict[str, Any]] = []
    word_count_issues: list[dict[str, Any]] = []
    checked = 0

    def _check(vid: str, lang: str, txt: str) -> None:
        nonlocal checked
        checked += 1
        hits = audit_vignette_text(txt, lang, voie_b)
        if hits:
            violations.append({"id": vid, "lang": lang, "hits": hits})
        wc = len(txt.split())
        if not (45 <= wc <= 85):
            word_count_issues.append({"id": vid, "lang": lang, "word_count": wc})

    for entry in data["rolls_2x2"]:
        for lang in ("fr", "en"):
            _check(entry["id"], lang, entry[f"text_{lang}"])
    for entry in data["p4b_scenarios"]:
        for lang in ("fr", "en"):
            _check(entry["id"], lang, entry[f"text_{lang}"])
    for pset in data["p5_mediation"]:
        for key in ("t1_anchor", "t2_p5a_Y_up", "t2_p5b_Y_down"):
            for lang in ("fr", "en"):
                _check(f"{pset['set_id']}.{key}", lang, pset[key][f"text_{lang}"])

    return {
        "n_texts_checked": checked,
        "n_violations": len(violations),
        "violations": violations,
        "word_count_issues": word_count_issues,
        "passed": len(violations) == 0 and len(word_count_issues) == 0,
    }


# =============================================================================
# 4. VALIDATION VAS, QC 4 FILTRES, HTMT & INVARIANCE FR/EN
# =============================================================================

def _require_scipy() -> None:
    if not HAS_SCIPY_STACK:
        raise RuntimeError("numpy/pandas/scipy requis pour cette opération.")


def _require_bayesian() -> None:
    if not HAS_BAYESIAN_STACK:
        raise RuntimeError("jax/numpyro/arviz requis pour l'inférence bayésienne hiérarchique.")


def validate_vas_ranges(
    df: Any,
    bipolar_cols: tuple[str, ...],
    unipolar_cols: tuple[str, ...],
    *,
    table_name: str = "table",
) -> None:
    """Vérifie strictement les bornes VAS natives [-100, +100] et [0, 100] (zéro Likert 1-7)."""
    _require_scipy()
    for col in bipolar_cols:
        if col not in df.columns:
            continue
        vals = df[col].dropna().to_numpy(dtype=np.float64)
        if len(vals) > 0 and (np.any(vals < VAS_BIPOLAR_MIN - 1e-9) or np.any(vals > VAS_BIPOLAR_MAX + 1e-9)):
            raise ValueError(
                f"{table_name}.{col} hors plage VAS bipolaire [{VAS_BIPOLAR_MIN}, {VAS_BIPOLAR_MAX}]"
            )
    for col in unipolar_cols:
        if col not in df.columns:
            continue
        vals = df[col].dropna().to_numpy(dtype=np.float64)
        if len(vals) > 0 and (np.any(vals < VAS_UNIPOLAR_MIN - 1e-9) or np.any(vals > VAS_UNIPOLAR_MAX + 1e-9)):
            raise ValueError(
                f"{table_name}.{col} hors plage VAS unipolaire [{VAS_UNIPOLAR_MIN}, {VAS_UNIPOLAR_MAX}]"
            )


def apply_preregistered_qc(
    df_1b: Any,
    df_rolls: Any,
    df_p4b: Any,
    df_p5: Any,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Applique les 4 filtres QC pré-enregistrés en aveugle avant toute analyse d'hypothèse.

    1. Attention checks : exclusion si >= 2/4 échecs (`attention_fails >= 2`).
    2. Speeders : exclusion si `duration_sec < 0.40 * médiane_cohorte` (FR et EN séparément).
    3. Données manquantes : exclusion si taux de NA > 20 % sur les variables VAS assignées.
       (Les participants <= 20 % sont conservés et analysés sur leurs observations présentes.)
    4. Straight-lining VAS : exclusion si `SD(rating_X) < 5.0` ET `SD(rating_Y) < 5.0` sur [-100, +100].
    """
    _require_scipy()
    validate_vas_ranges(
        df_1b,
        ("rating_X", "rating_Y", "rating_V", "rating_D", "rating_X1", "rating_X2", "rating_X3", "rating_V1", "rating_V2", "rating_V3"),
        ("rating_A",),
        table_name="df_1b",
    )
    validate_vas_ranges(df_rolls, ("rating_X", "rating_Y", "rating_V", "rating_D"), ("rating_A",), table_name="df_rolls")
    validate_vas_ranges(df_p4b, ("rating_X", "rating_Y", "rating_V", "rating_D"), ("rating_A",), table_name="df_p4b")
    validate_vas_ranges(df_p5, ("rating_X", "rating_Y", "rating_V", "rating_D"), ("rating_A",), table_name="df_p5")

    meta_cols = ["participant_id", "cohort"]
    if "attention_fails" in df_1b.columns:
        meta_cols.append("attention_fails")
    if "duration_sec" in df_1b.columns:
        meta_cols.append("duration_sec")
    pmap = df_1b[meta_cols].drop_duplicates(subset=["participant_id"]).copy()
    raw_ids = set(pmap["participant_id"].tolist())

    # Filtre 1 : Attention checks (>= 2/4 échecs)
    if "attention_fails" in pmap.columns:
        excl_att = set(pmap.loc[pmap["attention_fails"] >= QC_ATTENTION_FAIL_THRESHOLD, "participant_id"])
    elif "attention_pass" in df_1b.columns:
        att_s = df_1b.groupby("participant_id")["attention_pass"].min()
        excl_att = set(att_s.index[att_s == 0])
    else:
        excl_att = set()

    # Filtre 2 : Speeders (< 40 % médiane par cohorte)
    cohort_medians: dict[str, float] = {}
    excl_speed: set[str] = set()
    if "duration_sec" in pmap.columns:
        for coh, grp in pmap.groupby("cohort"):
            med = float(grp["duration_sec"].median())
            cohort_medians[str(coh)] = round(med, 2)
            thr = QC_SPEEDER_MEDIAN_RATIO * med
            excl_speed |= set(grp.loc[grp["duration_sec"] < thr, "participant_id"])

    # Filtre 3 : Données manquantes (> 20 % sur les 4 VAS principales assignées)
    vas_core = ["rating_X", "rating_Y", "rating_A", "rating_V"]
    na_counts: dict[str, int] = {pid: 0 for pid in raw_ids}
    tot_counts: dict[str, int] = {pid: 0 for pid in raw_ids}
    for tbl in (df_1b, df_rolls, df_p4b, df_p5):
        present_cols = [c for c in vas_core if c in tbl.columns]
        if not present_cols or len(tbl) == 0:
            continue
        is_na_row = tbl[present_cols].isna().sum(axis=1)
        g_na = is_na_row.groupby(tbl["participant_id"]).sum()
        g_tot = tbl.groupby("participant_id").size() * len(present_cols)
        for pid, val in g_na.items():
            if pid in na_counts:
                na_counts[pid] += int(val)
        for pid, val in g_tot.items():
            if pid in tot_counts:
                tot_counts[pid] += int(val)
    missing_rates = {
        pid: (na_counts[pid] / max(1, tot_counts[pid])) for pid in raw_ids
    }
    excl_missing = {pid for pid, rate in missing_rates.items() if rate > QC_MAX_MISSING_RATE}

    # Filtre 4 : Straight-lining calibré sur VAS [-100, +100] (SD_X < 5.0 ET SD_Y < 5.0)
    stds = df_1b.groupby("participant_id")[["rating_X", "rating_Y"]].std(ddof=1).fillna(0.0)
    excl_straight = set(
        stds.index[
            (stds["rating_X"] < VAS_STRAIGHTLINE_SD_THRESHOLD)
            & (stds["rating_Y"] < VAS_STRAIGHTLINE_SD_THRESHOLD)
        ]
    )

    all_excl = excl_att | excl_speed | excl_missing | excl_straight
    keep_ids = raw_ids - all_excl

    clean_1b = df_1b[df_1b["participant_id"].isin(keep_ids)].copy()
    clean_rolls = df_rolls[df_rolls["participant_id"].isin(keep_ids)].copy()
    clean_p4b = df_p4b[df_p4b["participant_id"].isin(keep_ids)].copy()
    clean_p5 = df_p5[df_p5["participant_id"].isin(keep_ids)].copy()

    cohort_counts = (
        clean_1b[["participant_id", "cohort"]]
        .drop_duplicates()["cohort"]
        .value_counts()
        .to_dict()
    )
    retained_miss = [missing_rates[pid] for pid in keep_ids]

    qc_summary = {
        "n_participants_raw": len(raw_ids),
        "n_participants_excluded_total": len(all_excl),
        "n_participants_analysed": len(keep_ids),
        "excluded_by_filter": {
            "attention_fails_ge_2": len(excl_att),
            "speeders_lt_40pct_cohort_median": len(excl_speed),
            "missing_data_gt_20pct": len(excl_missing),
            "straight_lining_vas_sd_lt_5": len(excl_straight),
        },
        "cohort_median_duration_sec": cohort_medians,
        "retained_mean_missing_rate": round(float(np.mean(retained_miss)) if retained_miss else 0.0, 4),
        "retained_max_missing_rate": round(float(np.max(retained_miss)) if retained_miss else 0.0, 4),
        "cohorts": {str(k): int(v) for k, v in sorted(cohort_counts.items())},
        "n_observations_table1b": int(len(clean_1b)),
        "n_observations_rolls_z2": int(len(clean_rolls)),
        "n_observations_p4b": int(len(clean_p4b)),
        "n_observations_p5": int(len(clean_p5)),
    }
    return clean_1b, clean_rolls, clean_p4b, clean_p5, qc_summary


def compute_htmt_from_matrix(
    x_mat: Any,
    v_mat: Any,
) -> dict[str, float]:
    """Calcule HTMT (Henseler et al., 2015) et HTMT2 (Roemer et al., 2021) sur X1..X3 vs V1..V3."""
    _require_scipy()
    mat = np.hstack([x_mat, v_mat])
    valid = ~np.any(np.isnan(mat), axis=1)
    mat = mat[valid]
    kx = x_mat.shape[1]
    kv = v_mat.shape[1]
    if mat.shape[0] < 10 or kx < 2 or kv < 2:
        return {"htmt": float("nan"), "htmt2": float("nan"), "n_rows": float(mat.shape[0])}

    corr = np.corrcoef(mat, rowvar=False)
    hetero = np.abs(corr[:kx, kx:])
    mono_x = np.abs(corr[:kx, :kx][np.triu_indices(kx, k=1)])
    mono_v = np.abs(corr[kx:, kx:][np.triu_indices(kv, k=1)])

    num = float(np.mean(hetero))
    denom_x = float(np.mean(mono_x))
    denom_v = float(np.mean(mono_v))
    htmt = num / math.sqrt(max(1e-12, denom_x * denom_v))

    # HTMT2 (moyenne géométrique des corrélations signées positives/absolues)
    eps = 1e-8
    g_hetero = float(np.exp(np.mean(np.log(np.clip(hetero, eps, None)))))
    g_mx = float(np.exp(np.mean(np.log(np.clip(mono_x, eps, None)))))
    g_mv = float(np.exp(np.mean(np.log(np.clip(mono_v, eps, None)))))
    htmt2 = g_hetero / math.sqrt(max(1e-12, g_mx * g_mv))
    return {"htmt": htmt, "htmt2": htmt2, "n_rows": float(mat.shape[0])}


def compute_htmt_discriminant_test(
    df_1b: Any,
    *,
    bootstrap_reps: int = 400,
    seed: int = 301,
) -> dict[str, Any]:
    """Arbitrage 3A : validité discriminante `X` vs `V` via `HTMT < 0,85` (cluster-bootstrap participant)."""
    _require_scipy()
    x_cols = ["rating_X1", "rating_X2", "rating_X3"]
    v_cols = ["rating_V1", "rating_V2", "rating_V3"]
    if not all(c in df_1b.columns for c in x_cols + v_cols):
        return {"status": "MISSING_INDICATORS", "htmt": None, "refuted": False, "corroborated": False}

    sub = df_1b.dropna(subset=x_cols + v_cols).copy()
    if len(sub) < 30:
        return {"status": "INSUFFICIENT_DATA", "htmt": None, "refuted": False, "corroborated": False}

    point = compute_htmt_from_matrix(sub[x_cols].to_numpy(float), sub[v_cols].to_numpy(float))
    pids = sub["participant_id"].unique()
    # Indexation rapide par participant pour cluster-bootstrap fidèle
    pid_rows = [np.flatnonzero(sub["participant_id"].to_numpy() == p) for p in pids]
    x_all = sub[x_cols].to_numpy(dtype=np.float64)
    v_all = sub[v_cols].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(bootstrap_reps, dtype=np.float64)
    boot2_vals = np.empty(bootstrap_reps, dtype=np.float64)
    n_p = len(pid_rows)
    for b in range(bootstrap_reps):
        chosen = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([pid_rows[c] for c in chosen])
        est = compute_htmt_from_matrix(x_all[idx], v_all[idx])
        boot_vals[b] = est["htmt"]
        boot2_vals[b] = est["htmt2"]

    ci_lo, ci_hi = float(np.nanpercentile(boot_vals, 2.5)), float(np.nanpercentile(boot_vals, 97.5))
    ci2_lo, ci2_hi = float(np.nanpercentile(boot2_vals, 2.5)), float(np.nanpercentile(boot2_vals, 97.5))
    htmt_val = float(point["htmt"])
    refuted = bool(htmt_val >= 0.85)
    corroborated = bool(htmt_val < 0.85 and ci_hi < 0.85)
    return {
        "status": "REFUTED" if refuted else ("CORROBORATED" if corroborated else "INCONCLUSIVE"),
        "n_rows": int(point["n_rows"]),
        "n_participants": int(n_p),
        "bootstrap_reps": int(bootstrap_reps),
        "htmt": round(htmt_val, 4),
        "htmt_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "htmt2": round(float(point["htmt2"]), 4),
        "htmt2_ci95": [round(ci2_lo, 4), round(ci2_hi, 4)],
        "threshold": 0.85,
        "refuted": refuted,
        "corroborated": corroborated,
    }


def tucker_congruence(a: Any, b: Any) -> float:
    """Coefficient de congruence de Tucker φ = (a·b) / (||a|| ||b||)."""
    _require_scipy()
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_fr_en_invariance(df_1b: Any) -> dict[str, Any]:
    """Invariance structurale FR vs EN : congruence de Tucker φ >= 0,90 & Procrustes orthogonal."""
    _require_scipy()
    cohorts = set(df_1b["cohort"].unique())
    if not {"FR", "EN"}.issubset(cohorts):
        return {"available": False, "passed": False, "reason": "missing_fr_or_en_cohort"}

    cols = ["x", "y", "a", "v"]
    df = df_1b.copy()
    df["x"] = df["rating_X"] / 100.0
    df["y"] = df["rating_Y"] / 100.0
    df["a"] = df["rating_A"] / 100.0
    df["v"] = df["rating_V"] / 100.0
    if "rating_D" in df.columns and df["rating_D"].notna().any():
        df["d"] = df["rating_D"] / 100.0
        cols.append("d")

    c_fr = df[df["cohort"] == "FR"].groupby("item_id")[cols].mean()
    c_en = df[df["cohort"] == "EN"].groupby("item_id")[cols].mean()
    shared = sorted(set(c_fr.index) & set(c_en.index))
    m_fr = c_fr.loc[shared].to_numpy(dtype=np.float64)
    m_en = c_en.loc[shared].to_numpy(dtype=np.float64)

    phi_by_axis = {
        col.upper(): round(tucker_congruence(m_fr[:, j], m_en[:, j]), 4)
        for j, col in enumerate(cols)
    }
    phi_overall = tucker_congruence(m_fr.ravel(), m_en.ravel())

    # Procrustes orthogonal sur les centroïdes (X, Y, A) (invariant aux rotations/échelles)
    m1_std, m2_std, disparity = spatial.procrustes(m_fr[:, :3], m_en[:, :3])
    r_proc = float(math.sqrt(max(0.0, 1.0 - float(disparity))))
    item_dists = np.linalg.norm(m1_std - m2_std, axis=1)
    top_div_idx = np.argsort(item_dists)[::-1][:5]
    top_div_items = [
        {"item_id": shared[int(i)], "procrustes_distance": round(float(item_dists[int(i)]), 4)}
        for i in top_div_idx
    ]
    passed = bool(phi_overall >= 0.90 and all(phi_by_axis[k] >= 0.90 for k in ("X", "Y", "A", "V")))
    return {
        "available": True,
        "n_shared_items": len(shared),
        "tucker_phi_by_axis": phi_by_axis,
        "tucker_phi_overall": round(float(phi_overall), 4),
        "threshold_phi": 0.90,
        "procrustes_disparity_m2": round(float(disparity), 6),
        "procrustes_correlation_r": round(r_proc, 4),
        "top_divergent_items": top_div_items,
        "passed": passed,
    }


# =============================================================================
# 5. UTILITAIRES BAYÉSIENS (JZS, BETA-BINOMIAL, WOODBURY, GH11, ARVIZ LOO, BRIDGE)
# =============================================================================

def jzs_paired_bf10(t_stat: float, n: int, r_scale: float = math.sqrt(0.5)) -> float:
    """Facteur de Bayes JZS exact (Rouder et al., 2009) pour test t (df = n - 1)."""
    _require_scipy()
    df = max(1, n - 1)
    t2 = float(t_stat) ** 2
    log_num_0 = -0.5 * (df + 1.0) * math.log1p(t2 / df)

    def integrand(log_g: float) -> float:
        g = math.exp(log_g)
        ng = n * g
        log_term = (
            -0.5 * math.log1p(ng)
            - 0.5 * (df + 1.0) * math.log1p(t2 / ((1.0 + ng) * df))
            - 0.5 * math.log(2.0 * math.pi)
            - 1.5 * log_g
            + math.log(r_scale)
            - (r_scale * r_scale) / (2.0 * g)
            + log_g
        )
        return math.exp(max(-700.0, min(700.0, log_term - log_num_0)))

    val, _ = integrate.quad(integrand, -25.0, 25.0, limit=120)
    return float(max(1e-300, val))


def beta_binomial_directional_bf10(k_target: int, k_rival: int) -> float:
    """BF10 exact (H1: p ~ Uniform(0,1) vs H0: p = 0.5) orienté vers k_target > k_rival."""
    _require_scipy()
    n_pair = k_target + k_rival
    if n_pair == 0:
        return 1.0
    log_ev_h0 = n_pair * math.log(0.5)
    log_ev_h1 = float(special.betaln(k_target + 1, k_rival + 1))
    bf_two = math.exp(max(-500.0, min(500.0, log_ev_h1 - log_ev_h0)))
    return float(bf_two if k_target > k_rival else 1.0 / max(1.0, bf_two))


def _paired_summary(diff_vals: Any, *, direction: str = "positive") -> dict[str, Any]:
    n = int(len(diff_vals))
    mean_d = float(np.mean(diff_vals))
    sd_d = float(np.std(diff_vals, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(max(1, n))
    dz = mean_d / sd_d if sd_d > 1e-12 else 0.0
    t_val = mean_d / se_d if se_d > 1e-12 else 0.0
    ci_lo = mean_d - 1.96 * se_d
    ci_hi = mean_d + 1.96 * se_d
    bf_raw = jzs_paired_bf10(t_val, n)
    aligned = mean_d > 0.0 if direction == "positive" else mean_d < 0.0
    bf10 = bf_raw if aligned else 1.0 / max(1.0, bf_raw)
    bf01 = 1.0 / max(1e-300, bf10)
    return {
        "n_participants": n,
        "mean": mean_d,
        "sd": sd_d,
        "ci95": [ci_lo, ci_hi],
        "dz": dz,
        "t": t_val,
        "bf10": bf10,
        "bf01": bf01,
    }


def _woodbury_ll_per_participant_jax(
    resid: Any,
    s_idx: Any,
    k_counts: Any,
    n_subjects: int,
    tau_s: Any,
    sig: Any,
) -> Any:
    """Log-vraisemblance marginale exacte par participant via Woodbury (déséquilibré).

    u_s ~ Normal(0, tau_s^2), eps_n ~ Normal(0, sig^2).
    """
    sig2 = jnp.square(sig)
    tau2 = jnp.square(tau_s)
    s1 = jax.ops.segment_sum(resid, s_idx, num_segments=n_subjects)
    s2 = jax.ops.segment_sum(jnp.square(resid), s_idx, num_segments=n_subjects)
    denom = sig2 + k_counts * tau2
    return (
        -0.5 * k_counts * jnp.log(2.0 * jnp.pi)
        - 0.5 * (k_counts - 1.0) * jnp.log(sig2)
        - 0.5 * jnp.log(denom)
        - 0.5 / sig2 * (s2 - (tau2 / denom) * jnp.square(s1))
    )


def _gh_nodes_weights(n_nodes: int = 11) -> tuple[Any, Any]:
    """Quadrature de Gauss-Hermite à `n_nodes` points normalisée pour Z ~ Normal(0, 1)."""
    nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
    z_nodes = jnp.asarray(math.sqrt(2.0) * nodes, dtype=jnp.float32)
    log_w = jnp.asarray(np.log(weights / math.sqrt(math.pi)), dtype=jnp.float32)
    return z_nodes, log_w


def _gh11_nodes_weights() -> tuple[Any, Any]:
    """Alias 11 points pour compatibilité."""
    return _gh_nodes_weights(11)


def _compute_waic_from_cd_s(ll_cd_s: Any) -> float:
    """WAIC secondaire depuis (chains, draws, S) (ArviZ 1.3.0 a retiré `az.waic`)."""
    flat = ll_cd_s.reshape(-1, ll_cd_s.shape[-1])
    S_draws = flat.shape[0]
    m = np.max(flat, axis=0, keepdims=True)
    lppd_i = m.squeeze(0) + np.log(np.mean(np.exp(flat - m), axis=0))
    p_waic_i = np.var(flat, axis=0, ddof=1 if S_draws > 1 else 0)
    return float(-2.0 * np.sum(lppd_i - p_waic_i))


def _arviz_loo_from_samples(samples: dict[str, Any], ll_cd_s: Any) -> tuple[dict[str, Any], Any]:
    """Exécute `arviz.loo(idata, pointwise=True)` et extrait `elpd`, `se`, `p`, `max_khat`."""
    _require_bayesian()
    ll_np = np.asarray(ll_cd_s, dtype=np.float64)
    idata = az.from_dict(
        {
            "posterior": {k: np.asarray(v, dtype=np.float64) for k, v in samples.items()},
            "log_likelihood": {"obs": ll_np},
        }
    )
    loo_res = az.loo(idata, pointwise=True)
    khat_vals = np.asarray(loo_res.pareto_k.values, dtype=np.float64)
    max_khat = float(np.max(khat_vals))
    n_gt_07 = int(np.sum(khat_vals >= 0.7))
    summary = {
        "elpd_loo": round(float(loo_res.elpd), 3),
        "elpd_loo_se": round(float(loo_res.se), 3),
        "p_loo": round(float(loo_res.p), 3),
        "waic_secondary": round(_compute_waic_from_cd_s(ll_np), 3),
        "n_participants_loo": int(ll_np.shape[-1]),
        "max_pareto_k": round(max_khat, 4),
        "n_pareto_k_ge_07": n_gt_07,
        "khat_ok": bool(max_khat < 0.7),
    }
    return summary, loo_res


def _compare_loo_pair(loo_a: Any, loo_b: Any) -> dict[str, Any]:
    """Comparaison appariée exacte par participant : diff = sum(elpd_i_A - elpd_i_B)."""
    elpd_a = np.asarray(loo_a.elpd_i.values, dtype=np.float64)
    elpd_b = np.asarray(loo_b.elpd_i.values, dtype=np.float64)
    diff_i = elpd_a - elpd_b
    n = len(diff_i)
    diff = float(np.sum(diff_i))
    se = float(math.sqrt(n) * np.std(diff_i, ddof=1)) if n > 1 else 0.0
    z_ratio = diff / se if se > 1e-12 else 0.0
    return {
        "delta_elpd": round(diff, 3),
        "delta_elpd_se": round(se, 3),
        "z_ratio": round(z_ratio, 3),
    }


def _az_compare_table(named_loos: dict[str, Any]) -> dict[str, Any]:
    """Résumé compact de `arviz.compare` (stacking weights & ranking)."""
    _require_bayesian()
    try:
        df_cmp = az.compare(named_loos, method="stacking")
        out: dict[str, Any] = {}
        for name, row in df_cmp.iterrows():
            out[str(name)] = {
                "rank": int(row["rank"]) if "rank" in row else 0,
                "elpd": round(float(row["elpd"]), 3),
                "elpd_diff": round(float(row["elpd_diff"]), 3),
                "dse": round(float(row["dse"]), 3),
                "weight": round(float(row["weight"]), 4),
            }
        return out
    except Exception:
        return {}


# Caches globaux de compilation XLA (évite la recompilation NumPyro MCMC.run à chaque appel).
_JIT_NUTS_CACHE: dict[tuple[Any, ...], Any] = {}
_JIT_EVAL_CACHE: dict[tuple[Any, ...], Any] = {}


def _pad_bucket(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    return ((n + 1023) // 1024) * 1024


def _get_jit_nuts_runner(
    key: tuple[Any, ...],
    model_fn: Any,
    num_chains: int,
    num_warmup: int,
    num_samples: int,
    max_tree_depth: int,
    *,
    init_strategy: Any = None,
) -> Any:
    """Compile et met en cache un runner NUTS `@jax.jit` (zéro recompilation inter-appels)."""
    _require_bayesian()
    full_key = (key, num_chains, num_warmup, num_samples, max_tree_depth, init_strategy is not None)
    if full_key in _JIT_NUTS_CACHE:
        return _JIT_NUTS_CACHE[full_key]

    from numpyro.infer.hmc import hmc
    from numpyro.infer.util import initialize_model

    total_steps = num_warmup + num_samples

    @jax.jit
    def _run(rng_key: Any, *model_args: Any) -> Any:
        kw: dict[str, Any] = {"model_args": model_args, "dynamic_args": True}
        if init_strategy is not None:
            kw["init_strategy"] = init_strategy
        init_params, potential_fn_gen, postprocess_fn, _ = initialize_model(
            rng_key, model_fn, **kw
        )
        init_kernel, sample_kernel = hmc(potential_fn_gen=potential_fn_gen, algo="NUTS")

        def _one_chain(chain_key: Any, ip: Any) -> Any:
            state = init_kernel(
                ip,
                num_warmup=num_warmup,
                max_tree_depth=max_tree_depth,
                model_args=model_args,
                rng_key=chain_key,
            )

            def _step(st: Any, _: Any) -> Any:
                st = sample_kernel(st, model_args=model_args)
                return st, st.z

            _, zs = jax.lax.scan(_step, state, None, length=total_steps)
            z_post = jax.tree.map(lambda a: a[num_warmup:], zs)
            return jax.vmap(lambda z: postprocess_fn(*model_args)(z))(z_post)

        keys = jax.random.split(rng_key, num_chains)

        def _jitter_init(ck: Any) -> Any:
            return jax.tree.map(
                lambda a: a + 0.02 * jax.random.normal(ck, a.shape, dtype=a.dtype),
                init_params.z,
            )

        init_batch = jax.vmap(_jitter_init)(keys)
        return jax.vmap(_one_chain)(keys, init_batch)

    _JIT_NUTS_CACHE[full_key] = _run
    return _run


def _woodbury_suff_jax(
    n0: Any,
    s10: Any,
    s20: Any,
    n1: Any,
    s11: Any,
    s21: Any,
    mu0: Any,
    mu1: Any,
    tau: Any,
    sig: Any,
    g_mask: Any,
) -> Any:
    """Log-vraisemblance marginale gaussienne Woodbury exacte depuis statistiques suffisantes."""
    k = n0 + n1
    r1 = (s10 - n0 * mu0) + (s11 - n1 * mu1)
    r2 = (s20 - 2.0 * mu0 * s10 + n0 * jnp.square(mu0)) + (
        s21 - 2.0 * mu1 * s11 + n1 * jnp.square(mu1)
    )
    sig2 = jnp.square(sig)
    tau2 = jnp.square(tau)
    denom = sig2 + k * tau2
    ll = (
        -0.5 * k * jnp.log(2.0 * jnp.pi)
        - 0.5 * (k - 1.0) * jnp.log(sig2)
        - 0.5 * jnp.log(denom)
        - 0.5 / sig2 * (r2 - (tau2 / denom) * jnp.square(r1))
    )
    return jnp.where(g_mask, ll, 0.0)


def _woodbury_masked_jax(
    resid: Any,
    mask: Any,
    g_idx: Any,
    k_counts: Any,
    g_mask: Any,
    n_pad: int,
    tau: Any,
    sig: Any,
) -> Any:
    """Log-vraisemblance marginale gaussienne Woodbury exacte masquée (tableaux paddés)."""
    sig2 = jnp.square(sig)
    tau2 = jnp.square(tau)
    rm = resid * mask
    s1 = jax.ops.segment_sum(rm, g_idx, num_segments=n_pad)
    s2 = jax.ops.segment_sum(jnp.square(rm), g_idx, num_segments=n_pad)
    denom = sig2 + k_counts * tau2
    ll = (
        -0.5 * k_counts * jnp.log(2.0 * jnp.pi)
        - 0.5 * (k_counts - 1.0) * jnp.log(sig2)
        - 0.5 * jnp.log(denom)
        - 0.5 / sig2 * (s2 - (tau2 / denom) * jnp.square(s1))
    )
    return jnp.where(g_mask, ll, 0.0)


def _log_gamma_jacobian(log_t: Any, alpha: float, beta: float) -> Any:
    """Log-prior de log(t) pour t ~ Gamma(alpha, rate=beta) (incluant jacobien +log t)."""
    return (
        alpha * jnp.log(beta)
        - jax.scipy.special.gammaln(alpha)
        + alpha * log_t
        - beta * jnp.exp(log_t)
    )


def _cat_q1_loglik_by_subject(
    X_pad: Any,
    y_pad: Any,
    s_pad: Any,
    mask_pad: Any,
    subj_mask: Any,
    b_full: Any,
    W_full: Any,
) -> Any:
    """Log-vraisemblance multinomiale groupée par participant (Q=1, mode rapide 1A-iii)."""
    s_pad_n = int(subj_mask.shape[0])
    obs_arange = jnp.arange(X_pad.shape[0], dtype=jnp.int32)
    logits = b_full[None, :] + X_pad @ W_full
    ll_n = (logits[obs_arange, y_pad] - jax.scipy.special.logsumexp(logits, axis=-1)) * mask_pad
    ll_s = jax.ops.segment_sum(ll_n, s_pad, num_segments=s_pad_n, indices_are_sorted=True)
    return jnp.where(subj_mask, ll_s, 0.0)


def _model_cat_q1(
    X_pad: Any,
    y_pad: Any,
    s_pad: Any,
    mask_pad: Any,
    subj_mask: Any,
    th_map: Any,
    L_pre: Any,
    pr_sd: Any,
) -> None:
    n_feat = int(X_pad.shape[1])
    n_bw = int(th_map.shape[0])
    cm1 = n_bw // (1 + n_feat)
    u_bw = numpyro.sample("u_bw", dist.Normal(0.0, 1.0).expand([n_bw]))
    th = th_map + L_pre @ u_bw
    B = th.reshape(1 + n_feat, cm1)
    b = numpyro.deterministic("b", B[0])
    W = numpyro.deterministic("W", B[1:])
    log_prior = jnp.sum(dist.Normal(0.0, pr_sd).log_prob(th))
    log_base = jnp.sum(dist.Normal(0.0, 1.0).log_prob(u_bw))
    b_full = jnp.concatenate([b, jnp.zeros(1)])
    W_full = jnp.concatenate([W, jnp.zeros((n_feat, 1))], axis=1)
    ll_s = _cat_q1_loglik_by_subject(X_pad, y_pad, s_pad, mask_pad, subj_mask, b_full, W_full)
    numpyro.factor("obs_q1", jnp.sum(ll_s) + log_prior - log_base)


def _cat_gh_loglik_by_subject(
    X_pad: Any,
    y_pad: Any,
    s_pad: Any,
    mask_pad: Any,
    subj_mask: Any,
    b_full: Any,
    W_full: Any,
    tau_s: Any,
    z_nodes: Any,
    log_w_gh: Any,
) -> Any:
    s_pad_n = int(subj_mask.shape[0])
    obs_arange = jnp.arange(X_pad.shape[0], dtype=jnp.int32)
    eta = X_pad @ W_full  # (N_pad, C)
    eta_obs = eta[obs_arange, y_pad]
    b_obs = b_full[y_pad]
    sens = jnp.exp(tau_s * z_nodes)

    def _one_q(sc: Any) -> Any:
        logits = b_full[None, :] + sc * eta
        ll_n = (b_obs + sc * eta_obs - jax.scipy.special.logsumexp(logits, axis=-1)) * mask_pad
        return jax.ops.segment_sum(ll_n, s_pad, num_segments=s_pad_n, indices_are_sorted=True)

    ll_qs = jax.vmap(_one_q)(sens)
    ll_s = jax.scipy.special.logsumexp(ll_qs + log_w_gh[:, None], axis=0)
    return jnp.where(subj_mask, ll_s, 0.0)


def _tpl_gh_loglik_by_subject(
    M_pad: Any,
    y_pad: Any,
    s_pad: Any,
    mask_pad: Any,
    subj_mask: Any,
    b_full: Any,
    beta: Any,
    tau_s: Any,
    z_nodes: Any,
    log_w_gh: Any,
) -> Any:
    s_pad_n = int(subj_mask.shape[0])
    obs_arange = jnp.arange(M_pad.shape[0], dtype=jnp.int32)
    m_obs = M_pad[obs_arange, y_pad]
    b_obs = b_full[y_pad]
    eff_beta = beta * jnp.exp(tau_s * z_nodes)

    def _one_q(bt: Any) -> Any:
        logits = b_full[None, :] + bt * M_pad
        ll_n = (b_obs + bt * m_obs - jax.scipy.special.logsumexp(logits, axis=-1)) * mask_pad
        return jax.ops.segment_sum(ll_n, s_pad, num_segments=s_pad_n, indices_are_sorted=True)

    ll_qs = jax.vmap(_one_q)(eff_beta)
    ll_s = jax.scipy.special.logsumexp(ll_qs + log_w_gh[:, None], axis=0)
    return jnp.where(subj_mask, ll_s, 0.0)


# Modèles NumPyro de niveau module (formes paddées statiques => cache XLA unique).
def _model_cat_gh(
    X_pad: Any,
    y_pad: Any,
    s_pad: Any,
    mask_pad: Any,
    subj_mask: Any,
    th_map: Any,
    L_pre: Any,
    pr_sd: Any,
    z_nodes: Any,
    log_w_gh: Any,
) -> None:
    n_feat = int(X_pad.shape[1])
    n_bw = int(th_map.shape[0])
    cm1 = n_bw // (1 + n_feat)
    u_bw = numpyro.sample("u_bw", dist.Normal(0.0, 1.0).expand([n_bw]))
    th = th_map + L_pre @ u_bw
    B = th.reshape(1 + n_feat, cm1)
    b = numpyro.deterministic("b", B[0])
    W = numpyro.deterministic("W", B[1:])
    tau_s = numpyro.sample("tau_s", dist.HalfNormal(0.35))
    log_prior = jnp.sum(dist.Normal(0.0, pr_sd).log_prob(th))
    log_base = jnp.sum(dist.Normal(0.0, 1.0).log_prob(u_bw))
    b_full = jnp.concatenate([b, jnp.zeros(1)])
    W_full = jnp.concatenate([W, jnp.zeros((n_feat, 1))], axis=1)
    ll_s = _cat_gh_loglik_by_subject(
        X_pad, y_pad, s_pad, mask_pad, subj_mask, b_full, W_full, tau_s, z_nodes, log_w_gh
    )
    numpyro.factor("obs_gh", jnp.sum(ll_s) + log_prior - log_base)


def _model_tpl_gh(
    M_pad: Any,
    y_pad: Any,
    s_pad: Any,
    mask_pad: Any,
    subj_mask: Any,
    z_nodes: Any,
    log_w_gh: Any,
) -> None:
    cm1 = int(M_pad.shape[1]) - 1
    b = numpyro.sample("b", dist.Normal(0.0, 1.0).expand([cm1]))
    beta = numpyro.sample("beta", dist.Normal(0.0, 2.5))
    tau_s = numpyro.sample("tau_s", dist.HalfNormal(0.4))
    b_full = jnp.concatenate([b, jnp.zeros(1)])
    ll_s = _tpl_gh_loglik_by_subject(
        M_pad, y_pad, s_pad, mask_pad, subj_mask, b_full, beta, tau_s, z_nodes, log_w_gh
    )
    numpyro.factor("obs_tpl_gh", jnp.sum(ll_s))


def _model_1a_r1(
    n0: Any,
    s10: Any,
    s20: Any,
    is_perim: Any,
    use_tier_f: Any,
    g_mask: Any,
) -> None:
    b0 = numpyro.sample("b0", dist.Normal(0.6, 0.3))
    b1 = numpyro.sample("b1", dist.Normal(0.0, 0.4))
    tau_i = numpyro.sample("tau_i", dist.Gamma(2.0, 25.0))
    sig = numpyro.sample("sig", dist.HalfNormal(0.35))
    mu = b0 + use_tier_f * b1 * is_perim
    z0 = jnp.zeros_like(n0)
    ll = _woodbury_suff_jax(n0, s10, s20, z0, z0, z0, mu, mu, tau_i, sig, g_mask)
    numpyro.factor("obs_r1", jnp.sum(ll))


def _model_1b_lp(
    n0: Any,
    s10: Any,
    s20: Any,
    n1: Any,
    s11: Any,
    s21: Any,
    ac: Any,
    as_: Any,
    use_coh_f: Any,
    g_mask: Any,
) -> None:
    log_p = numpyro.sample(
        "log_p",
        dist.TruncatedNormal(math.log(math.sqrt(2.0)), 0.45, low=math.log(0.55), high=math.log(3.20)),
    )
    p = numpyro.deterministic("p", jnp.exp(log_p))
    R = numpyro.sample("R", dist.Normal(0.85, 0.35))
    b_coh = numpyro.sample("b_coh", dist.Normal(0.0, 0.15))
    tau_i = numpyro.sample("tau_i", dist.Gamma(2.0, 25.0))
    sig = numpyro.sample("sig", dist.HalfNormal(0.35))
    ig = 1.0 / jnp.power(jnp.power(ac + 1e-9, p) + jnp.power(as_ + 1e-9, p), 1.0 / p)
    ll = _woodbury_suff_jax(n0, s10, s20, n1, s11, s21, R * ig, (R + use_coh_f * b_coh) * ig, tau_i, sig, g_mask)
    numpyro.factor("obs_lp", jnp.sum(ll))


def _model_1b_fixed(
    n0: Any,
    s10: Any,
    s20: Any,
    n1: Any,
    s11: Any,
    s21: Any,
    ig: Any,
    use_coh_f: Any,
    g_mask: Any,
) -> None:
    R = numpyro.sample("R", dist.Normal(0.85, 0.35))
    b_coh = numpyro.sample("b_coh", dist.Normal(0.0, 0.15))
    tau_i = numpyro.sample("tau_i", dist.Gamma(2.0, 25.0))
    sig = numpyro.sample("sig", dist.HalfNormal(0.35))
    ll = _woodbury_suff_jax(n0, s10, s20, n1, s11, s21, R * ig, (R + use_coh_f * b_coh) * ig, tau_i, sig, g_mask)
    numpyro.factor("obs_fp", jnp.sum(ll))


def _model_1b_free(
    n0: Any,
    s10: Any,
    s20: Any,
    n1: Any,
    s11: Any,
    s21: Any,
    sin2t: Any,
    use_coh_f: Any,
    g_mask: Any,
) -> None:
    b0 = numpyro.sample("b0", dist.Normal(0.85, 0.35))
    b1 = numpyro.sample("b1", dist.HalfNormal(0.35))
    b_coh = numpyro.sample("b_coh", dist.Normal(0.0, 0.15))
    tau_i = numpyro.sample("tau_i", dist.Gamma(2.0, 25.0))
    sig = numpyro.sample("sig", dist.HalfNormal(0.35))
    mu0 = b0 + b1 * sin2t
    mu1 = mu0 + use_coh_f * b_coh
    ll = _woodbury_suff_jax(n0, s10, s20, n1, s11, s21, mu0, mu1, tau_i, sig, g_mask)
    numpyro.factor("obs_free", jnp.sum(ll))


def _model_1c_swap(k_s: Any, s1_s: Any, s2_s: Any, g_mask: Any) -> None:
    tau_s = numpyro.sample("tau_s", dist.Gamma(2.0, 25.0))
    sig = numpyro.sample("sig", dist.HalfNormal(0.35))
    z0 = jnp.zeros_like(k_s)
    ll = _woodbury_suff_jax(k_s, s1_s, s2_s, z0, z0, z0, z0, z0, tau_s, sig, g_mask)
    numpyro.factor("obs_sw", jnp.sum(ll))


def _model_1d_lex(
    x_pad: Any,
    y_pad: Any,
    v_pad: Any,
    mask_pad: Any,
    s_pad: Any,
    sc_pad: Any,
    k_pad: Any,
    s_mask: Any,
    n_sc_pad: Any,
) -> None:
    s_pad_n = int(s_mask.shape[0])
    sc_n = int(n_sc_pad.shape[0])
    b0 = numpyro.sample("b0", dist.Normal(0.0, 0.3))
    b_sign = numpyro.sample("b_sign", dist.HalfNormal(0.6))
    b_x = numpyro.sample("b_x", dist.HalfNormal(0.6))
    b_y0 = numpyro.sample("b_y0", dist.Normal(0.0, 0.4))
    k_sharp = numpyro.sample("k_sharp", dist.LogNormal(math.log(6.0), 0.20))
    tau_s = numpyro.sample("tau_s", dist.HalfNormal(0.2))
    tau_sc = numpyro.sample("tau_sc", dist.HalfNormal(0.2))
    sig = numpyro.sample("sig", dist.HalfNormal(0.35))
    zsc = numpyro.sample("zsc", dist.Normal(0.0, 1.0).expand([sc_n]))
    gate = jnp.square(1.0 / jnp.cosh(jnp.clip(k_sharp * x_pad, -10.0, 10.0)))
    mu = b0 + b_sign * jnp.tanh(k_sharp * x_pad) + b_x * x_pad + b_y0 * gate * y_pad + tau_sc * zsc[sc_pad]
    ll_s = _woodbury_masked_jax(v_pad - mu, mask_pad, s_pad, k_pad, s_mask, s_pad_n, tau_s, sig)
    numpyro.factor("obs_lex", jnp.sum(ll_s))


def _model_1d_add(
    x_pad: Any,
    y_pad: Any,
    v_pad: Any,
    mask_pad: Any,
    s_pad: Any,
    sc_pad: Any,
    k_pad: Any,
    s_mask: Any,
    n_sc_pad: Any,
) -> None:
    s_pad_n = int(s_mask.shape[0])
    sc_n = int(n_sc_pad.shape[0])
    b0 = numpyro.sample("b0", dist.Normal(0.0, 0.3))
    b_x = numpyro.sample("b_x", dist.HalfNormal(0.8))
    b_y = numpyro.sample("b_y", dist.HalfNormal(0.8))
    tau_s = numpyro.sample("tau_s", dist.HalfNormal(0.2))
    tau_sc = numpyro.sample("tau_sc", dist.HalfNormal(0.2))
    sig = numpyro.sample("sig", dist.HalfNormal(0.35))
    zsc = numpyro.sample("zsc", dist.Normal(0.0, 1.0).expand([sc_n]))
    mu = b0 + b_x * x_pad + b_y * y_pad + tau_sc * zsc[sc_pad]
    ll_s = _woodbury_masked_jax(v_pad - mu, mask_pad, s_pad, k_pad, s_mask, s_pad_n, tau_s, sig)
    numpyro.factor("obs_add", jnp.sum(ll_s))


def _run_nuts(
    model_fn: Any,
    profile: MCMCProfile,
    seed: int,
    *,
    init_strategy: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Lance NumPyro NUTS selon le profil configuré (`fast` ou `full`)."""
    _require_bayesian()
    kernel_kw: dict[str, Any] = {"max_tree_depth": profile.max_tree_depth}
    if init_strategy is not None:
        kernel_kw["init_strategy"] = init_strategy
    kernel = NUTS(model_fn, **kernel_kw)
    mcmc = MCMC(
        kernel,
        num_warmup=profile.num_warmup,
        num_samples=profile.num_samples,
        num_chains=profile.num_chains,
        chain_method=profile.chain_method,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed), **kwargs)
    return mcmc.get_samples(group_by_chain=True)


def bridge_sampling_log_ml(
    theta_samples: Any,
    log_post_fn: Any,
    *,
    n_prop: int = 800,
    seed: int = 707,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> float:
    """Bridge sampling (Meng & Wong, 1996) en espace non contraint pour log P(D|M).

    Utilise une proposition gaussienne régularisée sur la moitié des échantillons
    postérieurs (split anti-surajustement, Gronau et al. 2017) : covariance pleine
    sur les paramètres globaux (premières colonnes) et diagonale si dimension élevée.
    """
    _require_scipy()
    draws = np.asarray(theta_samples, dtype=np.float64)
    n_tot, d = draws.shape
    half = n_tot // 2
    d_fit = draws[:half]
    d_eval = draws[half:]

    mu = np.mean(d_fit, axis=0)
    if d <= 12:
        cov = np.cov(d_fit, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        cov = cov + 1e-6 * np.eye(d)
        L = np.linalg.cholesky(cov)
        log_det = 2.0 * float(np.sum(np.log(np.diag(L))))

        def _log_g(x: Any) -> Any:
            z = np.linalg.solve(L, (x - mu).T)
            return -0.5 * (d * math.log(2.0 * math.pi) + log_det + np.sum(z * z, axis=0))

        rng = np.random.default_rng(seed)
        g_draws = mu[None, :] + rng.standard_normal((n_prop, d)) @ L.T
    else:
        # Covariance pleine sur les hyperparamètres + diagonale sur les effets aléatoires
        sd = np.maximum(np.std(d_fit, axis=0, ddof=1), 1e-4)
        log_det = 2.0 * float(np.sum(np.log(sd)))

        def _log_g(x: Any) -> Any:
            z = (x - mu[None, :]) / sd[None, :]
            return -0.5 * (d * math.log(2.0 * math.pi) + log_det + np.sum(z * z, axis=1))

        rng = np.random.default_rng(seed)
        g_draws = mu[None, :] + rng.standard_normal((n_prop, d)) * sd[None, :]

    lp_post = np.asarray(log_post_fn(d_eval), dtype=np.float64)
    lg_post = _log_g(d_eval)
    lp_prop = np.asarray(log_post_fn(g_draws), dtype=np.float64)
    lg_prop = _log_g(g_draws)

    n1 = float(len(lp_post))
    n2 = float(len(lp_prop))
    s1 = n1 / (n1 + n2)
    s2 = n2 / (n1 + n2)
    l1 = lp_post - lg_post
    l2 = lp_prop - lg_prop
    # Centre en log pour stabilité numérique
    c = float(np.median(l1))
    l1c = l1 - c
    l2c = l2 - c

    log_r = 0.0
    for _ in range(max_iter):
        # log num = logmeanexp(l2c - log(s1 * exp(l2c - log_r) + s2))
        log_d2 = np.logaddexp(math.log(s1) + l2c - log_r, math.log(s2))
        log_num = float(special.logsumexp(l2c - log_d2) - math.log(n2))
        log_d1 = np.logaddexp(math.log(s1) + l1c, math.log(s2) + log_r)
        log_den = float(special.logsumexp(-log_d1) - math.log(n1))
        new_log_r = log_num - log_den
        if not math.isfinite(new_log_r):
            break
        if abs(new_log_r - log_r) < tol:
            log_r = new_log_r
            break
        log_r = new_log_r
    return float(c + log_r)


def _encode_index(values: Any) -> tuple[Any, int, Any]:
    """Encode une colonne en entiers contigus [0..K-1] + effectifs par groupe."""
    uniq, inv = np.unique(values, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float32)
    return inv.astype(np.int32), len(uniq), counts


def _log_halfnormal_jacobian(log_s: Any, scale: float) -> Any:
    """Log-prior de log(s) pour s ~ HalfNormal(scale) (incluant jacobien +log s)."""
    s = jnp.exp(log_s)
    return (
        jnp.log(2.0)
        - 0.5 * jnp.log(2.0 * jnp.pi)
        - jnp.log(scale)
        - 0.5 * jnp.square(s / scale)
        + log_s
    )


def _make_batched_log_post_gaussian_minkowski(
    y_j: Any,
    inv_g_j: Any,
    s_idx_j: Any,
    i_idx_j: Any,
    coh_j: Any,
    k_counts_j: Any,
    n_subjects: int,
    n_items: int,
    use_cohort: bool,
) -> Any:
    """Construit une fonction vectorisée de log-joint non contraint pour bridge sampling (M_L1/M_L2)."""
    @jax.jit
    def _lp_batch(theta: Any) -> Any:
        # theta : (B, 4 + use_cohort + n_items)
        # cols : [R, b_coh?, log_tau_s, log_tau_i, log_sig, zi...]
        col = 0
        R = theta[:, col]
        col += 1
        if use_cohort:
            b_coh = theta[:, col]
            col += 1
        else:
            b_coh = None
        log_ts = theta[:, col]
        log_ti = theta[:, col + 1]
        log_sig = theta[:, col + 2]
        zi = theta[:, col + 3 :]
        ts = jnp.exp(log_ts)
        ti = jnp.exp(log_ti)
        sig = jnp.exp(log_sig)

        lp = (
            dist.Normal(0.85, 0.35).log_prob(R)
            + _log_halfnormal_jacobian(log_ts, 0.25)
            + _log_halfnormal_jacobian(log_ti, 0.25)
            + _log_halfnormal_jacobian(log_sig, 0.35)
            + jnp.sum(dist.Normal(0.0, 1.0).log_prob(zi), axis=-1)
        )
        if use_cohort:
            lp = lp + dist.Normal(0.0, 0.15).log_prob(b_coh)

        def _one_ll(r_1: Any, bc_1: Any, ts_1: Any, ti_1: Any, sig_1: Any, zi_1: Any) -> Any:
            base = r_1 + ti_1 * zi_1[i_idx_j]
            if use_cohort:
                base = base + bc_1 * coh_j
            mu = base * inv_g_j
            return jnp.sum(
                _woodbury_ll_per_participant_jax(y_j - mu, s_idx_j, k_counts_j, n_subjects, ts_1, sig_1)
            )

        if use_cohort:
            ll = jax.vmap(_one_ll)(R, b_coh, ts, ti, sig, zi)
        else:
            ll = jax.vmap(lambda r1, ts1, ti1, sg1, z1: _one_ll(r1, 0.0, ts1, ti1, sg1, z1))(
                R, ts, ti, sig, zi
            )
        return lp + ll

    return lambda arr: np.asarray(_lp_batch(jnp.asarray(arr, dtype=jnp.float32)), dtype=np.float64)


def _make_batched_log_post_mfree(
    y_j: Any,
    sin2t_j: Any,
    s_idx_j: Any,
    i_idx_j: Any,
    coh_j: Any,
    k_counts_j: Any,
    n_subjects: int,
    use_cohort: bool,
) -> Any:
    """Log-joint non contraint pour bridge sampling de M_free (b1 = exp(log_b1) >= 0)."""
    @jax.jit
    def _lp_batch(theta: Any) -> Any:
        col = 0
        b0 = theta[:, col]
        log_b1 = theta[:, col + 1]
        col += 2
        if use_cohort:
            b_coh = theta[:, col]
            col += 1
        else:
            b_coh = None
        log_ts = theta[:, col]
        log_ti = theta[:, col + 1]
        log_sig = theta[:, col + 2]
        zi = theta[:, col + 3 :]
        b1 = jnp.exp(log_b1)
        ts = jnp.exp(log_ts)
        ti = jnp.exp(log_ti)
        sig = jnp.exp(log_sig)

        lp = (
            dist.Normal(0.85, 0.35).log_prob(b0)
            + _log_halfnormal_jacobian(log_b1, 0.35)
            + _log_halfnormal_jacobian(log_ts, 0.25)
            + _log_halfnormal_jacobian(log_ti, 0.25)
            + _log_halfnormal_jacobian(log_sig, 0.35)
            + jnp.sum(dist.Normal(0.0, 1.0).log_prob(zi), axis=-1)
        )
        if use_cohort:
            lp = lp + dist.Normal(0.0, 0.15).log_prob(b_coh)

        def _one_ll(b0_1: Any, b1_1: Any, bc_1: Any, ts_1: Any, ti_1: Any, sig_1: Any, zi_1: Any) -> Any:
            mu = b0_1 + b1_1 * sin2t_j + ti_1 * zi_1[i_idx_j]
            if use_cohort:
                mu = mu + bc_1 * coh_j
            return jnp.sum(
                _woodbury_ll_per_participant_jax(y_j - mu, s_idx_j, k_counts_j, n_subjects, ts_1, sig_1)
            )

        if use_cohort:
            ll = jax.vmap(_one_ll)(b0, b1, b_coh, ts, ti, sig, zi)
        else:
            ll = jax.vmap(lambda a, b, ts1, ti1, sg1, z1: _one_ll(a, b, 0.0, ts1, ti1, sg1, z1))(
                b0, b1, ts, ti, sig, zi
            )
        return lp + ll

    return lambda arr: np.asarray(_lp_batch(jnp.asarray(arr, dtype=jnp.float32)), dtype=np.float64)


def _make_batched_log_post_residual_swap(
    err_j: Any,
    s_idx_j: Any,
    p_idx_j: Any,
    k_counts_j: Any,
    n_subjects: int,
) -> Any:
    """Log-joint non contraint pour bridge sampling de 1C-ii (contra vs central)."""
    @jax.jit
    def _lp_batch(theta: Any) -> Any:
        log_ts = theta[:, 0]
        log_tp = theta[:, 1]
        log_sig = theta[:, 2]
        zp = theta[:, 3:]
        ts = jnp.exp(log_ts)
        tp = jnp.exp(log_tp)
        sig = jnp.exp(log_sig)
        lp = (
            _log_halfnormal_jacobian(log_ts, 0.25)
            + _log_halfnormal_jacobian(log_tp, 0.25)
            + _log_halfnormal_jacobian(log_sig, 0.35)
            + jnp.sum(dist.Normal(0.0, 1.0).log_prob(zp), axis=-1)
        )

        def _one_ll(ts1: Any, tp1: Any, sg1: Any, zp1: Any) -> Any:
            resid = err_j - tp1 * zp1[p_idx_j]
            return jnp.sum(
                _woodbury_ll_per_participant_jax(resid, s_idx_j, k_counts_j, n_subjects, ts1, sg1)
            )

        return lp + jax.vmap(_one_ll)(ts, tp, sig, zp)

    return lambda arr: np.asarray(_lp_batch(jnp.asarray(arr, dtype=jnp.float32)), dtype=np.float64)


def _fit_categorical_gh11_model(
    X_feat: Any,
    y_cls: Any,
    s_idx: Any,
    n_subjects: int,
    n_classes: int,
    profile: MCMCProfile,
    seed: int,
    *,
    prior_w_sd: float = 2.0,
) -> tuple[dict[str, Any], Any]:
    """Modèle multinomial hiérarchique avec sensibilité aléatoire participant (GH exact).

    logit_c(n) = b_c + exp(tau_s * z_s) * (X_n @ W[:, c]), z_s ~ Normal(0, 1).
    Utilise un MAP L-BFGS-B + Hessienne analytique exacte softmax en NumPy (~1 s),
    un préconditionnement affine exact préservant la postérieure, et un runner NUTS
    `@jax.jit` paddé et mis en cache (zéro recompilation XLA inter-modèles).
    """
    _require_bayesian()
    n_feat = int(X_feat.shape[1])
    n_obs = int(X_feat.shape[0])
    cm1 = n_classes - 1
    p_cols = 1 + n_feat
    n_bw = p_cols * cm1

    order = np.argsort(s_idx, kind="stable")
    X_ord = np.asarray(X_feat[order], dtype=np.float64)
    y_ord = np.asarray(y_cls[order], dtype=np.int32)
    s_ord = np.asarray(s_idx[order], dtype=np.int32)

    # MAP L-BFGS-B + Hessienne analytique exacte softmax en NumPy (layout B: (P, Cm1))
    X_des = np.hstack([np.ones((n_obs, 1), dtype=np.float64), X_ord])
    prior_prec = np.concatenate([np.full(cm1, 1.0 / 2.25), np.full(n_feat * cm1, 1.0 / (prior_w_sd ** 2))])
    obs_idx_np = np.arange(n_obs)

    def _np_obj_grad(flat: Any) -> tuple[float, Any]:
        B = flat.reshape(p_cols, cm1)
        lg = np.empty((n_obs, n_classes), dtype=np.float64)
        lg[:, :cm1] = X_des @ B
        lg[:, cm1] = 0.0
        m = lg.max(axis=1, keepdims=True)
        e = np.exp(lg - m)
        s = e.sum(axis=1, keepdims=True)
        probs = e / s
        ll = float(np.sum(lg[obs_idx_np, y_ord] - (m[:, 0] + np.log(s[:, 0]))))
        lp = -0.5 * float(np.sum(prior_prec * flat * flat))
        diff = probs[:, :cm1].copy()
        mask_c = y_ord < cm1
        diff[mask_c, y_ord[mask_c]] -= 1.0
        grad = (X_des.T @ diff).ravel() + prior_prec * flat
        return -(ll + lp), grad

    map_res = scipy.optimize.minimize(
        _np_obj_grad, np.zeros(n_bw, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200}
    )
    B_map = map_res.x.reshape(p_cols, cm1)
    lg = np.empty((n_obs, n_classes), dtype=np.float64)
    lg[:, :cm1] = X_des @ B_map
    lg[:, cm1] = 0.0
    lg -= lg.max(axis=1, keepdims=True)
    e = np.exp(lg)
    Pmat = e[:, :cm1] / e.sum(axis=1, keepdims=True)
    H = np.zeros((n_bw, n_bw), dtype=np.float64)
    for c in range(cm1):
        pc = Pmat[:, c]
        for d in range(c, cm1):
            w = pc * ((1.0 if c == d else 0.0) - Pmat[:, d])
            blk = (X_des * w[:, None]).T @ X_des
            H[c::cm1, d::cm1] = blk
            H[d::cm1, c::cm1] = blk.T
    H += np.diag(prior_prec)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (H + H.T))
    eigvals = np.maximum(eigvals, 1.0)
    L_pre = eigvecs @ np.diag(1.0 / np.sqrt(eigvals))

    # Padding sur seaux fixes => compilation XLA partagée entre tous les modèles/slices
    N_pad = _pad_bucket(n_obs, (1024, 2048, 4096, 8192, 16384))
    S_pad = _pad_bucket(n_subjects, (128, 256, 384, 704))
    X_pad = np.zeros((N_pad, n_feat), dtype=np.float32)
    X_pad[:n_obs] = X_ord.astype(np.float32)
    y_pad = np.zeros(N_pad, dtype=np.int32)
    y_pad[:n_obs] = y_ord
    s_pad = np.full(N_pad, S_pad - 1, dtype=np.int32)
    s_pad[:n_obs] = s_ord
    mask_pad = np.zeros(N_pad, dtype=np.float32)
    mask_pad[:n_obs] = 1.0
    subj_mask = np.zeros(S_pad, dtype=bool)
    subj_mask[:n_subjects] = True

    X_pad_j = jnp.asarray(X_pad)
    y_pad_j = jnp.asarray(y_pad)
    s_pad_j = jnp.asarray(s_pad)
    mask_pad_j = jnp.asarray(mask_pad)
    subj_mask_j = jnp.asarray(subj_mask)
    th_map_j = jnp.asarray(map_res.x, dtype=jnp.float32)
    L_pre_j = jnp.asarray(L_pre, dtype=jnp.float32)
    pr_sd_j = jnp.asarray(1.0 / np.sqrt(prior_prec), dtype=jnp.float32)
    # En mode --profile fast, le noyau Q=1 groupé par participant (Hessienne analytique)
    # est réservé aux modèles 9 classes 1A-iii ; les modèles 8 classes 1C-i (Russell/PAD)
    # conservent GH-3 en fast (et GH-11 partout en --profile full).
    if profile.name == "fast" and n_classes == 9:
        init_q1 = numpyro.infer.init_to_value(
            values={"u_bw": jnp.zeros(n_bw, dtype=jnp.float32)}
        )
        runner_q1 = _get_jit_nuts_runner(
            ("cat_q1", n_classes, n_feat, N_pad, S_pad),
            _model_cat_q1,
            profile.num_chains,
            50,
            200,
            3,
            init_strategy=init_q1,
        )
        samples_q1 = runner_q1(
            jax.random.PRNGKey(seed),
            X_pad_j, y_pad_j, s_pad_j, mask_pad_j, subj_mask_j, th_map_j, L_pre_j, pr_sd_j,
        )
        eval_q1_key = ("eval_cat_q1", n_classes, n_feat, N_pad, S_pad)
        if eval_q1_key not in _JIT_EVAL_CACHE:
            @jax.jit
            def _eval_q1(
                Xp: Any, yp: Any, sp: Any, mp: Any, sm: Any, b_all: Any, W_all: Any
            ) -> Any:
                def _one(args: Any) -> Any:
                    b1, W1 = args
                    bf = jnp.concatenate([b1, jnp.zeros(1)])
                    Wf = jnp.concatenate([W1, jnp.zeros((Xp.shape[1], 1))], axis=1)
                    return _cat_q1_loglik_by_subject(Xp, yp, sp, mp, sm, bf, Wf)

                return jax.lax.map(_one, (b_all, W_all), batch_size=30)

            _JIT_EVAL_CACHE[eval_q1_key] = _eval_q1

        C_ch, D_dr = samples_q1["b"].shape[:2]
        ll_flat_q1 = _JIT_EVAL_CACHE[eval_q1_key](
            X_pad_j, y_pad_j, s_pad_j, mask_pad_j, subj_mask_j,
            samples_q1["b"].reshape(C_ch * D_dr, cm1),
            samples_q1["W"].reshape(C_ch * D_dr, n_feat, cm1),
        )
        ll_cd_s_q1 = ll_flat_q1.reshape(C_ch, D_dr, S_pad)[:, :, :n_subjects]
        return _arviz_loo_from_samples(
            {"b": samples_q1["b"], "W": samples_q1["W"]},
            ll_cd_s_q1,
        )

    z_nodes, log_w_gh = _gh_nodes_weights(profile.gh_nodes)

    init_strat = numpyro.infer.init_to_value(
        values={"u_bw": jnp.zeros(n_bw, dtype=jnp.float32), "tau_s": jnp.float32(0.05)}
    )
    if profile.name == "fast":
        cat_wu, cat_ns, cat_td = 60, 200, 3
    else:
        cat_wu, cat_ns, cat_td = profile.num_warmup, profile.num_samples, profile.max_tree_depth

    runner = _get_jit_nuts_runner(
        ("cat_gh", n_classes, n_feat, N_pad, S_pad, profile.name, profile.gh_nodes),
        _model_cat_gh,
        profile.num_chains,
        cat_wu,
        cat_ns,
        cat_td,
        init_strategy=init_strat,
    )
    samples = runner(
        jax.random.PRNGKey(seed),
        X_pad_j, y_pad_j, s_pad_j, mask_pad_j, subj_mask_j, th_map_j, L_pre_j, pr_sd_j, z_nodes, log_w_gh,
    )

    eval_key = ("eval_cat_gh", n_classes, n_feat, N_pad, S_pad, profile.gh_nodes)
    if eval_key not in _JIT_EVAL_CACHE:
        @jax.jit
        def _eval_fn(
            Xp: Any, yp: Any, sp: Any, mp: Any, sm: Any, zn: Any, lwg: Any, b_all: Any, W_all: Any, tau_all: Any
        ) -> Any:
            def _one(args: Any) -> Any:
                b1, W1, ts1 = args
                bf = jnp.concatenate([b1, jnp.zeros(1)])
                Wf = jnp.concatenate([W1, jnp.zeros((Xp.shape[1], 1))], axis=1)
                return _cat_gh_loglik_by_subject(Xp, yp, sp, mp, sm, bf, Wf, ts1, zn, lwg)

            return jax.lax.map(_one, (b_all, W_all, tau_all), batch_size=25)

        _JIT_EVAL_CACHE[eval_key] = _eval_fn

    C_ch, D_dr = samples["tau_s"].shape
    ll_flat = _JIT_EVAL_CACHE[eval_key](
        X_pad_j, y_pad_j, s_pad_j, mask_pad_j, subj_mask_j, z_nodes, log_w_gh,
        samples["b"].reshape(C_ch * D_dr, cm1),
        samples["W"].reshape(C_ch * D_dr, n_feat, cm1),
        samples["tau_s"].reshape(C_ch * D_dr),
    )
    ll_cd_s = ll_flat.reshape(C_ch, D_dr, S_pad)[:, :, :n_subjects]
    return _arviz_loo_from_samples(
        {"b": samples["b"], "W": samples["W"], "tau_s": samples["tau_s"]},
        ll_cd_s,
    )


def _fit_template_rolls_gh11_model(
    match_mat: Any,
    y_cls: Any,
    s_idx: Any,
    n_subjects: int,
    n_classes: int,
    profile: MCMCProfile,
    seed: int,
) -> tuple[dict[str, Any], Any]:
    """Modèle catégoriel parcimonieux pour Rolls 2×2 & P5 (template + sensibilité participant GH)."""
    _require_bayesian()
    n_obs = int(match_mat.shape[0])
    order = np.argsort(s_idx, kind="stable")
    N_pad = _pad_bucket(n_obs, (512, 1024, 1536, 2560, 4096))
    S_pad = _pad_bucket(n_subjects, (128, 256, 384, 704))

    M_pad = np.zeros((N_pad, n_classes), dtype=np.float32)
    M_pad[:n_obs] = np.asarray(match_mat[order], dtype=np.float32)
    y_pad = np.zeros(N_pad, dtype=np.int32)
    y_pad[:n_obs] = np.asarray(y_cls[order], dtype=np.int32)
    s_pad = np.full(N_pad, S_pad - 1, dtype=np.int32)
    s_pad[:n_obs] = np.asarray(s_idx[order], dtype=np.int32)
    mask_pad = np.zeros(N_pad, dtype=np.float32)
    mask_pad[:n_obs] = 1.0
    subj_mask = np.zeros(S_pad, dtype=bool)
    subj_mask[:n_subjects] = True

    M_j = jnp.asarray(M_pad)
    y_j = jnp.asarray(y_pad)
    s_j = jnp.asarray(s_pad)
    mask_j = jnp.asarray(mask_pad)
    sm_j = jnp.asarray(subj_mask)
    z_nodes, log_w_gh = _gh_nodes_weights(profile.gh_nodes)

    runner = _get_jit_nuts_runner(
        ("tpl_gh", n_classes, N_pad, S_pad, profile.name, profile.gh_nodes),
        _model_tpl_gh,
        profile.num_chains,
        profile.num_warmup,
        profile.num_samples,
        profile.max_tree_depth,
    )
    samples = runner(jax.random.PRNGKey(seed), M_j, y_j, s_j, mask_j, sm_j, z_nodes, log_w_gh)

    eval_key = ("eval_tpl_gh", n_classes, N_pad, S_pad, profile.gh_nodes)
    if eval_key not in _JIT_EVAL_CACHE:
        @jax.jit
        def _eval_fn(
            Mp: Any, yp: Any, sp: Any, mp: Any, sm: Any, zn: Any, lwg: Any, b_all: Any, bt_all: Any, ts_all: Any
        ) -> Any:
            def _one(args: Any) -> Any:
                b1, bt1, ts1 = args
                bf = jnp.concatenate([b1, jnp.zeros(1)])
                return _tpl_gh_loglik_by_subject(Mp, yp, sp, mp, sm, bf, bt1, ts1, zn, lwg)

            return jax.lax.map(_one, (b_all, bt_all, ts_all), batch_size=25)

        _JIT_EVAL_CACHE[eval_key] = _eval_fn

    C_ch, D_dr = samples["tau_s"].shape
    ll_flat = _JIT_EVAL_CACHE[eval_key](
        M_j, y_j, s_j, mask_j, sm_j, z_nodes, log_w_gh,
        samples["b"].reshape(C_ch * D_dr, n_classes - 1),
        samples["beta"].reshape(C_ch * D_dr),
        samples["tau_s"].reshape(C_ch * D_dr),
    )
    ll_cd_s = ll_flat.reshape(C_ch, D_dr, S_pad)[:, :, :n_subjects]
    return _arviz_loo_from_samples(samples, ll_cd_s)


# =============================================================================
# 6. GÉNÉRATEUR DE DONNÉES PILOTES SIMULÉES (`pilot_pipeline_dry_run`, V3 = 0)
# =============================================================================

def _load_vignette_ids(vignettes_path: Path = DEFAULT_VIGNETTES_PATH) -> dict[str, list[str]]:
    if vignettes_path.is_file():
        vdata = json.loads(vignettes_path.read_text(encoding="utf-8"))
        rolls_ids: dict[str, list[str]] = {}
        for e in vdata["rolls_2x2"]:
            rolls_ids.setdefault(e["contingency"], []).append(e["id"])
        p4b_ids = [e["id"] for e in vdata["p4b_scenarios"]]
        p5_sets = [s["set_id"] for s in vdata["p5_mediation"]]
        return {
            "Rew+": rolls_ids["Rew+"],
            "Rew-": rolls_ids["Rew-"],
            "Pun+": rolls_ids["Pun+"],
            "Pun-": rolls_ids["Pun-"],
            "p4b": p4b_ids,
            "p5": p5_sets,
        }
    return {
        "Rew+": ["Rew+_A", "Rew+_B"],
        "Rew-": ["Rew-_A", "Rew-_B"],
        "Pun+": ["Pun+_A", "Pun+_B"],
        "Pun-": ["Pun-_A", "Pun-_B"],
        "p4b": ["P4b_target_A", "P4b_target_B", "P4b_ctrl_neg", "P4b_ctrl_pos"],
        "p5": ["P5_setA", "P5_setB"],
    }


def simulate_pilot_dataset(
    *,
    scenario: str,
    n_participants: int = 660,
    seed: int = 20261127,
) -> tuple[Any, Any, Any, Any]:
    """Génère un jeu pilote simulé (`pilot_pipeline_dry_run`, `V3 = 0`) sur échelles VAS natives.

    Scénarios :
      - ``cartograffect_v3`` : Option 1A + 2A (`r₁` découplé de `A`), 3A (`HTMT < 0.85`),
        `p = 1.05` (L1, `Calme` inclus), bijection Rolls Z=2, échange `|X|↔|Y|` sur `L1–L4`,
        règle lexicographique P4-b (`(+X faible, -Y fort) -> V > 0`) et médiation P5a/P5b.
      - ``rival_world`` : modèle rival complet (Russell L2 `p = 2.00`, anneau plat `r₁`,
        colinéarité `Y/A`, `X ≡ V` donnant `HTMT >= 0.85`, inversion centrale pure `(-X,-Y)`,
        mapping Rolls original 2005/2014/2025 `Pun+ → Peur / Rew− → Tristesse`,
        modèle additif P4-b `V < 0`, et P5b vers `Tristesse`).
    """
    _require_scipy()
    if scenario not in ("cartograffect_v3", "rival_world"):
        raise ValueError(f"Scénario inconnu : {scenario!r}")

    rng = np.random.default_rng(seed)
    items = build_table1b_design()
    n_items = len(items)
    n_fr = n_participants // 2
    cohorts = ["FR"] * n_fr + ["EN"] * (n_participants - n_fr)
    vids = _load_vignette_ids()

    p_true = 1.05 if scenario == "cartograffect_v3" else 2.00
    subj_p = np.clip(rng.normal(p_true, 0.10, size=n_participants), 0.72, 2.90)
    subj_bx = rng.normal(0.0, 0.05, size=n_participants)
    subj_by = rng.normal(0.0, 0.05, size=n_participants)
    subj_ba = rng.normal(0.0, 0.05, size=n_participants)
    subj_bv = rng.normal(0.0, 0.05, size=n_participants)
    subj_bd = rng.normal(0.0, 0.05, size=n_participants)
    subj_dur = np.clip(rng.lognormal(math.log(900.0), 0.25, size=n_participants), 400.0, 2400.0)
    # Biais léger de cohorte (< 0.04) réaliste mais compatible invariance Tucker >= 0.90
    coh_shift = {"FR": 0.0, "EN": 0.015}

    # Injection réaliste des 4 motifs QC (~8.5 % exclus -> ~604 analysables sur 660)
    perm_qc = rng.permutation(n_participants)
    n_att = max(1, int(round(0.03 * n_participants)))
    n_spd = max(1, int(round(0.02 * n_participants)))
    n_mis = max(1, int(round(0.02 * n_participants)))
    n_str = max(1, int(round(0.015 * n_participants)))
    att_bad = set(perm_qc[:n_att].tolist())
    spd_bad = set(perm_qc[n_att : n_att + n_spd].tolist())
    mis_bad = set(perm_qc[n_att + n_spd : n_att + n_spd + n_mis].tolist())
    str_bad = set(perm_qc[n_att + n_spd + n_mis : n_att + n_spd + n_mis + n_str].tolist())

    # Pour la table HTMT : 8 items stratifiés par participant reçoivent X1..X3 et V1..V3
    # (garantit une couverture équilibrée de tous les quadrants).
    item_idx_perim = [i for i, lm in enumerate(items) if lm.radial_tier == "perimeter_r1_1"]
    item_idx_inter = [i for i, lm in enumerate(items) if lm.radial_tier == "interior_r1_half"]
    item_idx_cent = [i for i, lm in enumerate(items) if lm.radial_tier == "center"]
    rows_1b: list[dict[str, Any]] = []

    for s_idx in range(n_participants):
        pid = f"PILOT_{s_idx + 1:04d}"
        coh = cohorts[s_idx]
        p_s = float(subj_p[s_idx])
        att_fails = int(rng.integers(2, 5)) if s_idx in att_bad else int(rng.choice([0, 1], p=[0.90, 0.10]))
        dur = float(subj_dur[s_idx] * 0.25) if s_idx in spd_bad else float(subj_dur[s_idx])
        # Plan incomplet équilibré stratifié : 24 items/sujet (16 perim + 7 inter + 1 centre)
        pick_p = rng.choice(item_idx_perim, size=16, replace=False)
        pick_i = rng.choice(item_idx_inter, size=7, replace=False)
        pick_c = rng.choice(item_idx_cent, size=1, replace=False)
        chosen = np.concatenate([pick_p, pick_i, pick_c])
        htmt_set = set(rng.choice(chosen, size=8, replace=False).tolist())

        for idx in chosen:
            lm = items[int(idx)]
            ux_raw, uy_raw = lm.ux_theory, lm.uy_theory
            r1_lat = lm.r1_theory

            if scenario == "rival_world":
                # (a) Annulation de l'échange |X| <-> |Y| sur L1..L4 -> pure inversion centrale (-X, -Y)
                if lm.pair_code in ("L1", "L2", "L3", "L4") and lm.pole_side == "second":
                    ux_raw, uy_raw = uy_raw, ux_raw
                # (b) Effacement de la séparation Y agentique vs aversif faible contrôle
                elif lm.semantic_group == "aversive_low_control":
                    uy_raw = abs(uy_raw) * 0.45
                # (c) Anneau plat : pas de différence radiale entre CANON86 et DYAD_R
                if lm.radial_tier == "interior_r1_half":
                    r1_lat = 0.90
                # (d) Couplage Y / A (colinéarité forte |r| > 0.75)
                a_lat = float(np.clip(0.50 + 0.44 * uy_raw + subj_ba[s_idx], 0.05, 0.98))
            else:
                a_lat = float(np.clip(lm.a_theory + subj_ba[s_idx], 0.05, 0.98))

            norm_p = (abs(ux_raw) ** p_s + abs(uy_raw) ** p_s) ** (1.0 / p_s)
            if norm_p > 1e-9:
                ux_p = ux_raw / norm_p
                uy_p = uy_raw / norm_p
            else:
                ux_p, uy_p = 0.0, 0.0

            rad_scale = 0.90 * r1_lat
            mu_x = rad_scale * ux_p + subj_bx[s_idx] + coh_shift[coh]
            mu_y = rad_scale * uy_p + subj_by[s_idx] - coh_shift[coh]

            # Valence V et Dominance D (PAD canonique indépendant)
            if scenario == "cartograffect_v3":
                # Priorité hédonique P4 tout en maintenant X distinct de V (HTMT < 0.85)
                v_base = (
                    0.58 * np.sign(ux_raw) * (0.50 + 0.50 * abs(ux_p)) + 0.18 * uy_p
                    if abs(ux_raw) > 1e-6
                    else 0.75 * uy_p
                )
                # Composante hédonique autonome indépendante de la révisabilité pure X
                hed_extra = rng.normal(0.0, 0.32)
                mu_v = float(np.clip(0.65 * v_base + hed_extra + subj_bv[s_idx], -0.95, 0.95))
                mu_d = float(np.clip(0.55 * uy_p + 0.25 * ux_p + subj_bd[s_idx], -0.95, 0.95))
            else:
                # Monde rival : X presque identique à V (HTMT >= 0.90) + PAD (V, A, D) informatif
                mu_v = float(np.clip(0.92 * ux_p + 0.05 * uy_p + subj_bv[s_idx], -0.95, 0.95))
                mu_d = float(np.clip(0.82 * uy_p + subj_bd[s_idx], -0.95, 0.95))

            if s_idx in str_bad:
                rx = float(np.clip(rng.normal(2.0, 1.5), -100.0, 100.0))
                ry = float(np.clip(rng.normal(-1.0, 1.5), -100.0, 100.0))
                ra = float(np.clip(rng.normal(50.0, 3.0), 0.0, 100.0))
                rv = float(np.clip(rng.normal(0.0, 2.0), -100.0, 100.0))
                rd = float(np.clip(rng.normal(0.0, 2.0), -100.0, 100.0))
            else:
                rx = float(np.clip(100.0 * (mu_x + rng.normal(0.0, 0.14)), -100.0, 100.0))
                ry = float(np.clip(100.0 * (mu_y + rng.normal(0.0, 0.14)), -100.0, 100.0))
                ra = float(np.clip(100.0 * (a_lat + rng.normal(0.0, 0.10)), 0.0, 100.0))
                rv = float(np.clip(100.0 * (mu_v + rng.normal(0.0, 0.12)), -100.0, 100.0))
                rd = float(np.clip(100.0 * (mu_d + rng.normal(0.0, 0.14)), -100.0, 100.0))

            # Multi-indicateurs HTMT (X1..X3, V1..V3) sur le sous-bloc de 8 items
            if int(idx) in htmt_set and s_idx not in str_bad:
                x_lat_sc = mu_x
                v_lat_sc = mu_v if scenario == "cartograffect_v3" else (0.94 * mu_x + rng.normal(0.0, 0.06))
                # Indicateurs fiables (lambda ~ 0.85) autour des construits latents respectifs
                x1 = float(np.clip(100.0 * (0.85 * x_lat_sc + rng.normal(0.0, 0.22)), -100.0, 100.0))
                x2 = float(np.clip(100.0 * (0.85 * x_lat_sc + rng.normal(0.0, 0.22)), -100.0, 100.0))
                x3 = float(np.clip(100.0 * (0.85 * x_lat_sc + rng.normal(0.0, 0.22)), -100.0, 100.0))
                v1 = float(np.clip(100.0 * (0.85 * v_lat_sc + rng.normal(0.0, 0.22)), -100.0, 100.0))
                v2 = float(np.clip(100.0 * (0.85 * v_lat_sc + rng.normal(0.0, 0.22)), -100.0, 100.0))
                v3 = float(np.clip(100.0 * (0.85 * v_lat_sc + rng.normal(0.0, 0.22)), -100.0, 100.0))
            else:
                x1 = x2 = x3 = v1 = v2 = v3 = np.nan

            # Injection de NA bénins (~1.5 %) ou massifs (>25 %) pour tester le filtre QC #3
            if s_idx in mis_bad and rng.random() < 0.35:
                rx = ry = ra = rv = np.nan
            elif s_idx not in str_bad and rng.random() < 0.015:
                rv = np.nan

            rows_1b.append(
                {
                    "participant_id": pid,
                    "cohort": coh,
                    "attention_fails": att_fails,
                    "duration_sec": dur,
                    "item_id": lm.item_id,
                    "pair_group_id": lm.pair_group_id,
                    "pair_code": lm.pair_code,
                    "pole_side": lm.pole_side,
                    "subsector_lean": lm.subsector_lean,
                    "z_stratum": lm.z_stratum,
                    "lattice_kind": lm.lattice_kind,
                    "r1_theory": lm.r1_theory,
                    "radial_tier": lm.radial_tier,
                    "label_fr": lm.label_fr,
                    "label_en": lm.label_en,
                    "semantic_group": lm.semantic_group,
                    "sector_class": lm.sector_class,
                    "rating_X": rx,
                    "rating_Y": ry,
                    "rating_A": ra,
                    "rating_V": rv,
                    "rating_D": rd,
                    "rating_X1": x1,
                    "rating_X2": x2,
                    "rating_X3": x3,
                    "rating_V1": v1,
                    "rating_V2": v2,
                    "rating_V3": v3,
                }
            )

    df_1b = pd.DataFrame(rows_1b)

    # --- Table 2 : Rolls 2×2 (Z = 2, 4 scénarios/participant tirés sur 2 variantes parallèles) ---
    proto_list = list(CANONICAL_Z2_PROTOTYPES)
    rows_rolls: list[dict[str, Any]] = []
    for s_idx in range(n_participants):
        pid = f"PILOT_{s_idx + 1:04d}"
        coh = cohorts[s_idx]
        for cont in ("Rew+", "Rew-", "Pun+", "Pun-"):
            sx, sy = ROLLS_EXPECTED_SIGNS[cont]
            vid = vids[cont][int(rng.integers(0, len(vids[cont])))]
            probs = np.full(8, 0.03, dtype=np.float64)
            if scenario == "cartograffect_v3":
                probs[proto_list.index(ROLLS_EXPECTED_MAP[cont])] = 0.68
                mx, my = 0.62 * sx, 0.62 * sy
                ma = 0.80 if cont == "Rew-" else (0.26 if cont == "Pun-" else 0.74)
                mv = 0.65 * sx
                md = 0.58 * sy
            else:
                # Monde rival : mapping Rolls original (2005, 2014, 2025)
                # Pun+ -> Peur, Rew- -> Tristesse/Colère, Rew+ -> Joie/Désir, Pun- -> Calme
                if cont == "Pun+":
                    probs[proto_list.index("Peur")] = 0.62
                    probs[proto_list.index("Dégoût")] = 0.14
                    mx, my, ma, mv, md = -0.60, -0.10, 0.85, -0.68, -0.55
                elif cont == "Rew-":
                    probs[proto_list.index("Tristesse")] = 0.45
                    probs[proto_list.index("Colère")] = 0.25
                    mx, my, ma, mv, md = -0.55, -0.25, 0.62, -0.64, -0.35
                elif cont == "Rew+":
                    probs[proto_list.index("Joie")] = 0.50
                    probs[proto_list.index("Désir")] = 0.25
                    mx, my, ma, mv, md = 0.62, 0.52, 0.72, 0.70, 0.50
                else:
                    probs[proto_list.index("Calme")] = 0.52
                    probs[proto_list.index("Joie")] = 0.22
                    mx, my, ma, mv, md = 0.58, -0.35, 0.30, 0.62, 0.10
            probs /= np.sum(probs)
            chosen = proto_list[int(rng.choice(8, p=probs))]
            rows_rolls.append(
                {
                    "participant_id": pid,
                    "cohort": coh,
                    "contingency": cont,
                    "vignette_id": vid,
                    "chosen_prototype": chosen,
                    "rating_X": float(np.clip(100.0 * (mx + rng.normal(0.0, 0.16)), -100.0, 100.0)),
                    "rating_Y": float(np.clip(100.0 * (my + rng.normal(0.0, 0.16)), -100.0, 100.0)),
                    "rating_A": float(np.clip(100.0 * (ma + rng.normal(0.0, 0.12)), 0.0, 100.0)),
                    "rating_V": float(np.clip(100.0 * (mv + rng.normal(0.0, 0.16)), -100.0, 100.0)),
                    "rating_D": float(np.clip(100.0 * (md + rng.normal(0.0, 0.16)), -100.0, 100.0)),
                }
            )
    df_rolls = pd.DataFrame(rows_rolls)

    # --- Table 3 : Test 1D (P4-b : 2 cibles (+X faible, -Y fort) + 1 calibrage/participant) ---
    rows_p4b: list[dict[str, Any]] = []
    for s_idx in range(n_participants):
        pid = f"PILOT_{s_idx + 1:04d}"
        coh = cohorts[s_idx]
        ctrl_id = "P4b_ctrl_neg" if s_idx % 2 == 0 else "P4b_ctrl_pos"
        for scen_id, cond, mx, my in (
            ("P4b_target_A", "P4b_target", 0.24, -0.78),
            ("P4b_target_B", "P4b_target", 0.22, -0.80),
            (ctrl_id, cond_c := ctrl_id, -0.24 if ctrl_id == "P4b_ctrl_neg" else 0.76, -0.78 if ctrl_id == "P4b_ctrl_neg" else 0.76),
        ):
            x_v = float(np.clip(mx + rng.normal(0.0, 0.08), -0.95, 0.95))
            y_v = float(np.clip(my + rng.normal(0.0, 0.08), -0.95, 0.95))
            if scenario == "cartograffect_v3":
                # Règle lexicographique douce : signe(X) domine la valence dès que X != 0
                mu_v = 0.34 * math.tanh(6.0 * x_v) + 0.16 * x_v + 0.08 * (1.0 / math.cosh(6.0 * x_v) ** 2) * y_v
            else:
                # Monde rival additif : -Y fort écrase +X faible -> V < 0
                mu_v = 0.35 * x_v + 0.60 * y_v
            rows_p4b.append(
                {
                    "participant_id": pid,
                    "cohort": coh,
                    "scenario_id": scen_id,
                    "condition": cond,
                    "rating_X": float(np.clip(100.0 * x_v, -100.0, 100.0)),
                    "rating_Y": float(np.clip(100.0 * y_v, -100.0, 100.0)),
                    "rating_A": float(np.clip(100.0 * (0.45 + rng.normal(0.0, 0.12)), 0.0, 100.0)),
                    "rating_V": float(np.clip(100.0 * (mu_v + subj_bv[s_idx] + rng.normal(0.0, 0.14)), -100.0, 100.0)),
                    "rating_D": float(np.clip(100.0 * (0.60 * y_v + rng.normal(0.0, 0.15)), -100.0, 100.0)),
                }
            )
    df_p4b = pd.DataFrame(rows_p4b)

    # --- Table 4 : Test 1E (P5a & P5b depuis Peur, 1 P5a + 1 P5b / participant) ---
    rows_p5: list[dict[str, Any]] = []
    for s_idx in range(n_participants):
        pid = f"PILOT_{s_idx + 1:04d}"
        coh = cohorts[s_idx]
        s_a = vids["p5"][s_idx % len(vids["p5"])]
        s_b = vids["p5"][(s_idx + 1) % len(vids["p5"])]
        for set_id, cond in ((s_a, "P5a_Y_up"), (s_b, "P5b_Y_down")):
            probs = np.full(8, 0.03, dtype=np.float64)
            if cond == "P5a_Y_up":
                probs[proto_list.index("Colère")] = 0.68
                mx, my, ma, mv, md = -0.60, +0.62, 0.84, -0.58, +0.42
            else:
                if scenario == "cartograffect_v3":
                    probs[proto_list.index("Dégoût")] = 0.66
                    probs[proto_list.index("Tristesse")] = 0.14
                    mx, my, ma, mv, md = -0.60, -0.65, 0.78, -0.66, -0.60
                else:
                    # Hypothèse rivale P5b : Peur + Y↓ -> Tristesse / Impuissance
                    probs[proto_list.index("Tristesse")] = 0.66
                    probs[proto_list.index("Dégoût")] = 0.14
                    mx, my, ma, mv, md = -0.18, -0.70, 0.48, -0.68, -0.65
            probs /= np.sum(probs)
            chosen = proto_list[int(rng.choice(8, p=probs))]
            rows_p5.append(
                {
                    "participant_id": pid,
                    "cohort": coh,
                    "set_id": set_id,
                    "condition": cond,
                    "chosen_prototype": chosen,
                    "rating_X_T1": float(np.clip(100.0 * (-0.62 + rng.normal(0.0, 0.12)), -100.0, 100.0)),
                    "rating_Y_T1": float(np.clip(100.0 * (0.02 + rng.normal(0.0, 0.14)), -100.0, 100.0)),
                    "rating_X": float(np.clip(100.0 * (mx + rng.normal(0.0, 0.14)), -100.0, 100.0)),
                    "rating_Y": float(np.clip(100.0 * (my + rng.normal(0.0, 0.14)), -100.0, 100.0)),
                    "rating_A": float(np.clip(100.0 * (ma + rng.normal(0.0, 0.12)), 0.0, 100.0)),
                    "rating_V": float(np.clip(100.0 * (mv + rng.normal(0.0, 0.14)), -100.0, 100.0)),
                    "rating_D": float(np.clip(100.0 * (md + rng.normal(0.0, 0.14)), -100.0, 100.0)),
                }
            )
    df_p5 = pd.DataFrame(rows_p5)
    return df_1b, df_rolls, df_p4b, df_p5


# =============================================================================
# 7. LES 5 TESTS SÉVÈRES HIÉRARCHIQUES (`1A/3A-HTMT`, `1B`, `1C`, `1D`, `1E`)
# =============================================================================

def _prep_norm_1b(df_1b: Any) -> Any:
    df = df_1b.copy()
    df["x"] = df["rating_X"] / 100.0
    df["y"] = df["rating_Y"] / 100.0
    df["a"] = df["rating_A"] / 100.0
    df["v"] = df["rating_V"] / 100.0
    if "rating_D" in df.columns:
        df["d"] = df["rating_D"] / 100.0
    df["r1_emp"] = np.abs(df["x"]) + np.abs(df["y"])
    return df


def run_test_1a(
    df_1b: Any,
    profile: MCMCProfile,
    *,
    seed: int = 101,
) -> dict[str, Any]:
    """Test 1A : `Y` instrumental, `2A` découplage `r₁` vs `A`, modèles rivaux (Russell 2D,
    PAD 3D `(V,A,D)` & `(V,A,Y)`, Valence 1D), `1A-iv` accommodation vs maîtrise, et `3A` HTMT."""
    _require_bayesian()
    df = _prep_norm_1b(df_1b).dropna(subset=["x", "y", "a", "v"]).copy()
    khat_records: list[dict[str, Any]] = []

    # --- 1A-i : Contraste Y opposition agentique vs aversif faible contrôle ---
    sub_y = df[df["semantic_group"].isin(["agentic_opposition", "aversive_low_control"])]
    piv_y = sub_y.pivot_table(index="participant_id", columns="semantic_group", values="y", aggfunc="mean").dropna()
    st_y = _paired_summary((piv_y["agentic_opposition"] - piv_y["aversive_low_control"]).to_numpy(float))
    ref_1ai = bool(st_y["dz"] < 0.30 or st_y["ci95"][0] <= 0.0 or st_y["bf01"] > 10.0)
    cor_1ai = bool(not ref_1ai and st_y["dz"] >= 0.50 and st_y["bf10"] > 10.0)

    # --- 1A-ii-a (2A révisé) : Engagement attentionnel radial r₁ (Bloc A Z >= 3) ---
    sub_r1 = df[
        df["pair_code"].isin(["A1", "A2", "D1", "D2"])
        & (df["z_stratum"] >= 3)
        & df["radial_tier"].isin(["perimeter_r1_1", "interior_r1_half"])
    ].copy()
    piv_r1 = sub_r1.pivot_table(index="participant_id", columns="radial_tier", values="r1_emp", aggfunc="mean").dropna()
    st_r1 = _paired_summary((piv_r1["perimeter_r1_1"] - piv_r1["interior_r1_half"]).to_numpy(float))

    # PSIS-LOO hiérarchique exact par statistiques suffisantes Woodbury (Leave-One-Item-Out,
    # Chung et al. 2013 Gamma(2, 25) sur tau_item) : surface remplie vs anneau plat.
    items_r1 = sorted(sub_r1["item_id"].unique())
    n_i_r1 = len(items_r1)
    G_pad_r1 = _pad_bucket(n_i_r1, (64, 128))
    sub_r1["r1_sq"] = sub_r1["r1_emp"] ** 2
    g_r1 = sub_r1.groupby("item_id").agg(
        n=("r1_emp", "count"),
        s1=("r1_emp", "sum"),
        s2=("r1_sq", "sum"),
        perim=("radial_tier", lambda s: float(s.iloc[0] == "perimeter_r1_1")),
    ).reindex(items_r1)

    def _pad_r1(vals: Any, fill: float = 0.0, dtype: Any = np.float32) -> Any:
        arr = np.full(G_pad_r1, fill, dtype=dtype)
        arr[:n_i_r1] = vals
        return jnp.asarray(arr)

    n0_r1 = _pad_r1(g_r1["n"].to_numpy())
    s10_r1 = _pad_r1(g_r1["s1"].to_numpy())
    s20_r1 = _pad_r1(g_r1["s2"].to_numpy())
    perim_r1 = _pad_r1(g_r1["perim"].to_numpy())
    gm_r1 = _pad_r1(np.ones(n_i_r1, dtype=bool), fill=False, dtype=bool)
    z0_r1 = jnp.zeros_like(n0_r1)

    runner_r1 = _get_jit_nuts_runner(
        ("1a_r1", G_pad_r1, profile.name),
        _model_1a_r1,
        profile.num_chains,
        profile.num_warmup,
        profile.num_samples,
        profile.max_tree_depth,
    )

    def _fit_r1(with_tier: bool, s_seed: int) -> tuple[dict[str, Any], Any]:
        ut = jnp.float32(1.0 if with_tier else 0.0)
        samples = runner_r1(jax.random.PRNGKey(s_seed), n0_r1, s10_r1, s20_r1, perim_r1, ut, gm_r1)
        C_ch, D_dr = samples["b0"].shape

        eval_key = ("eval_1a_r1", G_pad_r1)
        if eval_key not in _JIT_EVAL_CACHE:
            @jax.jit
            def _eval_fn(n0: Any, s10: Any, s20: Any, pm: Any, ut_f: Any, gm: Any, z0: Any, b0a: Any, b1a: Any, ta: Any, sga: Any) -> Any:
                def _one(b01: Any, b11: Any, t1: Any, sg1: Any) -> Any:
                    mu = b01 + ut_f * b11 * pm
                    return _woodbury_suff_jax(n0, s10, s20, z0, z0, z0, mu, mu, t1, sg1, gm)

                return jax.vmap(_one)(b0a, b1a, ta, sga)

            _JIT_EVAL_CACHE[eval_key] = _eval_fn

        ll_cd_i = _JIT_EVAL_CACHE[eval_key](
            n0_r1, s10_r1, s20_r1, perim_r1, ut, gm_r1, z0_r1,
            samples["b0"].reshape(-1),
            samples["b1"].reshape(-1),
            samples["tau_i"].reshape(-1),
            samples["sig"].reshape(-1),
        ).reshape(C_ch, D_dr, G_pad_r1)[:, :, :n_i_r1]
        return _arviz_loo_from_samples(samples, ll_cd_i)

    loo_r1_full, obj_r1_full = _fit_r1(True, seed)
    loo_r1_flat, obj_r1_flat = _fit_r1(False, seed + 1)
    cmp_r1 = _compare_loo_pair(obj_r1_full, obj_r1_flat)
    khat_records.extend([
        {"model": "1A_r1_filled", "max_pareto_k": loo_r1_full["max_pareto_k"], "ok": loo_r1_full["khat_ok"]},
        {"model": "1A_r1_flat", "max_pareto_k": loo_r1_flat["max_pareto_k"], "ok": loo_r1_flat["khat_ok"]},
    ])
    ref_1aiia = bool(st_r1["dz"] < 0.20 or st_r1["bf01"] > 10.0 or cmp_r1["delta_elpd"] < -2.0 * cmp_r1["delta_elpd_se"])
    cor_1aiia = bool(not ref_1aiia and st_r1["dz"] >= 0.40 and st_r1["bf10"] > 10.0 and cmp_r1["z_ratio"] > 2.0)

    # --- 1A-ii-b (2A révisé) : Découplage r₁ vs mobilisation allostatique transversale A ---
    r_r1a_trial = float(np.corrcoef(df["r1_emp"], df["a"])[0, 1])
    item_means = df.groupby("item_id")[["x", "y", "a", "v", "r1_emp"]].mean()
    r_r1a_items = float(np.corrcoef(item_means["r1_emp"], item_means["a"])[0, 1])
    low_a_perim = df[df["label_fr"].isin(["Calme", "Paix", "Sérénité", "Acceptation", "Tranquillité", "Patience"])]["a"].mean()
    high_a_inter = df[df["label_fr"].isin(["Passion", "Exubérance", "Ardeur", "Audace", "Crispation", "Vexation"])]["a"].mean()
    ref_1aiib = bool(abs(r_r1a_trial) > 0.70 or abs(r_r1a_items) > 0.70)
    cor_1aiib = bool(not ref_1aiib)

    # --- 1A-iii : Orthogonalité Y vs A & comparaison hiérarchique aux modèles rivaux ---
    r_ya_trial = float(np.corrcoef(df["y"], df["a"])[0, 1])
    r_ya_items = float(np.corrcoef(item_means["y"], item_means["a"])[0, 1])

    df_cls = df.dropna(subset=["d"]).copy() if "d" in df.columns else df.copy()
    has_d = "d" in df_cls.columns and df_cls["d"].notna().all()
    cls_map = {name: i for i, name in enumerate(SECTOR_CLASS_NAMES)}
    y_cls = df_cls["sector_class"].map(cls_map).to_numpy(dtype=np.int32)
    s_cls, n_s_cls, _ = _encode_index(df_cls["participant_id"].to_numpy())

    model_specs: dict[str, list[str]] = {
        "CARTO_3D_XYA": ["x", "y", "a"],
        "Russell_2D_VA": ["v", "a"],
        "PAD_3D_VAY": ["v", "a", "y"],
        "Valence_1D_V": ["v"],
    }
    if has_d:
        model_specs["PAD_3D_VAD"] = ["v", "a", "d"]

    rival_loos: dict[str, dict[str, Any]] = {}
    rival_objs: dict[str, Any] = {}
    for m_idx, (mname, cols) in enumerate(model_specs.items()):
        X_m = df_cls[cols].to_numpy(dtype=np.float32)
        summ_m, obj_m = _fit_categorical_gh11_model(
            X_m, y_cls, s_cls, n_s_cls, len(SECTOR_CLASS_NAMES), profile, seed + 10 + m_idx
        )
        rival_loos[mname] = summ_m
        rival_objs[mname] = obj_m
        khat_records.append({"model": f"1A_iii_{mname}", "max_pareto_k": summ_m["max_pareto_k"], "ok": summ_m["khat_ok"]})

    pairwise_vs_carto: dict[str, Any] = {}
    any_rival_beats = False
    carto_beats_all = True
    for mname in model_specs:
        if mname == "CARTO_3D_XYA":
            continue
        pw = _compare_loo_pair(rival_objs["CARTO_3D_XYA"], rival_objs[mname])
        pairwise_vs_carto[f"CARTO_minus_{mname}"] = pw
        if pw["z_ratio"] < -2.0:
            any_rival_beats = True
        if pw["z_ratio"] <= 2.0:
            carto_beats_all = False

    ref_1aiii = bool(abs(r_ya_trial) > 0.70 or abs(r_ya_items) > 0.70 or any_rival_beats)
    cor_1aiii = bool(not ref_1aiii and carto_beats_all)

    # --- 1A-iv (RACCORDÉ AU VERDICT) : Accommodation (X>0, Y<0) vs Maîtrise ---
    sub_pos = df[df["semantic_group"].isin(["positive_mastery", "accommodative_low_control"])]
    piv_pos = sub_pos.pivot_table(index="participant_id", columns="semantic_group", values="y", aggfunc="mean").dropna()
    st_pos_y = _paired_summary((piv_pos["positive_mastery"] - piv_pos["accommodative_low_control"]).to_numpy(float))
    acc_v_p = df[df["semantic_group"] == "accommodative_low_control"].groupby("participant_id")["v"].mean().dropna()
    st_acc_v = _paired_summary(acc_v_p.to_numpy(float))
    ref_1aiv = bool(
        st_pos_y["dz"] < 0.30
        or st_pos_y["ci95"][0] <= 0.0
        or st_pos_y["bf01"] > 10.0
        or st_acc_v["mean"] <= 0.0
        or st_acc_v["ci95"][0] <= 0.0
        or st_acc_v["bf01"] > 10.0
    )
    cor_1aiv = bool(
        not ref_1aiv
        and st_pos_y["dz"] >= 0.50
        and st_pos_y["bf10"] > 10.0
        and st_acc_v["mean"] > 0.0
        and st_acc_v["bf10"] > 10.0
    )

    # --- 3A (RACCORDÉ AU VERDICT) : Validité discriminante X vs V par HTMT < 0,85 ---
    htmt_res = compute_htmt_discriminant_test(df_1b, bootstrap_reps=profile.htmt_bootstrap_reps, seed=seed + 50)
    ref_htmt = bool(htmt_res["refuted"])
    cor_htmt = bool(htmt_res["corroborated"])

    overall_ref = ref_1ai or ref_1aiia or ref_1aiib or ref_1aiii or ref_1aiv or ref_htmt
    overall_cor = not overall_ref and cor_1ai and cor_1aiia and cor_1aiib and cor_1aiii and cor_1aiv and cor_htmt

    return {
        "status": "REFUTED" if overall_ref else ("CORROBORATED" if overall_cor else "INCONCLUSIVE"),
        "contrast_Y_agentic_vs_aversive": {
            "n_participants": st_y["n_participants"],
            "mean_diff_Y": round(st_y["mean"], 4),
            "ci95": [round(st_y["ci95"][0], 4), round(st_y["ci95"][1], 4)],
            "cohen_dz": round(st_y["dz"], 4),
            "BF10": round(min(st_y["bf10"], 1e12), 4),
            "BF01": round(min(st_y["bf01"], 1e12), 6),
            "refuted": ref_1ai,
            "corroborated": cor_1ai,
        },
        "radial_engagement_r1_blocA_2A": {
            "n_participants": st_r1["n_participants"],
            "mean_diff_r1": round(st_r1["mean"], 4),
            "ci95": [round(st_r1["ci95"][0], 4), round(st_r1["ci95"][1], 4)],
            "cohen_dz": round(st_r1["dz"], 4),
            "BF10": round(min(st_r1["bf10"], 1e12), 4),
            "BF01": round(min(st_r1["bf01"], 1e12), 6),
            "loo_filled": loo_r1_full,
            "loo_flat": loo_r1_flat,
            "compare_filled_minus_flat": cmp_r1,
            "refuted": ref_1aiia,
            "corroborated": cor_1aiia,
        },
        "decoupling_r1_vs_A_2A": {
            "r_r1_A_trial_level": round(r_r1a_trial, 4),
            "r_r1_A_item_centroids": round(r_r1a_items, 4),
            "mean_A_low_A_perimeter_examples": round(float(low_a_perim), 4) if math.isfinite(low_a_perim) else None,
            "mean_A_mod_high_A_interior_examples": round(float(high_a_inter), 4) if math.isfinite(high_a_inter) else None,
            "refuted": ref_1aiib,
            "corroborated": cor_1aiib,
        },
        "orthogonality_Y_A_and_rival_models": {
            "r_YA_trial_level": round(r_ya_trial, 4),
            "r_YA_item_centroids": round(r_ya_items, 4),
            "models_loo": rival_loos,
            "arviz_compare": _az_compare_table(rival_objs),
            "pairwise_vs_carto": pairwise_vs_carto,
            "refuted": ref_1aiii,
            "corroborated": cor_1aiii,
        },
        "accommodation_vs_mastery_1A_iv": {
            "mean_diff_Y_mastery_minus_accomm": round(st_pos_y["mean"], 4),
            "ci95_Y": [round(st_pos_y["ci95"][0], 4), round(st_pos_y["ci95"][1], 4)],
            "cohen_dz_Y": round(st_pos_y["dz"], 4),
            "BF10_Y": round(min(st_pos_y["bf10"], 1e12), 4),
            "mean_V_accomm": round(st_acc_v["mean"], 4),
            "ci95_V_accomm": [round(st_acc_v["ci95"][0], 4), round(st_acc_v["ci95"][1], 4)],
            "BF10_V_accomm": round(min(st_acc_v["bf10"], 1e12), 4),
            "refuted": ref_1aiv,
            "corroborated": cor_1aiv,
        },
        "discriminant_validity_X_vs_V_HTMT_3A": htmt_res,
        "khat_diagnostics": khat_records,
    }


def run_test_1b(
    df_1b: Any,
    profile: MCMCProfile,
    *,
    seed: int = 202,
) -> dict[str, Any]:
    """Test 1B (P1) : Frontière de capacité `r₁ = 1` (`Calme` INCLUS), zéro pseudoréplication FR+EN.

    Modèles hiérarchiques NumPyro par statistiques suffisantes Woodbury exactes sur items
    uniques (Leave-One-Item-Out, Chung et al. 2013 `Gamma(2, 25)` sur `tau_i`, angle empirique
    non circulaire de centroïde d'item `theta_i = arctan2(|mean_y_i|, |mean_x_i|)`) :
      - `M_Lp` (exposant libre `p` in [0.55, 3.20])
      - `M_L1` (`p = 1`) vs `M_L2` (`p = 2`, Russell) vs `M_free` (`b1 >= 0`, sans budget L1)
    """
    _require_bayesian()
    df = _prep_norm_1b(df_1b)
    perim = df[df["radial_tier"] == "perimeter_r1_1"].dropna(subset=["x", "y"]).copy()
    calme_included = bool((perim["label_fr"] == "Calme").any())
    perim["r2"] = np.sqrt(perim["x"] ** 2 + perim["y"] ** 2)
    perim = perim[perim["r2"] > 1e-4].copy()
    perim["r2_sq"] = perim["r2"] ** 2

    # Diagnostic descriptif de variabilité radiale inter-participants (ANOVA 1 facteur)
    p_grp = perim.groupby("participant_id")["r2"].agg(["count", "mean"])
    grand_m = float(perim["r2"].mean())
    ss_b = float(np.sum(p_grp["count"] * (p_grp["mean"] - grand_m) ** 2))
    df_b = max(1, len(p_grp) - 1)
    ss_w = float(np.sum((perim["r2"] - perim["participant_id"].map(p_grp["mean"])) ** 2))
    df_w = max(1, len(perim) - len(p_grp))
    ms_w = ss_w / df_w
    ms_b = ss_b / df_b
    k_eff = float(np.mean(p_grp["count"]))
    participant_radial_sd_est = float(math.sqrt(max(0.0, (ms_b - ms_w) / max(1.0, k_eff))))

    # Corrélation frontière |X| vs |Y| sur centroïdes d'ITEMS UNIQUES (zéro empilement FR+EN)
    items = sorted(perim["item_id"].unique())
    n_i = len(items)
    item_cent = perim.groupby("item_id")[["x", "y"]].mean().reindex(items)
    corr_abs_xy_items = float(np.corrcoef(np.abs(item_cent["x"]), np.abs(item_cent["y"]))[0, 1])
    corr_abs_xy_trials = float(np.corrcoef(np.abs(perim["x"]), np.abs(perim["y"]))[0, 1])

    # Angle empirique non circulaire de centroïde d'item (zéro coordonnée théorique utilisée)
    theta_i = np.arctan2(np.abs(item_cent["y"].to_numpy(float)), np.abs(item_cent["x"].to_numpy(float)))
    sin2t_i = np.sin(2.0 * theta_i)
    use_cohort = bool(perim["cohort"].nunique() > 1)
    use_coh_f = jnp.float32(1.0 if use_cohort else 0.0)

    g0 = (
        perim[perim["cohort"] != "EN"]
        .groupby("item_id")
        .agg(n=("r2", "count"), s1=("r2", "sum"), s2=("r2_sq", "sum"))
        .reindex(items)
        .fillna(0.0)
    )
    g1 = (
        perim[perim["cohort"] == "EN"]
        .groupby("item_id")
        .agg(n=("r2", "count"), s1=("r2", "sum"), s2=("r2_sq", "sum"))
        .reindex(items)
        .fillna(0.0)
    )

    G_pad = _pad_bucket(n_i, (96, 128))

    def _pad_g(vals: Any, fill: float = 0.0, dtype: Any = np.float32) -> Any:
        arr = np.full(G_pad, fill, dtype=dtype)
        arr[:n_i] = vals
        return jnp.asarray(arr)

    n0_j = _pad_g(g0["n"].to_numpy())
    s10_j = _pad_g(g0["s1"].to_numpy())
    s20_j = _pad_g(g0["s2"].to_numpy())
    n1_j = _pad_g(g1["n"].to_numpy())
    s11_j = _pad_g(g1["s1"].to_numpy())
    s21_j = _pad_g(g1["s2"].to_numpy())
    ac_j = _pad_g(np.abs(np.cos(theta_i)), fill=1.0)
    as_j = _pad_g(np.abs(np.sin(theta_i)), fill=0.0)
    sin2t_j = _pad_g(sin2t_i)
    gm_j = _pad_g(np.ones(n_i, dtype=bool), fill=False, dtype=bool)
    ig_l1 = 1.0 / (ac_j + as_j + 1e-9)
    ig_l2 = 1.0 / jnp.sqrt(jnp.square(ac_j) + jnp.square(as_j) + 1e-9)

    # 1. Modèle M_Lp (exposant libre hiérarchique)
    run_lp = _get_jit_nuts_runner(
        ("1b_lp", G_pad, profile.name), _model_1b_lp,
        profile.num_chains, profile.num_warmup, profile.num_samples, profile.max_tree_depth,
    )
    samp_lp = run_lp(jax.random.PRNGKey(seed), n0_j, s10_j, s20_j, n1_j, s11_j, s21_j, ac_j, as_j, use_coh_f, gm_j)
    p_draws = np.asarray(samp_lp["p"], dtype=np.float64).ravel()
    p_mean = float(np.mean(p_draws))
    p_sd = float(np.std(p_draws, ddof=1))
    p_cri_lo, p_cri_hi = float(np.percentile(p_draws, 2.5)), float(np.percentile(p_draws, 97.5))

    eval_lp_k = ("eval_1b_lp", G_pad)
    if eval_lp_k not in _JIT_EVAL_CACHE:
        @jax.jit
        def _ev_lp(n0: Any, s10: Any, s20: Any, n1: Any, s11: Any, s21: Any, ac: Any, as_: Any, uc: Any, gm: Any, pa: Any, Ra: Any, bca: Any, ta: Any, sga: Any) -> Any:
            def _one(p1: Any, R1: Any, bc1: Any, t1: Any, sg1: Any) -> Any:
                ig = 1.0 / jnp.power(jnp.power(ac + 1e-9, p1) + jnp.power(as_ + 1e-9, p1), 1.0 / p1)
                return _woodbury_suff_jax(n0, s10, s20, n1, s11, s21, R1 * ig, (R1 + uc * bc1) * ig, t1, sg1, gm)

            return jax.vmap(_one)(pa, Ra, bca, ta, sga)

        _JIT_EVAL_CACHE[eval_lp_k] = _ev_lp

    C_ch, D_dr = samp_lp["R"].shape
    ll_lp = _JIT_EVAL_CACHE[eval_lp_k](
        n0_j, s10_j, s20_j, n1_j, s11_j, s21_j, ac_j, as_j, use_coh_f, gm_j,
        samp_lp["p"].reshape(-1), samp_lp["R"].reshape(-1), samp_lp["b_coh"].reshape(-1),
        samp_lp["tau_i"].reshape(-1), samp_lp["sig"].reshape(-1),
    ).reshape(C_ch, D_dr, G_pad)[:, :, :n_i]
    loo_lp, obj_lp = _arviz_loo_from_samples(samp_lp, ll_lp)

    # 2. Modèles fixes M_L1 et M_L2 (+ Bridge Sampling exact 4D cohérent avec b_coh toujours présent)
    run_fx = _get_jit_nuts_runner(
        ("1b_fixed", G_pad, profile.name), _model_1b_fixed,
        profile.num_chains, profile.num_warmup, profile.num_samples, profile.max_tree_depth,
    )
    eval_fx_k = ("eval_1b_fixed", G_pad)
    if eval_fx_k not in _JIT_EVAL_CACHE:
        @jax.jit
        def _ev_fx(n0: Any, s10: Any, s20: Any, n1: Any, s11: Any, s21: Any, ig: Any, uc: Any, gm: Any, Ra: Any, bca: Any, ta: Any, sga: Any) -> Any:
            def _one(R1: Any, bc1: Any, t1: Any, sg1: Any) -> Any:
                return _woodbury_suff_jax(n0, s10, s20, n1, s11, s21, R1 * ig, (R1 + uc * bc1) * ig, t1, sg1, gm)

            return jax.vmap(_one)(Ra, bca, ta, sga)

        _JIT_EVAL_CACHE[eval_fx_k] = _ev_fx

    def _fit_fixed_ig(ig_arr: Any, s_seed: int) -> tuple[dict[str, Any], Any, float]:
        samp = run_fx(jax.random.PRNGKey(s_seed), n0_j, s10_j, s20_j, n1_j, s11_j, s21_j, ig_arr, use_coh_f, gm_j)
        c_ch, d_dr = samp["R"].shape
        ll_cd_i = _JIT_EVAL_CACHE[eval_fx_k](
            n0_j, s10_j, s20_j, n1_j, s11_j, s21_j, ig_arr, use_coh_f, gm_j,
            samp["R"].reshape(-1), samp["b_coh"].reshape(-1),
            samp["tau_i"].reshape(-1), samp["sig"].reshape(-1),
        ).reshape(c_ch, d_dr, G_pad)[:, :, :n_i]
        loo_s, loo_o = _arviz_loo_from_samples(samp, ll_cd_i)
        theta_mat = np.hstack([
            np.asarray(samp["R"]).reshape(-1, 1),
            np.asarray(samp["b_coh"]).reshape(-1, 1),
            np.log(np.maximum(np.asarray(samp["tau_i"]).reshape(-1, 1), 1e-6)),
            np.log(np.maximum(np.asarray(samp["sig"]).reshape(-1, 1), 1e-6)),
        ])

        @jax.jit
        def _lp_batch(th: Any) -> Any:
            R = th[:, 0]
            bc = th[:, 1]
            lt = th[:, 2]
            ls = th[:, 3]
            lp = (
                dist.Normal(0.85, 0.35).log_prob(R)
                + dist.Normal(0.0, 0.15).log_prob(bc)
                + _log_gamma_jacobian(lt, 2.0, 25.0)
                + _log_halfnormal_jacobian(ls, 0.35)
            )
            ll = jax.vmap(
                lambda r1, b1, t1, s1: jnp.sum(
                    _woodbury_suff_jax(n0_j, s10_j, s20_j, n1_j, s11_j, s21_j, r1 * ig_arr, (r1 + use_coh_f * b1) * ig_arr, t1, s1, gm_j)
                )
            )(R, bc, jnp.exp(lt), jnp.exp(ls))
            return lp + ll

        log_ml = bridge_sampling_log_ml(
            theta_mat,
            lambda arr: np.asarray(_lp_batch(jnp.asarray(arr, dtype=jnp.float32)), dtype=np.float64),
            n_prop=profile.bridge_draws,
            seed=s_seed + 90,
        )
        return loo_s, loo_o, log_ml

    loo_l1, obj_l1, log_ml_l1 = _fit_fixed_ig(ig_l1, seed + 1)
    loo_l2, obj_l2, log_ml_l2 = _fit_fixed_ig(ig_l2, seed + 2)

    # 3. Modèle M_free (b1 >= 0, absence de goulot budgétaire L1)
    run_fr = _get_jit_nuts_runner(
        ("1b_free", G_pad, profile.name), _model_1b_free,
        profile.num_chains, profile.num_warmup, profile.num_samples, profile.max_tree_depth,
    )
    samp_free = run_fr(jax.random.PRNGKey(seed + 3), n0_j, s10_j, s20_j, n1_j, s11_j, s21_j, sin2t_j, use_coh_f, gm_j)
    c_f, d_f = samp_free["b0"].shape
    eval_fr_k = ("eval_1b_free", G_pad)
    if eval_fr_k not in _JIT_EVAL_CACHE:
        @jax.jit
        def _ev_fr(n0: Any, s10: Any, s20: Any, n1: Any, s11: Any, s21: Any, s2t: Any, uc: Any, gm: Any, b0a: Any, b1a: Any, bca: Any, ta: Any, sga: Any) -> Any:
            def _one(b01: Any, b11: Any, bc1: Any, t1: Any, sg1: Any) -> Any:
                mu0 = b01 + b11 * s2t
                return _woodbury_suff_jax(n0, s10, s20, n1, s11, s21, mu0, mu0 + uc * bc1, t1, sg1, gm)

            return jax.vmap(_one)(b0a, b1a, bca, ta, sga)

        _JIT_EVAL_CACHE[eval_fr_k] = _ev_fr

    ll_free = _JIT_EVAL_CACHE[eval_fr_k](
        n0_j, s10_j, s20_j, n1_j, s11_j, s21_j, sin2t_j, use_coh_f, gm_j,
        samp_free["b0"].reshape(-1), samp_free["b1"].reshape(-1), samp_free["b_coh"].reshape(-1),
        samp_free["tau_i"].reshape(-1), samp_free["sig"].reshape(-1),
    ).reshape(c_f, d_f, G_pad)[:, :, :n_i]
    loo_free, obj_free = _arviz_loo_from_samples(samp_free, ll_free)

    theta_fr = np.hstack([
        np.asarray(samp_free["b0"]).reshape(-1, 1),
        np.log(np.maximum(np.asarray(samp_free["b1"]).reshape(-1, 1), 1e-6)),
        np.asarray(samp_free["b_coh"]).reshape(-1, 1),
        np.log(np.maximum(np.asarray(samp_free["tau_i"]).reshape(-1, 1), 1e-6)),
        np.log(np.maximum(np.asarray(samp_free["sig"]).reshape(-1, 1), 1e-6)),
    ])

    @jax.jit
    def _lp_free_batch(th: Any) -> Any:
        b0 = th[:, 0]
        lb1 = th[:, 1]
        bc = th[:, 2]
        lt = th[:, 3]
        ls = th[:, 4]
        lp = (
            dist.Normal(0.85, 0.35).log_prob(b0)
            + _log_halfnormal_jacobian(lb1, 0.35)
            + dist.Normal(0.0, 0.15).log_prob(bc)
            + _log_gamma_jacobian(lt, 2.0, 25.0)
            + _log_halfnormal_jacobian(ls, 0.35)
        )
        ll = jax.vmap(
            lambda a, b1, c1, t1, s1: jnp.sum(
                _woodbury_suff_jax(n0_j, s10_j, s20_j, n1_j, s11_j, s21_j, a + b1 * sin2t_j, a + b1 * sin2t_j + use_coh_f * c1, t1, s1, gm_j)
            )
        )(b0, jnp.exp(lb1), bc, jnp.exp(lt), jnp.exp(ls))
        return lp + ll

    log_ml_free = bridge_sampling_log_ml(
        theta_fr,
        lambda arr: np.asarray(_lp_free_batch(jnp.asarray(arr, dtype=jnp.float32)), dtype=np.float64),
        n_prop=profile.bridge_draws,
        seed=seed + 93,
    )

    bf10_l1_l2 = float(math.exp(max(-500.0, min(500.0, log_ml_l1 - log_ml_l2))))
    bf01_l2_l1 = 1.0 / max(1e-300, bf10_l1_l2)
    bf10_l1_free = float(math.exp(max(-500.0, min(500.0, log_ml_l1 - log_ml_free))))
    bf01_free_l1 = 1.0 / max(1e-300, bf10_l1_free)

    cmp_l1_l2 = _compare_loo_pair(obj_l1, obj_l2)
    cmp_l1_free = _compare_loo_pair(obj_l1, obj_free)

    # Verdict sans angle mort : Corr(|X|,|Y|) < 0 ET double victoire L1 vs L2 ET L1 vs M_free
    abandon_l1 = bool(
        p_mean >= 1.70
        or p_cri_lo >= 1.70
        or corr_abs_xy_items >= 0.0
        or cmp_l1_l2["z_ratio"] < -2.0
        or cmp_l1_free["z_ratio"] < -2.0
        or bf01_l2_l1 > 10.0
        or bf01_free_l1 > 10.0
    )
    corroborated_l1 = bool(
        not abandon_l1
        and (0.80 <= p_mean <= 1.35)
        and (p_cri_hi < 1.70)
        and (corr_abs_xy_items < 0.0)
        and (bf10_l1_l2 > 10.0)
        and (bf10_l1_free > 10.0)
        and (cmp_l1_l2["z_ratio"] > 2.0)
        and (cmp_l1_free["z_ratio"] > 2.0)
    )

    khat_records = [
        {"model": "1B_M_Lp", "max_pareto_k": loo_lp["max_pareto_k"], "ok": loo_lp["khat_ok"]},
        {"model": "1B_M_L1", "max_pareto_k": loo_l1["max_pareto_k"], "ok": loo_l1["khat_ok"]},
        {"model": "1B_M_L2", "max_pareto_k": loo_l2["max_pareto_k"], "ok": loo_l2["khat_ok"]},
        {"model": "1B_M_Free", "max_pareto_k": loo_free["max_pareto_k"], "ok": loo_free["khat_ok"]},
    ]
    return {
        "status": "REFUTED" if abandon_l1 else ("CORROBORATED" if corroborated_l1 else "INCONCLUSIVE"),
        "abandon_L1_triggered": abandon_l1,
        "calme_included_in_boundary": calme_included,
        "n_boundary_items_unique": int(n_i),
        "n_boundary_observations": int(len(perim)),
        "participant_radial_sd_est": round(participant_radial_sd_est, 4),
        "free_p_posterior": {
            "mean": round(p_mean, 4),
            "sd": round(p_sd, 4),
            "cri95": [round(p_cri_lo, 4), round(p_cri_hi, 4)],
        },
        "corr_absX_absY_boundary_items": round(corr_abs_xy_items, 4),
        "corr_absX_absY_boundary_trials": round(corr_abs_xy_trials, 4),
        "models_loo": {"M_Lp": loo_lp, "M_L1": loo_l1, "M_L2": loo_l2, "M_Free": loo_free},
        "arviz_compare": _az_compare_table({"M_Lp": obj_lp, "M_L1": obj_l1, "M_L2": obj_l2, "M_Free": obj_free}),
        "model_comparison_L1_vs_L2": {
            **cmp_l1_l2,
            "log_ml_L1": round(log_ml_l1, 3),
            "log_ml_L2": round(log_ml_l2, 3),
            "BF10_L1_vs_L2": round(min(bf10_l1_l2, 1e12), 4),
            "BF01_L2_vs_L1": round(min(bf01_l2_l1, 1e12), 6),
        },
        "model_comparison_L1_vs_Free": {
            **cmp_l1_free,
            "log_ml_Free": round(log_ml_free, 3),
            "BF10_L1_vs_Free": round(min(bf10_l1_free, 1e12), 4),
            "BF01_Free_vs_L1": round(min(bf01_free_l1, 1e12), 6),
        },
        "khat_diagnostics": khat_records,
    }


def run_test_1c(
    df_1b: Any,
    df_rolls: Any,
    profile: MCMCProfile,
    *,
    seed: int = 303,
) -> dict[str, Any]:
    """Test 1C : (i) Bijection Rolls 2×2 vs Rolls original (2005/2014/2025), Valence 1D,
    Russell 2D & PAD 3D ; (ii) Échange contralatéral `L1–L4` sans pseudoréplication FR+EN
    vs inversion centrale pure `(-X, -Y)`."""
    _require_bayesian()
    proto_list = list(CANONICAL_Z2_PROTOTYPES)
    p2i = {p: i for i, p in enumerate(proto_list)}
    khat_records: list[dict[str, Any]] = []

    # =========================================================================
    # Volet 1C-i : Bijection Rolls 2×2 sur Z = 2
    # =========================================================================
    dr = df_rolls.dropna(subset=["chosen_prototype", "rating_X", "rating_Y", "rating_A", "rating_V"]).copy()
    rolls_cells: dict[str, Any] = {}
    all_cells_top1 = True
    all_cells_bf10_gt_10 = True
    any_cell_refuted = False

    for cont, expected_proto in ROLLS_EXPECTED_MAP.items():
        sub = dr[dr["contingency"] == cont]
        counts = sub["chosen_prototype"].value_counts().reindex(proto_list, fill_value=0)
        n_tot = int(counts.sum())
        c_exp = int(counts[expected_proto])
        others = counts.drop(index=expected_proto)
        runner_up = str(others.idxmax())
        c_run = int(others.max())
        bf10 = beta_binomial_directional_bf10(c_exp, c_run)
        bf01 = 1.0 / max(1e-300, bf10)
        is_top1 = c_exp > c_run
        if not is_top1:
            all_cells_top1 = False
        if bf10 <= 10.0:
            all_cells_bf10_gt_10 = False
        if (not is_top1) or (bf01 > 10.0):
            any_cell_refuted = True

        cell_info: dict[str, Any] = {
            "expected_prototype": expected_proto,
            "expected_rolls_original": list(ROLLS_ORIGINAL_EXPECTED_MAP[cont]),
            "n_trials": n_tot,
            "accuracy": round(c_exp / max(1, n_tot), 4),
            "runner_up_prototype": runner_up,
            "runner_up_rate": round(c_run / max(1, n_tot), 4),
            "top1_match": is_top1,
            "BF10_vs_runner_up": round(min(bf10, 1e12), 4),
            "BF01_vs_runner_up": round(min(bf01, 1e12), 6),
        }
        if cont == "Pun+":
            c_peur = int(counts["Peur"])
            cell_info["diagnostic_Degout_vs_Peur_BF10"] = round(min(beta_binomial_directional_bf10(c_exp, c_peur), 1e12), 4)
        if cont == "Rew-":
            c_tris = int(counts["Tristesse"])
            cell_info["diagnostic_Colere_vs_Tristesse_BF10"] = round(min(beta_binomial_directional_bf10(c_exp, c_tris), 1e12), 4)
        rolls_cells[cont] = cell_info

    # Modèles catégoriels hiérarchiques GH11 sur les choix Rolls Z = 2
    y_r = dr["chosen_prototype"].map(p2i).to_numpy(dtype=np.int32)
    s_r, n_s_r, _ = _encode_index(dr["participant_id"].to_numpy())
    n_obs_r = len(dr)
    cont_arr = dr["contingency"].to_numpy()

    m_carto = np.zeros((n_obs_r, 8), dtype=np.float32)
    m_rolls_orig = np.zeros((n_obs_r, 8), dtype=np.float32)
    m_val1d = np.zeros((n_obs_r, 8), dtype=np.float32)
    for n_i_row, ct in enumerate(cont_arr):
        m_carto[n_i_row, p2i[ROLLS_EXPECTED_MAP[ct]]] = 1.0
        orig_set = ROLLS_ORIGINAL_EXPECTED_MAP[ct]
        for op in orig_set:
            m_rolls_orig[n_i_row, p2i[op]] = 1.0 / len(orig_set)
        if ct in ("Rew+", "Pun-"):
            for op in ("Joie", "Désir", "Calme", "Courage"):
                m_val1d[n_i_row, p2i[op]] = 0.25
        else:
            for op in ("Tristesse", "Dégoût", "Colère", "Peur"):
                m_val1d[n_i_row, p2i[op]] = 0.25

    loo_carto_r, obj_carto_r = _fit_template_rolls_gh11_model(m_carto, y_r, s_r, n_s_r, 8, profile, seed)
    loo_orig_r, obj_orig_r = _fit_template_rolls_gh11_model(m_rolls_orig, y_r, s_r, n_s_r, 8, profile, seed + 1)
    loo_val1d_r, obj_val1d_r = _fit_template_rolls_gh11_model(m_val1d, y_r, s_r, n_s_r, 8, profile, seed + 2)

    dr_norm = _prep_norm_1b(dr)
    loo_rus_r, obj_rus_r = _fit_categorical_gh11_model(
        dr_norm[["v", "a"]].to_numpy(np.float32), y_r, s_r, n_s_r, 8, profile, seed + 3, prior_w_sd=1.0
    )
    cmp_rolls: dict[str, Any] = {
        "CARTO_minus_RollsOriginal": _compare_loo_pair(obj_carto_r, obj_orig_r),
        "CARTO_minus_Valence1D": _compare_loo_pair(obj_carto_r, obj_val1d_r),
        "CARTO_minus_Russell2D": _compare_loo_pair(obj_carto_r, obj_rus_r),
    }
    models_rolls = {
        "M_CARTO_Rolls": loo_carto_r,
        "M_Rolls_Original": loo_orig_r,
        "M_Valence_1D": loo_val1d_r,
        "M_Russell_2D": loo_rus_r,
    }
    objs_rolls = {
        "M_CARTO_Rolls": obj_carto_r,
        "M_Rolls_Original": obj_orig_r,
        "M_Valence_1D": obj_val1d_r,
        "M_Russell_2D": obj_rus_r,
    }
    if "d" in dr_norm.columns and dr_norm["d"].notna().all():
        loo_pad_r, obj_pad_r = _fit_categorical_gh11_model(
            dr_norm[["v", "a", "d"]].to_numpy(np.float32), y_r, s_r, n_s_r, 8, profile, seed + 4, prior_w_sd=1.0
        )
        models_rolls["M_PAD_3D_VAD"] = loo_pad_r
        objs_rolls["M_PAD_3D_VAD"] = obj_pad_r
        cmp_rolls["CARTO_minus_PAD3D_VAD"] = _compare_loo_pair(obj_carto_r, obj_pad_r)

    for mn, summ in models_rolls.items():
        khat_records.append({"model": f"1C_i_{mn}", "max_pareto_k": summ["max_pareto_k"], "ok": summ["khat_ok"]})

    # Requis pour 1C-i : 4/4 top-1 ET BF10 > 10 sur 4/4 ET victoire contre RollsOriginal & Valence1D & Russell2D
    any_rolls_rival_wins = any(cmp_rolls[k]["z_ratio"] < -2.0 for k in ("CARTO_minus_RollsOriginal", "CARTO_minus_Valence1D", "CARTO_minus_Russell2D"))
    carto_beats_rolls_rivals = all(cmp_rolls[k]["z_ratio"] > 2.0 for k in ("CARTO_minus_RollsOriginal", "CARTO_minus_Valence1D", "CARTO_minus_Russell2D"))
    ref_rolls = bool(any_cell_refuted or any_rolls_rival_wins)
    cor_rolls = bool(not ref_rolls and all_cells_top1 and all_cells_bf10_gt_10 and carto_beats_rolls_rivals)

    # =========================================================================
    # Volet 1C-ii : Échange contralatéral L1–L4 sans pseudoréplication FR+EN
    # =========================================================================
    df = _prep_norm_1b(df_1b).dropna(subset=["x", "y", "a"]).copy()
    lat = df[df["pair_code"].isin(["L1", "L2", "L3", "L4"])].copy()

    # Exact 25 paires latérales uniques (Z = 3..5 + Sérénité/Angoisse), ZERO empilement FR+EN
    cent = lat.groupby(["pair_group_id", "pole_side"])[["x", "y", "a"]].mean().unstack("pole_side").dropna()
    x1_c = cent[("x", "first")].to_numpy(float)
    y1_c = cent[("y", "first")].to_numpy(float)
    x2_c = cent[("x", "second")].to_numpy(float)
    y2_c = cent[("y", "second")].to_numpy(float)

    dom1 = np.abs(x1_c) - np.abs(y1_c)
    dom2 = np.abs(x2_c) - np.abs(y2_c)
    r_dom_swap = float(np.corrcoef(dom1, -dom2)[0, 1])

    rmse_contra = float(np.sqrt(np.mean(np.concatenate([x2_c - (-np.sign(x1_c) * np.abs(y1_c)), y2_c - (-np.sign(y1_c) * np.abs(x1_c))]) ** 2)))
    rmse_central = float(np.sqrt(np.mean(np.concatenate([x2_c - (-x1_c), y2_c - (-y1_c)]) ** 2)))

    # Prédiction leave-participant-out vectorisée sur les observations `pole_side == "second"`
    p1 = lat[lat["pole_side"] == "first"]
    p2 = lat[lat["pole_side"] == "second"].copy()
    p1_tot = p1.groupby("pair_group_id", as_index=False).agg(
        tot_x1=("x", "sum"), tot_y1=("y", "sum"), tot_n1=("x", "count")
    )
    p1_ps = p1.groupby(["pair_group_id", "participant_id"], as_index=False).agg(
        ps_x1=("x", "sum"), ps_y1=("y", "sum"), ps_n1=("x", "count")
    )
    m2 = p2.merge(p1_tot, on="pair_group_id", how="inner").merge(
        p1_ps, on=["pair_group_id", "participant_id"], how="left"
    )
    m2["ps_x1"] = m2["ps_x1"].fillna(0.0)
    m2["ps_y1"] = m2["ps_y1"].fillna(0.0)
    m2["ps_n1"] = m2["ps_n1"].fillna(0.0)
    k_rem = m2["tot_n1"] - m2["ps_n1"]
    m2 = m2[k_rem >= 1].copy()
    k_rem_arr = k_rem[k_rem >= 1].to_numpy(float)
    x1_lpo = (m2["tot_x1"].to_numpy(float) - m2["ps_x1"].to_numpy(float)) / k_rem_arr
    y1_lpo = (m2["tot_y1"].to_numpy(float) - m2["ps_y1"].to_numpy(float)) / k_rem_arr
    x2_obs = m2["x"].to_numpy(float)
    y2_obs = m2["y"].to_numpy(float)
    px_c = -np.sign(x1_lpo) * np.abs(y1_lpo)
    py_c = -np.sign(y1_lpo) * np.abs(x1_lpo)
    err_contra_arr = np.empty(2 * len(m2), dtype=np.float64)
    err_contra_arr[0::2] = x2_obs - px_c
    err_contra_arr[1::2] = y2_obs - py_c
    err_central_arr = np.empty(2 * len(m2), dtype=np.float64)
    err_central_arr[0::2] = x2_obs - (-x1_lpo)
    err_central_arr[1::2] = y2_obs - (-y1_lpo)
    err_s_ids_arr = np.repeat(m2["participant_id"].to_numpy(), 2)
    err_p_ids_arr = np.repeat(m2["pair_group_id"].to_numpy(), 2)

    s_sw, n_s_sw, k_s_sw = _encode_index(err_s_ids_arr)
    S_pad_sw = _pad_bucket(n_s_sw, (128, 256, 384, 704))
    k_pad_sw = np.zeros(S_pad_sw, dtype=np.float32)
    k_pad_sw[:n_s_sw] = k_s_sw
    gm_sw = np.zeros(S_pad_sw, dtype=bool)
    gm_sw[:n_s_sw] = True
    k_sw_j = jnp.asarray(k_pad_sw)
    gm_sw_j = jnp.asarray(gm_sw)

    run_sw = _get_jit_nuts_runner(
        ("1c_swap", S_pad_sw, profile.name), _model_1c_swap,
        profile.num_chains, profile.num_warmup, profile.num_samples, profile.max_tree_depth,
    )
    eval_sw_k = ("eval_1c_swap", S_pad_sw)
    if eval_sw_k not in _JIT_EVAL_CACHE:
        @jax.jit
        def _ev_sw(ks: Any, s1s: Any, s2s: Any, gm: Any, ta: Any, sga: Any) -> Any:
            z0 = jnp.zeros_like(ks)
            return jax.vmap(lambda t1, sg1: _woodbury_suff_jax(ks, s1s, s2s, z0, z0, z0, z0, z0, t1, sg1, gm))(ta, sga)

        _JIT_EVAL_CACHE[eval_sw_k] = _ev_sw

    def _fit_swap_resid(errs: Any, s_seed: int) -> tuple[dict[str, Any], Any, float]:
        s1_arr = np.zeros(S_pad_sw, dtype=np.float32)
        s2_arr = np.zeros(S_pad_sw, dtype=np.float32)
        s1_arr[:n_s_sw] = np.bincount(s_sw, weights=errs, minlength=n_s_sw).astype(np.float32)
        s2_arr[:n_s_sw] = np.bincount(s_sw, weights=errs * errs, minlength=n_s_sw).astype(np.float32)
        s1_j = jnp.asarray(s1_arr)
        s2_j = jnp.asarray(s2_arr)

        samp = run_sw(jax.random.PRNGKey(s_seed), k_sw_j, s1_j, s2_j, gm_sw_j)
        c_ch, d_dr = samp["sig"].shape
        ll_cd_s = _JIT_EVAL_CACHE[eval_sw_k](
            k_sw_j, s1_j, s2_j, gm_sw_j,
            samp["tau_s"].reshape(-1), samp["sig"].reshape(-1),
        ).reshape(c_ch, d_dr, S_pad_sw)[:, :, :n_s_sw]
        loo_s, loo_o = _arviz_loo_from_samples(samp, ll_cd_s)

        theta_mat = np.hstack([
            np.log(np.maximum(np.asarray(samp["tau_s"]).reshape(-1, 1), 1e-6)),
            np.log(np.maximum(np.asarray(samp["sig"]).reshape(-1, 1), 1e-6)),
        ])

        @jax.jit
        def _lp_sw_batch(th: Any) -> Any:
            lt = th[:, 0]
            ls = th[:, 1]
            lp = _log_gamma_jacobian(lt, 2.0, 25.0) + _log_halfnormal_jacobian(ls, 0.35)
            z0 = jnp.zeros_like(k_sw_j)
            ll = jax.vmap(
                lambda t1, s1: jnp.sum(_woodbury_suff_jax(k_sw_j, s1_j, s2_j, z0, z0, z0, z0, z0, t1, s1, gm_sw_j))
            )(jnp.exp(lt), jnp.exp(ls))
            return lp + ll

        log_ml = bridge_sampling_log_ml(
            theta_mat,
            lambda arr: np.asarray(_lp_sw_batch(jnp.asarray(arr, dtype=jnp.float32)), dtype=np.float64),
            n_prop=profile.bridge_draws,
            seed=s_seed + 70,
        )
        return loo_s, loo_o, log_ml

    loo_contra, obj_contra, log_ml_contra = _fit_swap_resid(err_contra_arr, seed + 20)
    loo_central, obj_central, log_ml_central = _fit_swap_resid(err_central_arr, seed + 21)
    cmp_swap = _compare_loo_pair(obj_contra, obj_central)
    bf10_swap = float(math.exp(max(-500.0, min(500.0, log_ml_contra - log_ml_central))))
    bf01_swap = 1.0 / max(1e-300, bf10_swap)
    khat_records.extend([
        {"model": "1C_ii_contralateral", "max_pareto_k": loo_contra["max_pareto_k"], "ok": loo_contra["khat_ok"]},
        {"model": "1C_ii_central_inversion", "max_pareto_k": loo_central["max_pareto_k"], "ok": loo_central["khat_ok"]},
    ])

    def _mean_a(label: str) -> float | None:
        s = df.loc[df["label_fr"] == label, "a"]
        return round(float(s.mean()), 3) if len(s) else None

    ref_swap = bool(r_dom_swap <= 0.0 or cmp_swap["z_ratio"] < -2.0 or bf01_swap > 10.0)
    cor_swap = bool(not ref_swap and r_dom_swap > 0.50 and bf10_swap > 10.0 and cmp_swap["z_ratio"] > 2.0)

    overall_ref = ref_rolls or ref_swap
    overall_cor = not overall_ref and cor_rolls and cor_swap
    return {
        "status": "REFUTED" if overall_ref else ("CORROBORATED" if overall_cor else "INCONCLUSIVE"),
        "rolls_2x2_z2": {
            "cells": rolls_cells,
            "all_4_cells_top1": all_cells_top1,
            "all_4_cells_bf10_gt_10": all_cells_bf10_gt_10,
            "models_loo": models_rolls,
            "arviz_compare": _az_compare_table(objs_rolls),
            "pairwise_comparisons": cmp_rolls,
            "refuted": ref_rolls,
            "corroborated": cor_rolls,
        },
        "contralateral_swap_L1_L4": {
            "n_unique_lateral_pairs": int(len(x1_c)),
            "dominance_swap_corr": round(r_dom_swap, 4),
            "rmse_contralateral_swap": round(rmse_contra, 4),
            "rmse_central_inversion_rival": round(rmse_central, 4),
            "loo_contralateral": loo_contra,
            "loo_central_inversion": loo_central,
            "compare_contra_minus_central": cmp_swap,
            "BF10_contra_vs_central": round(min(bf10_swap, 1e12), 4),
            "BF01_central_vs_contra": round(min(bf01_swap, 1e12), 6),
            "arousal_decoupling_examples": {
                "iso_L1_Fierte_A": _mean_a("Fierté"),
                "iso_L1_Honte_A": _mean_a("Honte"),
                "asym_L2_Serenite_A": _mean_a("Sérénité"),
                "asym_L2_Angoisse_A": _mean_a("Angoisse"),
                "asym_L2_Paix_A": _mean_a("Paix"),
                "asym_L2_Tourment_A": _mean_a("Tourment"),
                "asym_D2_Colere_A": _mean_a("Colère"),
                "asym_D2_Calme_A": _mean_a("Calme"),
            },
            "refuted": ref_swap,
            "corroborated": cor_swap,
        },
        "khat_diagnostics": khat_records,
    }


def run_test_1d(
    df_p4b: Any,
    profile: MCMCProfile,
    *,
    seed: int = 404,
) -> dict[str, Any]:
    """Test 1D (P4-b situationnel) : `(+X faible, -Y fort) -> V > 0` vs modèle additif."""
    _require_bayesian()
    df = df_p4b.dropna(subset=["rating_X", "rating_Y", "rating_V"]).copy()
    df["x"] = df["rating_X"] / 100.0
    df["y"] = df["rating_Y"] / 100.0
    df["v"] = df["rating_V"] / 100.0

    tgt = df[df["condition"] == "P4b_target"].copy()
    mean_x_t = float(tgt["x"].mean())
    mean_y_t = float(tgt["y"].mean())
    manip_ok = bool((0.0 < mean_x_t <= 0.45) and (mean_y_t <= -0.45) and (abs(mean_y_t) > abs(mean_x_t)))

    piv_v = tgt.groupby("participant_id")["v"].mean()
    st_v = _paired_summary(piv_v.to_numpy(float))
    strict_sub = tgt[(tgt["x"] > 0.0) & (tgt["y"] < 0.0) & (np.abs(tgt["y"]) > np.abs(tgt["x"]))]
    strict_mean_v = float(strict_sub["v"].mean()) if len(strict_sub) else float("nan")

    # Comparaison hiérarchique PSIS-LOO sur TOUS les essais P4-b (Woodbury paddé + cache XLA)
    n_obs = len(df)
    s_idx, n_s, k_s = _encode_index(df["participant_id"].to_numpy())
    sc_idx, n_sc, _ = _encode_index(df["scenario_id"].to_numpy())
    N_pad = _pad_bucket(n_obs, (512, 1024, 2048, 4096))
    S_pad = _pad_bucket(n_s, (128, 256, 384, 704))
    sc_pad_n = _pad_bucket(n_sc, (4, 8))

    def _pad_obs(vals: Any, fill: float = 0.0, dtype: Any = np.float32) -> Any:
        arr = np.full(N_pad, fill, dtype=dtype)
        arr[:n_obs] = vals
        return jnp.asarray(arr)

    x_j = _pad_obs(df["x"].to_numpy(float))
    y_j = _pad_obs(df["y"].to_numpy(float))
    v_j = _pad_obs(df["v"].to_numpy(float))
    mask_j = _pad_obs(np.ones(n_obs, dtype=np.float32))
    s_j = _pad_obs(s_idx, fill=S_pad - 1, dtype=np.int32)
    sc_j = _pad_obs(sc_idx, fill=0, dtype=np.int32)
    k_pad = np.ones(S_pad, dtype=np.float32)
    k_pad[:n_s] = k_s
    s_mask = np.zeros(S_pad, dtype=bool)
    s_mask[:n_s] = True
    k_j = jnp.asarray(k_pad)
    sm_j = jnp.asarray(s_mask)
    n_sc_pad_j = jnp.zeros(sc_pad_n, dtype=jnp.float32)

    run_lex = _get_jit_nuts_runner(
        ("1d_lex", N_pad, S_pad, sc_pad_n, profile.name), _model_1d_lex,
        profile.num_chains, profile.num_warmup, profile.num_samples, profile.max_tree_depth,
    )
    run_add = _get_jit_nuts_runner(
        ("1d_add", N_pad, S_pad, sc_pad_n, profile.name), _model_1d_add,
        profile.num_chains, profile.num_warmup, profile.num_samples, profile.max_tree_depth,
    )

    def _fit_lex(s_seed: int) -> tuple[dict[str, Any], Any]:
        samp = run_lex(jax.random.PRNGKey(s_seed), x_j, y_j, v_j, mask_j, s_j, sc_j, k_j, sm_j, n_sc_pad_j)
        c_ch, d_dr = samp["b0"].shape
        ev_k = ("eval_1d_lex", N_pad, S_pad, sc_pad_n)
        if ev_k not in _JIT_EVAL_CACHE:
            @jax.jit
            def _ev(xp: Any, yp: Any, vp: Any, mp: Any, sp: Any, scp: Any, kp: Any, sm: Any, b0a: Any, bsa: Any, bxa: Any, bya: Any, ka: Any, tsa: Any, tca: Any, sga: Any, zca: Any) -> Any:
                def _one(b01: Any, bs1: Any, bx1: Any, by1: Any, k1: Any, ts1: Any, tc1: Any, sg1: Any, zc1: Any) -> Any:
                    gate = jnp.square(1.0 / jnp.cosh(jnp.clip(k1 * xp, -10.0, 10.0)))
                    mu = b01 + bs1 * jnp.tanh(k1 * xp) + bx1 * xp + by1 * gate * yp + tc1 * zc1[scp]
                    return _woodbury_masked_jax(vp - mu, mp, sp, kp, sm, int(sm.shape[0]), ts1, sg1)

                return jax.vmap(_one)(b0a, bsa, bxa, bya, ka, tsa, tca, sga, zca)

            _JIT_EVAL_CACHE[ev_k] = _ev

        ll_cd_s = _JIT_EVAL_CACHE[ev_k](
            x_j, y_j, v_j, mask_j, s_j, sc_j, k_j, sm_j,
            samp["b0"].reshape(-1), samp["b_sign"].reshape(-1), samp["b_x"].reshape(-1),
            samp["b_y0"].reshape(-1), samp["k_sharp"].reshape(-1), samp["tau_s"].reshape(-1),
            samp["tau_sc"].reshape(-1), samp["sig"].reshape(-1), samp["zsc"].reshape(-1, sc_pad_n),
        ).reshape(c_ch, d_dr, S_pad)[:, :, :n_s]
        return _arviz_loo_from_samples(samp, ll_cd_s)

    def _fit_add(s_seed: int) -> tuple[dict[str, Any], Any]:
        samp = run_add(jax.random.PRNGKey(s_seed), x_j, y_j, v_j, mask_j, s_j, sc_j, k_j, sm_j, n_sc_pad_j)
        c_ch, d_dr = samp["b0"].shape
        ev_k = ("eval_1d_add", N_pad, S_pad, sc_pad_n)
        if ev_k not in _JIT_EVAL_CACHE:
            @jax.jit
            def _ev(xp: Any, yp: Any, vp: Any, mp: Any, sp: Any, scp: Any, kp: Any, sm: Any, b0a: Any, bxa: Any, bya: Any, tsa: Any, tca: Any, sga: Any, zca: Any) -> Any:
                def _one(b01: Any, bx1: Any, by1: Any, ts1: Any, tc1: Any, sg1: Any, zc1: Any) -> Any:
                    mu = b01 + bx1 * xp + by1 * yp + tc1 * zc1[scp]
                    return _woodbury_masked_jax(vp - mu, mp, sp, kp, sm, int(sm.shape[0]), ts1, sg1)

                return jax.vmap(_one)(b0a, bxa, bya, tsa, tca, sga, zca)

            _JIT_EVAL_CACHE[ev_k] = _ev

        ll_cd_s = _JIT_EVAL_CACHE[ev_k](
            x_j, y_j, v_j, mask_j, s_j, sc_j, k_j, sm_j,
            samp["b0"].reshape(-1), samp["b_x"].reshape(-1), samp["b_y"].reshape(-1),
            samp["tau_s"].reshape(-1), samp["tau_sc"].reshape(-1), samp["sig"].reshape(-1),
            samp["zsc"].reshape(-1, sc_pad_n),
        ).reshape(c_ch, d_dr, S_pad)[:, :, :n_s]
        return _arviz_loo_from_samples(samp, ll_cd_s)

    loo_lex, obj_lex = _fit_lex(seed)
    loo_add, obj_add = _fit_add(seed + 1)
    cmp_p4b = _compare_loo_pair(obj_lex, obj_add)

    ref_1d = bool(
        (not manip_ok)
        or st_v["mean"] <= 0.0
        or st_v["ci95"][0] <= 0.0
        or st_v["bf01"] > 10.0
        or cmp_p4b["z_ratio"] < -2.0
    )
    cor_1d = bool(
        not ref_1d
        and manip_ok
        and st_v["mean"] > 0.10
        and st_v["ci95"][0] > 0.0
        and st_v["bf10"] > 10.0
        and cmp_p4b["z_ratio"] > 2.0
    )
    return {
        "status": "REFUTED" if ref_1d else ("CORROBORATED" if cor_1d else "INCONCLUSIVE"),
        "manipulation_check": {
            "mean_X_target": round(mean_x_t, 4),
            "mean_Y_target": round(mean_y_t, 4),
            "passed": manip_ok,
        },
        "target_valence_test": {
            "n_participants": st_v["n_participants"],
            "mean_V": round(st_v["mean"], 4),
            "ci95": [round(st_v["ci95"][0], 4), round(st_v["ci95"][1], 4)],
            "cohen_dz": round(st_v["dz"], 4),
            "BF10": round(min(st_v["bf10"], 1e12), 4),
            "BF01": round(min(st_v["bf01"], 1e12), 6),
            "strict_subset_n_trials": int(len(strict_sub)),
            "strict_subset_mean_V": round(strict_mean_v, 4) if math.isfinite(strict_mean_v) else None,
        },
        "loo_lexicographic": loo_lex,
        "loo_additive": loo_add,
        "compare_lex_minus_add": cmp_p4b,
        "khat_diagnostics": [
            {"model": "1D_lexicographic", "max_pareto_k": loo_lex["max_pareto_k"], "ok": loo_lex["khat_ok"]},
            {"model": "1D_additive", "max_pareto_k": loo_add["max_pareto_k"], "ok": loo_add["khat_ok"]},
        ],
    }


def run_test_1e(
    df_p5: Any,
    profile: MCMCProfile,
    *,
    seed: int = 505,
) -> dict[str, Any]:
    """Test 1E (P5a & P5b séparés) : médiation instrumentale depuis `Peur` (`-X` constant).

      - P5a : `Peur + Y↑ -> Colère`
      - P5b : `Peur + Y↓ -> Dégoût` contre hypothèse rivale `Tristesse / Impuissance`
    """
    _require_bayesian()
    proto_list = list(CANONICAL_Z2_PROTOTYPES)
    p2i = {p: i for i, p in enumerate(proto_list)}
    dp = df_p5.dropna(subset=["condition", "chosen_prototype", "rating_X", "rating_Y"]).copy()
    dp["x"] = dp["rating_X"] / 100.0
    dp["y"] = dp["rating_Y"] / 100.0

    # Contrôles de manipulation
    piv_y = dp.pivot_table(index="participant_id", columns="condition", values="y", aggfunc="mean").dropna()
    st_ym = _paired_summary((piv_y["P5a_Y_up"] - piv_y["P5b_Y_down"]).to_numpy(float))
    mx_a = float(dp.loc[dp["condition"] == "P5a_Y_up", "x"].mean())
    mx_b = float(dp.loc[dp["condition"] == "P5b_Y_down", "x"].mean())
    manip_y_ok = bool(st_ym["dz"] >= 0.50 and st_ym["bf10"] > 10.0)
    manip_x_ok = bool(mx_a < -0.20 and mx_b < -0.20)

    # P5a : Peur + Y↑ -> Colère
    sub_a = dp[dp["condition"] == "P5a_Y_up"]
    sub_b = dp[dp["condition"] == "P5b_Y_down"]
    cnt_a = sub_a["chosen_prototype"].value_counts().reindex(proto_list, fill_value=0)
    cnt_b = sub_b["chosen_prototype"].value_counts().reindex(proto_list, fill_value=0)
    c_col_a = int(cnt_a["Colère"])
    run_a = cnt_a.drop(index="Colère")
    run_a_name = str(run_a.idxmax())
    c_run_a = int(run_a.max())
    bf10_p5a = beta_binomial_directional_bf10(c_col_a, c_run_a)
    bf01_p5a = 1.0 / max(1e-300, bf10_p5a)
    p_col_a = c_col_a / max(1, int(cnt_a.sum()))
    p_col_b = int(cnt_b["Colère"]) / max(1, int(cnt_b.sum()))

    ref_p5a = bool((not manip_y_ok) or (c_col_a <= c_run_a) or (bf01_p5a > 10.0) or (p_col_a <= p_col_b))
    cor_p5a = bool(not ref_p5a and manip_y_ok and mx_a < -0.20 and (c_col_a > c_run_a) and bf10_p5a > 10.0 and p_col_a > p_col_b)
    status_p5a = "REFUTED" if ref_p5a else ("CORROBORATED" if cor_p5a else "INCONCLUSIVE")

    # P5b : Peur + Y↓ -> Dégoût vs rivale Tristesse
    c_deg_b = int(cnt_b["Dégoût"])
    c_tri_b = int(cnt_b["Tristesse"])
    run_b = cnt_b.drop(index="Dégoût")
    run_b_name = str(run_b.idxmax())
    c_run_b = int(run_b.max())
    bf10_deg_run = beta_binomial_directional_bf10(c_deg_b, c_run_b)
    bf10_deg_tri = beta_binomial_directional_bf10(c_deg_b, c_tri_b)
    bf01_tri_deg = 1.0 / max(1e-300, bf10_deg_tri)

    # Modèles hiérarchiques GH11 sur tous les essais P5
    y_p = dp["chosen_prototype"].map(p2i).to_numpy(dtype=np.int32)
    s_p, n_s_p, _ = _encode_index(dp["participant_id"].to_numpy())
    cond_arr = dp["condition"].to_numpy()
    m_carto = np.zeros((len(dp), 8), dtype=np.float32)
    m_rival = np.zeros((len(dp), 8), dtype=np.float32)
    m_null = np.zeros((len(dp), 8), dtype=np.float32)
    for idx_r, cd in enumerate(cond_arr):
        m_null[idx_r, p2i["Peur"]] = 0.5
        m_null[idx_r, p2i["Tristesse"]] = 0.25
        m_null[idx_r, p2i["Colère"]] = 0.25
        if cd == "P5a_Y_up":
            m_carto[idx_r, p2i["Colère"]] = 1.0
            m_rival[idx_r, p2i["Colère"]] = 1.0
        else:
            m_carto[idx_r, p2i["Dégoût"]] = 1.0
            m_rival[idx_r, p2i["Tristesse"]] = 1.0

    loo_carto_p5, obj_carto_p5 = _fit_template_rolls_gh11_model(m_carto, y_p, s_p, n_s_p, 8, profile, seed)
    loo_rival_p5, obj_rival_p5 = _fit_template_rolls_gh11_model(m_rival, y_p, s_p, n_s_p, 8, profile, seed + 1)
    loo_null_p5, obj_null_p5 = _fit_template_rolls_gh11_model(m_null, y_p, s_p, n_s_p, 8, profile, seed + 2)
    cmp_carto_rival = _compare_loo_pair(obj_carto_p5, obj_rival_p5)
    cmp_carto_null = _compare_loo_pair(obj_carto_p5, obj_null_p5)

    ref_p5b = bool(
        (not manip_y_ok)
        or (c_tri_b >= c_deg_b)
        or (c_deg_b <= c_run_b)
        or (bf01_tri_deg > 10.0)
        or (cmp_carto_rival["z_ratio"] < -2.0)
    )
    cor_p5b = bool(
        not ref_p5b
        and manip_y_ok
        and manip_x_ok
        and (c_deg_b > c_run_b)
        and (bf10_deg_tri > 10.0)
        and (cmp_carto_rival["z_ratio"] > 2.0)
        and (cmp_carto_null["z_ratio"] > 2.0)
    )
    status_p5b = "REFUTED" if ref_p5b else ("CORROBORATED" if cor_p5b else "INCONCLUSIVE")

    overall_ref = (status_p5a == "REFUTED") or (status_p5b == "REFUTED")
    overall_cor = (status_p5a == "CORROBORATED") and (status_p5b == "CORROBORATED")
    return {
        "status": "REFUTED" if overall_ref else ("CORROBORATED" if overall_cor else "INCONCLUSIVE"),
        "manipulation_check": {
            "mean_diff_Y_P5a_minus_P5b": round(st_ym["mean"], 4),
            "cohen_dz_Y": round(st_ym["dz"], 4),
            "BF10_Y": round(min(st_ym["bf10"], 1e12), 4),
            "manip_Y_ok": manip_y_ok,
            "mean_X_P5a": round(mx_a, 4),
            "mean_X_P5b": round(mx_b, 4),
            "manip_X_negative_ok": manip_x_ok,
        },
        "P5a_Peur_Y_up_to_Colere": {
            "status": status_p5a,
            "n_trials": int(cnt_a.sum()),
            "rate_Colere": round(p_col_a, 4),
            "rate_Colere_in_P5b": round(p_col_b, 4),
            "runner_up": run_a_name,
            "runner_up_rate": round(c_run_a / max(1, int(cnt_a.sum())), 4),
            "BF10_Colere_vs_runner_up": round(min(bf10_p5a, 1e12), 4),
            "BF01": round(min(bf01_p5a, 1e12), 6),
        },
        "P5b_Peur_Y_down_to_Degout_vs_Tristesse": {
            "status": status_p5b,
            "n_trials": int(cnt_b.sum()),
            "rate_Degout": round(c_deg_b / max(1, int(cnt_b.sum())), 4),
            "rate_Tristesse_rival": round(c_tri_b / max(1, int(cnt_b.sum())), 4),
            "runner_up": run_b_name,
            "BF10_Degout_vs_runner_up": round(min(bf10_deg_run, 1e12), 4),
            "BF10_Degout_vs_Tristesse": round(min(bf10_deg_tri, 1e12), 4),
            "BF01_Tristesse_vs_Degout": round(min(bf01_tri_deg, 1e12), 6),
            "loo_CARTO_P5": loo_carto_p5,
            "loo_Rival_Tristesse": loo_rival_p5,
            "loo_Null_P5": loo_null_p5,
            "compare_CARTO_minus_Rival": cmp_carto_rival,
            "compare_CARTO_minus_Null": cmp_carto_null,
        },
        "khat_diagnostics": [
            {"model": "1E_CARTO_P5", "max_pareto_k": loo_carto_p5["max_pareto_k"], "ok": loo_carto_p5["khat_ok"]},
            {"model": "1E_Rival_Tristesse", "max_pareto_k": loo_rival_p5["max_pareto_k"], "ok": loo_rival_p5["khat_ok"]},
            {"model": "1E_Null_P5", "max_pareto_k": loo_null_p5["max_pareto_k"], "ok": loo_null_p5["khat_ok"]},
        ],
    }


# =============================================================================
# 8. VERDICT GLOBAL SANS ANGLE MORT & ORCHESTRATION COMPLÈTE
# =============================================================================

def compute_overall_verdict(
    test_statuses: dict[str, str],
    *,
    invariance_passed: bool,
    all_khat_lt_07: bool,
) -> str:
    """Verdict global strict : REFUTED si >= 1 test réfuté ; CORROBORATED ssi 5/5 + invariance + k̂ < 0.7."""
    required = ("1A", "1B", "1C", "1D", "1E")
    statuses = [test_statuses[k] for k in required]
    if any(s == "REFUTED" for s in statuses):
        return "REFUTED"
    if all(s == "CORROBORATED" for s in statuses) and invariance_passed and all_khat_lt_07:
        return "CORROBORATED"
    return "INCONCLUSIVE"


def _run_suite_on_slice(
    df_1b: Any,
    df_rolls: Any,
    df_p4b: Any,
    df_p5: Any,
    profile: MCMCProfile,
    *,
    seed_offset: int = 0,
) -> dict[str, Any]:
    r1a = run_test_1a(df_1b, profile, seed=101 + seed_offset)
    r1b = run_test_1b(df_1b, profile, seed=202 + seed_offset)
    r1c = run_test_1c(df_1b, df_rolls, profile, seed=303 + seed_offset)
    r1d = run_test_1d(df_p4b, profile, seed=404 + seed_offset)
    r1e = run_test_1e(df_p5, profile, seed=505 + seed_offset)
    all_khat = (
        r1a["khat_diagnostics"]
        + r1b["khat_diagnostics"]
        + r1c["khat_diagnostics"]
        + r1d["khat_diagnostics"]
        + r1e["khat_diagnostics"]
    )
    max_k = max(float(rec["max_pareto_k"]) for rec in all_khat)
    all_ok = all(bool(rec["ok"]) for rec in all_khat)
    return {
        "test_1A_construct_Y_2A_r1_vs_A_3A_HTMT": r1a,
        "test_1B_minkowski_p_boundary_calme_incl": r1b,
        "test_1C_rolls_z2_and_contralateral_swap": r1c,
        "test_1D_P4b_risky_lexicographic_valence": r1d,
        "test_1E_P5a_P5b_instrumental_mediation": r1e,
        "statuses": {
            "1A": r1a["status"],
            "1B": r1b["status"],
            "1C": r1c["status"],
            "1D": r1d["status"],
            "1E": r1e["status"],
        },
        "khat_summary": {
            "n_models": len(all_khat),
            "max_pareto_k_overall": round(max_k, 4),
            "all_khat_lt_07": all_ok,
        },
    }


def analyze_study1_tables(
    df_1b: Any,
    df_rolls: Any,
    df_p4b: Any,
    df_p5: Any,
    *,
    run_label: str,
    profile: str | MCMCProfile = "full",
    run_cohort_replications: bool = True,
) -> dict[str, Any]:
    """Exécute QC 4 filtres + invariance FR/EN + tests 1A–1E (poolé + FR + EN) + verdict global."""
    _require_bayesian()
    prof = get_mcmc_profile(profile)
    c1b, crolls, cp4b, cp5, qc_summary = apply_preregistered_qc(df_1b, df_rolls, df_p4b, df_p5)
    invariance = compute_fr_en_invariance(c1b)
    pooled = _run_suite_on_slice(c1b, crolls, cp4b, cp5, prof, seed_offset=0)

    cohorts_rep: dict[str, Any] = {}
    if run_cohort_replications:
        for idx, coh in enumerate(("FR", "EN")):
            if coh not in set(c1b["cohort"].unique()):
                continue
            s_off = (idx + 1) * 1000
            cohorts_rep[coh] = _run_suite_on_slice(
                c1b[c1b["cohort"] == coh],
                crolls[crolls["cohort"] == coh],
                cp4b[cp4b["cohort"] == coh],
                cp5[cp5["cohort"] == coh],
                prof,
                seed_offset=s_off,
            )

    all_k_ok = pooled["khat_summary"]["all_khat_lt_07"] and all(
        v["khat_summary"]["all_khat_lt_07"] for v in cohorts_rep.values()
    )
    overall = compute_overall_verdict(
        pooled["statuses"],
        invariance_passed=bool(invariance.get("passed", False)),
        all_khat_lt_07=all_k_ok,
    )
    return {
        "run_label": run_label,
        "mcmc_profile": prof.name,
        "num_chains": prof.num_chains,
        "qc_summary": qc_summary,
        "fr_en_invariance": invariance,
        "pooled_analysis": pooled,
        "separate_cohort_replications": cohorts_rep,
        "all_khat_lt_07": all_k_ok,
        "overall_study1_verdict": overall,
    }


def run_pilot_dry_run(
    n_participants: int = 660,
    seed: int = 20261127,
    profile: str | MCMCProfile = "fast",
) -> dict[str, Any]:
    """Double dry-run synthétique complet (`pilot_pipeline_dry_run`, `V3 = 0`) sur 2 mondes."""
    _require_bayesian()
    prof = get_mcmc_profile(profile)
    t0 = time.perf_counter()

    df_1b_v3, df_rolls_v3, df_p4b_v3, df_p5_v3 = simulate_pilot_dataset(
        scenario="cartograffect_v3", n_participants=n_participants, seed=seed
    )
    res_v3 = analyze_study1_tables(
        df_1b_v3, df_rolls_v3, df_p4b_v3, df_p5_v3,
        run_label="pilot_pipeline_dry_run_cartograffect_v3",
        profile=prof,
        run_cohort_replications=True,
    )

    df_1b_r, df_rolls_r, df_p4b_r, df_p5_r = simulate_pilot_dataset(
        scenario="rival_world", n_participants=n_participants, seed=seed + 1
    )
    res_riv = analyze_study1_tables(
        df_1b_r, df_rolls_r, df_p4b_r, df_p5_r,
        run_label="pilot_pipeline_dry_run_rival_world_falsification",
        profile=prof,
        run_cohort_replications=True,
    )

    # Assertions bloquantes : corroboration v3 & réfutation rival sur TOUS les tests 1A–1E + k̂ < 0.7
    for k in ("1A", "1B", "1C", "1D", "1E"):
        if res_v3["pooled_analysis"]["statuses"][k] != "CORROBORATED":
            raise AssertionError(f"v3 pooled {k} != CORROBORATED : {res_v3['pooled_analysis']['statuses'][k]}")
        if res_riv["pooled_analysis"]["statuses"][k] != "REFUTED":
            raise AssertionError(f"rival pooled {k} != REFUTED : {res_riv['pooled_analysis']['statuses'][k]}")
        for coh in ("FR", "EN"):
            if coh in res_v3["separate_cohort_replications"]:
                st_c = res_v3["separate_cohort_replications"][coh]["statuses"][k]
                if st_c != "CORROBORATED":
                    raise AssertionError(f"v3 {coh} {k} != CORROBORATED : {st_c}")
            if coh in res_riv["separate_cohort_replications"]:
                st_r = res_riv["separate_cohort_replications"][coh]["statuses"][k]
                if st_r != "REFUTED":
                    raise AssertionError(f"rival {coh} {k} != REFUTED : {st_r}")
    if not res_v3["all_khat_lt_07"] or not res_riv["all_khat_lt_07"]:
        raise AssertionError("Diagnostic Pareto k̂ >= 0.7 détecté sur au moins un modèle PSIS-LOO.")
    if not res_v3["fr_en_invariance"]["passed"]:
        raise AssertionError(f"Invariance FR/EN échouée sous monde v3 : {res_v3['fr_en_invariance']}")
    if res_v3["overall_study1_verdict"] != "CORROBORATED":
        raise AssertionError(f"Verdict global v3 attendu CORROBORATED, reçu {res_v3['overall_study1_verdict']}")
    if res_riv["overall_study1_verdict"] != "REFUTED":
        raise AssertionError(f"Verdict global rival attendu REFUTED, reçu {res_riv['overall_study1_verdict']}")

    return {
        "pipeline_mode": "pilot_pipeline_dry_run",
        "epistemic_status": "pilot_pipeline_dry_run",
        "epistemic_warning": (
            "PILOT PIPELINE DRY-RUN ON SIMULATED DATA ONLY (V3 = 0). "
            "Not human empirical data. Verifies both corroboration and severe refutation logic prior to OSF freeze."
        ),
        "V3_empirical_validation": 0,
        "mcmc_profile": prof.name,
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pandas_version": pd.__version__,
            "jax_version": jax.__version__,
            "numpyro_version": numpyro.__version__,
            "arviz_version": az.__version__,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
        },
        "dry_run_cartograffect_v3_world": res_v3,
        "dry_run_rival_world_falsification_check": res_riv,
        "pipeline_integrity_verdict": "PASS_READY_FOR_OSF_FREEZE_PENDING_VIGNETTE_CLINICAL_VALIDATION",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CARTOGRAFFECT v3.1.0 Study 1 Preregistered Hierarchical Pipeline (OSF / Stage 1 RR)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Double dry-run synthétique (V3 = 0).")
    parser.add_argument("--profile", choices=("fast", "full"), default=None, help="Profil MCMC NUTS (fast|full).")
    parser.add_argument("--data-1b", type=Path, default=None)
    parser.add_argument("--data-rolls", type=Path, default=None)
    parser.add_argument("--data-p4b", type=Path, default=None)
    parser.add_argument("--data-p5", type=Path, default=None)
    parser.add_argument("--n-pilot", type=int, default=660, help="Effectif brut du dry-run (défaut : 660).")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    has_emp = all(x is not None for x in (args.data_1b, args.data_rolls, args.data_p4b, args.data_p5))
    if has_emp:
        _require_bayesian()
        prof_name = args.profile or "full"
        report = analyze_study1_tables(
            pd.read_csv(args.data_1b),
            pd.read_csv(args.data_rolls),
            pd.read_csv(args.data_p4b),
            pd.read_csv(args.data_p5),
            run_label="empirical_study1_run",
            profile=prof_name,
        )
    else:
        prof_name = args.profile or "fast"
        report = run_pilot_dry_run(n_participants=args.n_pilot, seed=args.seed, profile=prof_name)

    out_text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        args.output_json.write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
