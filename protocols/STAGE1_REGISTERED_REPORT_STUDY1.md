# Protocole Pré-enregistré OSF / Stage 1 Registered Report — Étude 1 Critique (CARTOGRAFFECT v3.1.0 : V2 → V3)

**Titre complet :** *Testing the Geometry of Core Affect: Instrumental Controllability, Radial Attentional Engagement vs Allostatic Mobilization, Discriminant Validity ($X$ vs $V$), Minkowski Capacity Norm ($L_1$ vs $L_2$), Rolls' $2 \times 2$ Contingencies, Contralateral Antagonism, Risky Lexicographic Valence (P4-b), and Instrumental Mediation (P5a/P5b) in a Cross-Linguistic Study ($N \ge 600$)*  
**Type de manuscrit :** Stage 1 Registered Report (pré-enregistrement OSF avant toute collecte humaine)  
**Auteur :** Manuel Cabelguen, Ph. D. (`manuelcabelguen@gmail.com`)  
**Référentiel théorique & formel :** Compendium logiciel **`v3.1.0`** (`Cartograffect/` : 8 modules normatifs Lean 4 à **`162` théorèmes substantiels / `183` déclarations exportées**, `87/183` mobilisant `Classical.choice`, `0 sorry`, `0 native_decide` ; extensions vérifiées `PredictiveEngineCanonical.lean` [`21`], `AllostaticKinetics.lean` [`15`], `TaxonomyVoieB246.lean` [`26`] ; tag historique `v3.0.1` figé à `148/169` ; prépublication clinique Strate 3a sanctuarisée en `v3.0.0`).  
**Dépôts & Identifiants :** OSF [`https://osf.io/z89sg`](https://osf.io/z89sg) · GitHub `manuelcabelguen-jpg/CARTOGRAFFECT` · Zenodo Article [`10.5281/zenodo.24022794`](https://doi.org/10.5281/zenodo.24022794) (`v3.0.0` : [`10.5281/zenodo.25551357`](https://doi.org/10.5281/zenodo.25551357)) · Zenodo Code [`10.5281/zenodo.23833938`](https://doi.org/10.5281/zenodo.23833938) · CIPO / OPIC `1233199`  
**Licences (séparation physique FAIR4RS / OSI, 0 clause NC) :** Protocole, vignettes et textes sous **`CC-BY-4.0`** (`LICENSE-CC-BY-4.0.md`) · Pipeline analytique `protocols/study1_analysis_pipeline.py` et tests sous **`AGPL-3.0-or-later`** (`LICENSE`)  
**Statut épistémique :** **Stage 1 pré-collecte (`V3 = 0` donnée humaine collectée à ce jour)**. Les vérifications exécutées avant gel OSF sont strictement synthétiques (`synthetic_identifiability_check` et `pilot_pipeline_dry_run` dans `protocols/study1_analysis_pipeline.py`), et les vignettes bilingues de la section 8 portent le statut **`PENDING_AUTHOR_CLINICAL_VALIDATION_BEFORE_OSF_FREEZE`**.

---

## 1. Positionnement dans le Programme Empirique V2 → V3 *(harmonisé Étude 1 vs Étude 2)*

CARTOGRAFFECT `v3.1.0` repose sur un noyau formel certifié mécaniquement en Lean 4 (**8 modules normatifs, `162/183`, `87/183` `Classical.choice`, `0 sorry`, `0 native_decide`**) complété par trois extensions formelles vérifiées (`PredictiveEngineCanonical.lean`, `AllostaticKinetics.lean` Option A2-β, `TaxonomyVoieB246.lean` chaîne `11 ⊂ 86 ⊂ 246`), dont la cohérence déductive ne préjuge en rien de sa validité empirique (`V3 = 0`). Le programme empirique V2 → V3 se déploie en **trois études séquentielles à portes bloquantes** :

1. **Étude 1 (présent Stage 1 Registered Report — Porte structurale & situationnelle critique, $N_{\text{analysable}} \ge 600$, cohortes FR + EN) :** Soumet à falsification sévère l'architecture statique, géométrique, psychométrique et situationnelle de `v3.1.0` via **cinq tests bloquants** :
   - **Test 1A** : validité de construit de `Y` (Option 1A), distinction engagement attentionnel radial $r_1$ vs mobilisation allostatique transversale $A$ (**Arbitrage 2A**), comparaison aux modèles rivaux (`Russell 2D`, **`PAD 3D (V, A, D)`** avec échelle Dominance dédiée + ablation imbriquée **`(V, A, Y)`**, `Valence 1D`), symétrie accommodation vs maîtrise (`1A-iv`) et validité discriminante **`X` vs `V` par `HTMT < 0,85`** (**Arbitrage 3A**) ;
   - **Test 1B** : exposant libre $p$ sur la frontière de capacité $r_1 = 1$ (**`Calme (+1, −1, 2)` inclus**) contre $M_{L_2}$ et $M_{\text{free}}$ + $\text{Corr}(|X|, |Y|) < 0$ (P1) ;
   - **Test 1C** : bijection `2 × 2` de Rolls (`Z = 2`) confrontée au **mapping original de Rolls (2005, 2014, 2025)**, à `Valence 1D`, `Russell 2D` et `PAD 3D`, et loi contralatérale `L1–L4` (`25` paires uniques sans pseudoréplication FR+EN) contre l'inversion centrale pure `(-X, -Y)` ;
   - **Test 1D (rapatriement situationnel de P4-b)** : prédiction risquée `(+X faible, −Y fort)` à valence nette strictement positive (`V > 0`) confrontée au modèle additif ;
   - **Test 1E (rapatriement situationnel de P5a / P5b)** : médiation instrumentale depuis `Peur (−2, 0, 2)` séparant explicitement **`P5a` (`Peur + Y↑ → Colère`)** et **`P5b` (`Peur + Y↓` à `-X` constant → `Dégoût` contre l'hypothèse rivale `Tristesse / Impuissance`)**.
   *Tout verdict `REFUTED` sur l'un quelconque des tests 1A–1E déclenche la révision ou l'abandon formel du postulat concerné avant tout passage aux Études 2 et 3.*
2. **Étude 2 (Comportementale & psychophysiologique en laboratoire — post-Étude 1) :** Tâche comportementale dynamique orthogonale `2 × 2` (Volatilité × Contrôlabilité) couplée à la conductance cutanée (SCR) et à la variabilité de fréquence cardiaque (HRV), estimant les paramètres individuels $(\rho, p, \gamma_A, \chi, \beta)$ et la cinétique bi-échelle Option A2-β $(M_t, L_t)$, testant le volet **dynamique** de P4-a (chute brutale d'incertitude sur perte irrévocable non révisable) ainsi que la **réplication comportementale** en temps réel de P4-b et P5a/P5b.
3. **Étude 3 (EMA écologique sur 14 jours — post-Étude 2) :** Séries temporelles intensives en vie quotidienne sur `CANON86` testant P2 (instabilité axiale asymétrique Option 3b restreinte à `Peur` et `Tristesse`, normalisation exacte par probabilité marginale d'occupation ; `Joie` et `Courage` relaxant vers `Veille`) et P3 (persistance accrue et moindre révision le long de la profondeur continue $Z \in [0, 5]$).

---

## 2. Hypothèses Sévères, Arbitrages `1A–3A` et Critères de Réfutation *a priori*

Aucune clause d'immunisation *ad hoc* n'est admise : **aucun sous-ensemble de stimuli ou de participants ne peut être exclu *post hoc***. Chaque modèle hiérarchique est ajusté en **NumPyro + JAX** et évalué par **vrai PSIS-LOO hors-échantillon (Leave-One-Participant-Out via `arviz.loo`, diagnostic obligatoire $\max \hat{k} < 0,7$)**, `arviz.compare` (stacking weights) et **Facteurs de Bayes exacts** (JZS pour contrastes appariés/univariés, Beta-Binomial directionnel pour cellules catégorielles, **Bridge Sampling** de Meng & Wong, 1996 pour les modèles gaussiens hiérarchiques — **zéro BIC naïf**).

> **Note de désambiguïsation 3A révisée (Lot 4 — portée transversale de la rigidité) :** Les intitulés **`Attente Certaine (A+)`** et **`Attente Incertaine (A−)`** sont conservés sur toutes les strates. Dans son fonctionnement ajusté, **`Attente Certaine (A+)`** désigne une **sécurité épistémique autorisant la révision** du modèle génératif face aux écarts de prédiction ; la **rigidité demeure transversale** et peut tout aussi bien verrouiller `A−` dans le refus de mise à jour que dévoyer `A+` en **croyance aveugle** ou en **révision défensive** (banalisation ou évitement expérientiel visant l'apaisement immédiat plutôt que l'exactitude épistémique ; Hayes et al., 1996 ; Sykes & Matza, 1957).

### 2.1. Test 1A — Validité de construit de `Y`, découplage `r₁` vs `A` (`2A`), modèles rivaux (`Russell 2D`, `PAD 3D`, `Valence 1D`), `1A-iv` et `HTMT` (`3A`)

- **Matériel aligné `1A` (`110` repères `Z = 2..5` issus de `Cartograffect/TaxonomyVoieB246.lean` & Tableau 1b) :**
  - `4` centres opérateurs (`Anticipation`, `Émoi`, `Réserve`, `Recul` ; $r_1 = 0$) ;
  - `8` prototypes canoniques `Z = 2` (`CANON86`, tous $r_1 = 1$, dont **`Calme (+1, −1, 2)`** classé sur le périmètre $r_1 = 1$ à mobilisation $A$ basse) ;
  - `48` repères Bloc A `Z = 3..5` (`24` `CANON86` à $r_1 = 1$ + `24` `DYAD_R` à $r_1 = 1/2$, ex. `Audace`, `Crispation`, `Relaxation`, `Passion`, `Mélancolie`, `Désabusement`) ;
  - `48` repères Bloc B `Z = 3..5` (`L1–L4`, tous $r_1 = 1$ : `40` `CANON86` + `8` `DYAD_T` `1/2` en `Z = 3`, incluant `Haine (−2,+4,4) ↔ Affection (+4,−2,4)`, `Rancœur (−4,+2,4) ↔ Attendrissement (+2,−4,4)` et `Détachement (−6,−2,5)` en Q3 négatif) + la paire emblématique `DYAD_T (3/4)` `Z = 4 L2` citée au Tableau 1b : **`Sérénité (+3/4, +21/4, 4) ↔ Angoisse (−21/4, −3/4, 4)`** (`25` paires latérales uniques).
- **Échelles visuelles analogiques (VAS) natives (zéro échelle ordinale 1–7) :**
  1. **`rating_X` (Attente / révisabilité épistémique, VAS `-100` à `+100`)** — *normalisée sur `[-1, +1]`* ;
  2. **`rating_Y` (Contrôlabilité instrumentale stricte, VAS `-100` à `+100`)** — *normalisée sur `[-1, +1]`* ;
  3. **`rating_A` (Mobilisation allostatique / activation perçue, VAS `0` à `100`)** — *normalisée sur `[0, 1]`, qualifiant transversalement l'amplitude de mobilisation allostatique de la trajectoire (`allostaticMobilization` A1 / `(M_t, L_t)` A2-β), sans coordonnée spatiale supplémentaire* ;
  4. **`rating_V` (Tonalité hédonique / valence, VAS `-100` à `+100`)** — *normalisée sur `[-1, +1]`* ;
  5. **`rating_D` (PAD Dominance dédiée, VAS `-100` à `+100`)** — *Option A validée : curseur adapté de Mehrabian & Russell (1974) / SAM (Bradley & Lang, 1994), ancré « Submergé / contrôlé par la situation » à « Dominant / maître de soi / autonome », permettant la comparaison directe au **PAD canonique indépendant `(V, A, D)`** en complément de l'ablation imbriquée **`(V, A, Y)`*** ;
  6. **Sous-bloc multi-indicateurs HTMT (`8` items stratifiés/participant) :** 3 indicateurs VAS courts pour `X` (`rating_X1` révisabilité, `rating_X2` ouverture épistémique, `rating_X3` sécurité d'ajustement 3A) et 3 pour `V` (`rating_V1` tonalité hédonique, `rating_V2` plaisir–déplaisir, `rating_V3` attractivité affective).
- **Six sous-critères tous raccordés au verdict `1A` :**
  - **1A-i (`Y` agentique vs aversif faible contrôle) :** $d_z \ge 0{,}50$, IC 95 % $> 0$, $\text{BF}_{10} > 10$ *(réfuté si $d_z < 0{,}30$, IC 95 % incluant `0`, ou $\text{BF}_{01} > 10$)*.
  - **1A-ii-a (`2A` révisé — Engagement attentionnel radial $r_1$ sur Bloc A `Z = 3..5`) :** $r_{1,\text{emp}} = |x| + |y|$ est supérieur sur `CANON86` ($r_1 = 1$) que sur `DYAD_R` ($r_1 = 1/2$) ($d_z \ge 0{,}40$, $\text{BF}_{10} > 10$) et le modèle hiérarchique surface remplie bat l'anneau plat en `arviz.loo` ($\Delta\text{ELPD} > 2\,\text{SE}$) *(réfuté si $d_z < 0{,}20$, $\text{BF}_{01} > 10$, ou $\Delta\text{ELPD} < -2\,\text{SE}$)*.
  - **1A-ii-b (`2A` révisé — Découplage $r_1$ vs mobilisation allostatique transversale $A$) :** $|r(r_{1,\text{emp}}, A)| \le 0{,}70$ au niveau essai et centroïdes d'items *(réfuté si $> 0{,}70$)*. Audit descriptif des dissociations clés (`Calme`, `Paix`, `Sérénité`, `Acceptation`, `Tranquillité`, `Patience` à $r_1 = 1, A$ bas vs `Passion`, `Exubérance`, `Ardeur`, `Audace`, `Crispation`, `Vexation` à $r_1 = 1/2, A$ modéré/haut).
  - **1A-iii (Orthogonalité `Y/A` & modèles rivaux sur les 9 secteurs fonctionnels) :** $|r(Y, A)| \le 0{,}70$ (essai & centroïdes) **ET** victoire `arviz.loo` ($\Delta\text{ELPD} > 2\,\text{SE}$) de **`CARTO_3D (X, Y, A)`** contre **`Russell 2D (V, A)`**, **`PAD 3D (V, A, Y)`**, **`PAD 3D (V, A, D)`** et **`Valence 1D (V)`** *(réfuté si $|r| > 0{,}70$ ou si l'un quelconque des rivaux bat `CARTO_3D` de $> 2\,\text{SE}$)*.
  - **1A-iv (Symétrie d'accommodation sur `Q4`, raccordée au verdict) :** `Y(maîtrise) > Y(accommodation)` ($d_z \ge 0{,}50, \text{BF}_{10} > 10$ ; réfuté si $d_z < 0{,}30$, IC 95 % $\le 0$, ou $\text{BF}_{01} > 10$) **ET** valence nette positive sur `Q4` ($\bar{V} > 0$, IC 95 % $> 0$, $\text{BF}_{10} > 10$ ; réfuté si $\bar{V} \le 0$ ou $\text{BF}_{01} > 10$).
  - **3A-HTMT (Validité discriminante `X` vs `V`, raccordée au verdict) :** **`HTMT < 0,85`** (Henseler et al., 2015 ; et diagnostic `HTMT2`, Roemer et al., 2021) avec borne supérieure d'IC 95 % cluster-bootstrap participant $< 0{,}85$ *(réfuté si $\text{HTMT} \ge 0{,}85$)*.

### 2.2. Test 1B — Exposant libre $p$ sur la frontière de capacité $r_1 = 1$ (**`Calme` inclus**, P1)

Sur l'ensemble des observations de périmètre `radial_tier == "perimeter_r1_1"` (`82` items uniques `Z = 2..5`, **`Calme (+1, −1, 2)` explicitement inclus**, zéro empilement FR+EN), quatre modèles hiérarchiques NumPyro (marginalisation exacte Woodbury participant + effet aléatoire `item_id` partagé + indicateur `cohort`) prédisent le rayon euclidien observable $r_2(\theta) = \sqrt{x^2 + y^2}$ :
1. **`M_Lp` (exposant libre $p$) :** $\log p \sim \mathcal{N}_{\text{tronq}}(\log\sqrt{2}, 0{,}45^2;\, [\log 0{,}55, \log 3{,}20])$ ;
2. **`M_L1` (`p = 1`, CARTOGRAFFECT)** ;
3. **`M_L2` (`p = 2`, Russell, 1980)** ;
4. **`M_free` ($r_2 = b_0 + b_1\sin(2\theta)$, $b_1 \ge 0$, absence de contrainte budgétaire radiale)**.

- **Corroboration (double victoire obligatoire) :** $\hat{p} \in [0{,}80, 1{,}35]$ (ICr 95 % $< 1{,}70$) **ET** $\text{Corr}(|X|, |Y|) < 0$ (sur items uniques) **ET** **`M_L1` bat `M_L2` ET `M_free`** à la fois en `arviz.loo` ($\Delta\text{ELPD} > 2\,\text{SE}$) et en Bridge Sampling ($\text{BF}_{10} > 10$ contre chacun des deux).
- **Abandon / Réfutation explicite de $L_1$ :** $\hat{p} \ge 1{,}70$ **OU** $\text{Corr}(|X|, |Y|) \ge 0$ **OU** victoire de `M_L2` ou `M_free` en `arviz.loo` ($\Delta\text{ELPD} < -2\,\text{SE}$) **OU** $\text{BF}_{01} > 10$ en faveur de `M_L2` ou `M_free`.

### 2.3. Test 1C — Bijection `2 × 2` de Rolls (`Z = 2`) & échange contralatéral `L1–L4`

#### Volet 1C-i — Bijection `2 × 2` de Rolls (`Z = 2`, 2 variantes parallèles / cellule)
- Scénarios verbatim non lexicalisés (§8.1) opérationnalisant les 4 contingences de stimuli de **Rolls (2005, 2014, 2025)** (rigoureusement dissociées de Skinner, 1953 : `Pun−` décrit la cessation externe autonome d'une contrainte sous `-Y`, jamais un évitement actif `R−`).
- **Modèles rivaux confrontés en `arviz.loo` hiérarchique (quadrature Gauss-Hermite 11 points sur les 8 prototypes `Z = 2`) :**
  1. **`M_CARTO_Rolls` :** `Rew+ → Désir`, `Rew− → Colère`, `Pun+ → Dégoût`, `Pun− → Calme` ;
  2. **`M_Rolls_Original` (Rolls, 2005, 2014, 2025) :** `Rew+ → Joie/Désir`, `Rew− → Colère/Tristesse`, **`Pun+ → Peur`**, `Pun− → Calme` (avec contrastes diagnostiques explicites `Pun+: Dégoût vs Peur` et `Rew−: Colère vs Tristesse`) ;
  3. **`M_Valence_1D`** (fusionne `Rew+/Pun−` vs `Rew−/Pun+`) ;
  4. **`M_Russell_2D (V, A)`** ;
  5. **`M_PAD_3D_VAD (V, A, D)`**.
- **Corroboration :** **4/4 cellules top-1 ET $\text{BF}_{10} > 10$ sur 4/4 cellules** (raccordé au verdict) **ET** victoire `arviz.loo` ($\Delta\text{ELPD} > 2\,\text{SE}$) contre `M_Rolls_Original`, `M_Valence_1D` et `M_Russell_2D`. **Réfutation :** échec top-1 ou $\text{BF}_{01} > 10$ sur une seule cellule, ou victoire d'un rival en `arviz.loo`.

#### Volet 1C-ii — Loi contralatérale des `25` paires latérales uniques `L1–L4` *(zéro pseudoréplication FR+EN)*
- Chaque observation du pôle `second` est prédite en **leave-participant-out strict** à partir du centroïde du pôle `first` sous `M_contralateral` `(-sgn(x1)|y1|, -sgn(y1)|x1|)` vs **inversion centrale pure `(-x1, -y1)`** (Woodbury participant + `pair_group_id` aléatoire + Bridge Sampling).
- **Corroboration :** $r_{\Delta\text{dom}} > 0{,}50$, victoire `arviz.loo` ($\Delta\text{ELPD} > 2\,\text{SE}$) et Bridge Sampling ($\text{BF}_{10} > 10$). **Réfutation :** $r_{\Delta\text{dom}} \le 0$, victoire de l'inversion centrale pure, ou $\text{BF}_{01} > 10$.
- Audit descriptif du découplage de $A$ (`Fierté/Honte` iso-énergétiques vs `Sérénité/Angoisse`, `Paix/Tourment`, `Colère/Calme` asymétriques).

### 2.4. Test 1D — Prédiction risquée P4-b (`(+X faible, −Y fort) → V > 0` vs modèle additif)

- Chaque participant évalue **3 vignettes verbatim** (§8.2) : les 2 cibles `P4b_target_A/B` (`+X faible, −Y fort`) + 1 vignette de calibrage (`P4b_ctrl_neg` ou `P4b_ctrl_pos`).
- **Contrôle de manipulation pré-enregistré sur `P4b_target` :** $0 < \bar{X} \le 0{,}45$, $\bar{Y} \le -0{,}45$, et $|\bar{Y}| > |\bar{X}|$.
- **Comparaison hiérarchique `arviz.loo` (Woodbury + `scenario_id` aléatoire) :**
  - **`M_CARTO_lexicographic` :** $\mu_V = b_0 + b_{\text{sign}}\tanh(k X) + b_X X + b_{Y,0}\operatorname{sech}^2(k X) Y$ ;
  - **`M_additive` :** $\mu_V = b_0 + b_X X + b_Y Y$ ($b_X, b_Y > 0$).
- **Corroboration :** contrôle manipulation validé, $\bar{V} > +0{,}10$ (IC 95 % $> 0$, JZS $\text{BF}_{10} > 10$) et victoire `M_CARTO_lexicographic` ($\Delta\text{ELPD} > 2\,\text{SE}$). **Réfutation :** échec manipulation, $\bar{V} \le 0$, IC 95 % $\le 0$, $\text{BF}_{01} > 10$, ou victoire de `M_additive`.

### 2.5. Test 1E — Médiation instrumentale P5a & P5b séparés depuis `Peur (−2, 0, 2)`

- Chaque participant évalue **2 paires Temps 1 → Temps 2** issues de 2 amorces distinctes (§8.3) : `P5a_Y_up` (`-X` constant, `+Y↑`) et `P5b_Y_down` (`-X` constant, `-Y↓`, exposition aversive maintenue).
- **Contrôles de manipulation :** $Y(\text{P5a}) > Y(\text{P5b})$ ($d_z \ge 0{,}50, \text{BF}_{10} > 10$) et $\bar{X} < -0{,}20$ dans les deux conditions.
- **`P5a` (verdict séparé) :** `Colère` top-1 devant le 2e choix, $\text{BF}_{10} > 10$, et $P(\text{Colère} \mid \text{P5a}) > P(\text{Colère} \mid \text{P5b})$.
- **`P5b` (verdict séparé vs `Tristesse / Impuissance`) :** `Dégoût` top-1 devant le 2e choix et spécifiquement devant `Tristesse` ($\text{BF}_{10} > 10$), **ET** victoire `arviz.loo` (GH11) de `M_CARTO_P5` (`P5a → Colère`, `P5b → Dégoût`) contre **`M_Rival_P5_Tristesse`** (`P5a → Colère`, `P5b → Tristesse`) et `M_Null_P5` ($\Delta\text{ELPD} > 2\,\text{SE}$).
- **Verdict `1E` :** `REFUTED` si `P5a` **ou** `P5b` est réfuté ; `CORROBORATED` **ssi `P5a` et `P5b` sont tous deux corroborés**.

---

## 3. Plan d'Échantillonnage, Puissance Formelle & Charge de Passation

- **Échantillon cible :** $N_{\text{brut}} = 660$ (`330` FR + `330` EN) afin de garantir **$N_{\text{analysable}} \ge 600$** ($\ge 300$ FR + $\ge 300$ EN) après ~8–9 % d'exclusions QC pré-enregistrées.
- **Budget de passation détaillé (~15 min médian) :**
  1. Consentement, consignes et calibrage visuel des curseurs VAS (`~1,5 min`) ;
  2. **24 repères Tableau 1b** (BIBD stratifié : `16` périmètre + `7` intérieur + `1` centre ; **~131 évaluations/item sur $N = 600$**) : `16` items standards sur 5 VAS (`X, Y, A, V, D`, ~15 s/item = `4,0 min`) + **`8` items du sous-bloc HTMT** sur 10 VAS (`X1–X3, V1–V3, Y, A, D`, ~28 s/item = `3,7 min`) ;
  3. **4 scénarios Rolls `2 × 2`** (1 tiré aléatoirement parmi 2 variantes par cellule ; choix forcé 8 prototypes + 5 VAS, `~2,4 min`) ;
  4. **3 scénarios P4-b** (`2` cibles + `1` calibrage ; 5 VAS, `~1,5 min`) ;
  5. **2 séquences P5** (`P5a` + `P5b` sur amorces distinctes ; T1 2 VAS + T2 choix forcé & 5 VAS, `~1,5 min`) ;
  6. **4 contrôles d'attention explicites** insérés aléatoirement (`~0,4 min`).
  *Total estimé : **~15,0 min** (~25 % sous le plafond de fatigue cognitive en ligne de 20 min).*

| Cible statistique | SESOI | Puissance (`n = 300`, $\alpha = 0{,}01$) | Puissance (`N = 600`, $\alpha = 0{,}01$) | BFDA $P(\text{BF}_{10} > 10 \mid H_1)$ | BFDA $P(\text{BF}_{01} > 10 \mid H_0)$ |
|:---|:---|:---:|:---:|:---:|:---:|
| **1A-i : Contraste `Y`** | $d_z = 0{,}30$ | $> 0{,}99$ | $> 0{,}999$ | $> 0{,}999$ | $> 0{,}95$ |
| **1A-ii-a : Contraste $r_1$ Bloc A (`2A`)** | $d_z = 0{,}25$ | $0{,}95$ | $> 0{,}999$ | $> 0{,}99$ | $> 0{,}94$ |
| **1A-iv : Accommodation vs maîtrise** | $d_z = 0{,}30$ / $V > 0$ | $> 0{,}99$ | $> 0{,}999$ | $> 0{,}99$ | $> 0{,}95$ |
| **3A-HTMT : `X` vs `V`** (`~4 800` lignes HTMT) | $\Delta\text{HTMT} = 0{,}10$ | $> 0{,}99$ | $> 0{,}999$ | — | — |
| **1B : Exposant libre $p$ (`Calme` inclus)** | $\Delta p = 0{,}40$ | $> 0{,}98$ | $> 0{,}999$ | $> 0{,}99$ | $> 0{,}96$ |
| **1C-i : Rolls `2 × 2` (4/4 cellules)** | $\Delta p_{\text{acc}} = 0{,}12$ | $0{,}96$ | $> 0{,}999$ | $> 0{,}99$ | $> 0{,}95$ |
| **1C-ii : Échange `L1–L4` (`25` paires uniques)** | $\Delta\text{RMSE} \ge 0{,}10$ | $> 0{,}95$ | $> 0{,}99$ | $> 0{,}98$ | $> 0{,}95$ |
| **1D : P4-b `(+X faible, −Y fort)`** | $V > +0{,}10$ ($d_z = 0{,}25$) | $0{,}95$ | $> 0{,}999$ | $> 0{,}99$ | $> 0{,}95$ |
| **1E : P5a & P5b (`Dégoût` vs `Tristesse`)** | $\Delta p_{\text{acc}} = 0{,}12$ | $0{,}96$ | $> 0{,}999$ | $> 0{,}99$ | $> 0{,}95$ |

---

## 4. Contrôle Qualité (4 Filtres VAS) & Invariance Linguistique FR/EN

1. **4 filtres QC pré-enregistrés (appliqués en aveugle avant toute inférence, décomptes rapportés individuellement) :**
   - **Attention checks :** exclusion si $\ge 2/4$ échecs ;
   - **Speeders :** exclusion si temps total $< 40\%$ de la **médiane de sa cohorte** (FR et EN calculées séparément) ;
   - **Données manquantes :** exclusion si taux de NA $> 20\%$ sur les variables VAS assignées *(les participants avec $0 < \text{NA} \le 20\%$ sont **conservés** et analysés sur leurs observations présentes, sans suppression listwise)* ;
   - **Straight-lining calibré sur VAS `[-100, +100]` :** exclusion si $\text{SD}(\text{rating\_X}) < 5{,}0$ **ET** $\text{SD}(\text{rating\_Y}) < 5{,}0$ (`< 2,5 %` de l'étendue bipolaire de `200` points).
2. **Suppression de la pseudoréplication FR+EN & invariance structurale :** Aucun centroïde `(cohort, item_id)` n'est empilé comme item indépendant. L'analyse poolée modélise `item_id` partagé + `cohort` en effet fixe. Les **5 tests (1A–1E)** sont ensuite **répliqués séparément dans FR ($n \ge 300$) et EN ($n \ge 300$)**. L'invariance structurale est évaluée par **congruence de Tucker ($\phi \ge 0{,}90$ par axe `X, Y, A, V` et globale ; Lorenzo-Seva & ten Berge, 2006)** et **Procrustes orthogonal** (disparité $m^2$, $r_{\text{Proc}} = \sqrt{1 - m^2}$, identification des 5 items les plus divergents).

---

## 5. Spécification Bayésienne Hiérarchique (`NumPyro + JAX + ArviZ 1.3.0`) & Study Design Table

- **Deux profils CLI configurables (`protocols/study1_analysis_pipeline.py`) :**
  - `--profile full` *(défaut pour données empiriques gelées OSF)* : `4` chaînes NUTS, `1 000` warmup + `1 000` tirages (`4 000` postérieurs), `max_tree_depth = 10`, `B = 2 000` bootstrap HTMT, `4 000` tirages Bridge Sampling, quadrature de Gauss-Hermite à **`11` points**.
  - `--profile fast` *(défaut pour `--dry-run` et tests unitaires)* : `2` chaînes vectorisées, `150` warmup + `250` tirages (`500` postérieurs), `max_tree_depth = 5`, `B = 300` bootstrap HTMT, `600` tirages Bridge Sampling, quadrature de Gauss-Hermite à **`3` points** (ordre 5 exact pour $u_s \sim \mathcal{N}(0, \tau_s^2)$) sur tous les modèles **`1C-i`** (*template*, `Russell`, `PAD`, avec prior faiblement informatif $W \sim \mathcal{N}(0, 1)$) et **`1E`** ; le modèle multinomial groupé par participant `Q = 1` préconditionné par Hessienne analytique softmax au MAP (`50` warmup + `200` tirages, `max_tree_depth = 3`) est employé uniquement sur les modèles à 9 classes `1A-iii` en `fast`, tandis que `--profile full` (données empiriques OSF) emploie la quadrature de Gauss-Hermite à **`11` points** sur 100 % des modèles catégoriels (`1A-iii`, `1C-i`, `1E`).
- **Vrai PSIS-LOO (`arviz.loo`, $\max \hat{k} < 0,7$) :** Conformément à Merkle et al. (2019), les effets aléatoires sont marginalisés exactement avant évaluation de la log-vraisemblance :
  - **Leave-One-Item-Out exact par statistiques suffisantes Woodbury** avec prior faiblement informatif évitant zéro `Gamma(2, 25)` sur $\tau_{\text{item}}$ (Chung et al., 2013) pour `1A-ii-a` et `1B` (angle empirique non circulaire de centroïde d'item $\theta_i = \operatorname{atan2}(|\bar{y}_i|, |\bar{x}_i|)$, zéro coordonnée théorique utilisée) ;
  - **Leave-One-Participant-Out exact par Woodbury** pour `1C-ii` (statistiques suffisantes des résidus) et `1D`, et par **quadrature de Gauss-Hermite** (`11` points en `full`, `3` points en `fast`) pour les modèles catégoriels hiérarchiques `1A-iii`, `1C-i` et `1E`.
  Les modèles multinomiaux `1A-iii` et `1C-i` (`Russell`, `PAD`) utilisent en outre un **préconditionnement affine exact par Hessienne analytique softmax au MAP** (L-BFGS-B + décomposition spectrale) préservant strictement la postérieure exacte, ainsi qu'une mise en cache `@jax.jit` (tableaux paddés statiques) évitant toute recompilation XLA. Le diagnostic `khat_ok` (`max_pareto_k < 0,7`) est vérifié sur 100 % des modèles et raccordé au verdict global.
- **Verdict global sans angle mort :** `REFUTED` si au moins 1 test parmi `1A–1E` est `REFUTED` ; `CORROBORATED` **ssi 5/5 tests sont `CORROBORATED`** **ET** invariance FR/EN ($\phi \ge 0{,}90$) **ET** 100 % des modèles PSIS-LOO ont $\hat{k} < 0,7$ ; sinon `INCONCLUSIVE`.

| Test | Question | Modèles rivaux explicites | Critère corroboration | Critère réfutation |
|:---|:---|:---|:---|:---|
| **1A + 3A** | Option 1A, `2A` ($r_1$ vs $A$), `1A-iv`, `HTMT` | Anneau plat, `Russell 2D`, `PAD 3D (V,A,D)`, `PAD 3D (V,A,Y)`, `Valence 1D` | 6/6 sous-critères corroborés + victoire LOO sur tous les rivaux + `HTMT < 0,85` (IC sup `< 0,85`) | Échec d'un seul sous-critère, rival battant `CARTO_3D`, $|r| > 0{,}70$, `1A-iv` échoue, ou `HTMT >= 0,85` |
| **1B (P1)** | Frontière $r_1 = 1$ (`Calme` inclus) | `M_L2` ($p = 2$), `M_free` ($b_1 \ge 0$) | $\hat{p} \in [0{,}80, 1{,}35]$, ICr $< 1{,}70$, $\text{Corr}(|X|,|Y|) < 0$, **double victoire** LOO + BF vs `L2` et `M_free` | $\hat{p} \ge 1{,}70$, $\text{Corr} \ge 0$, défaite LOO ou $\text{BF}_{01} > 10$ vs `L2` ou `M_free` |
| **1C** | Rolls `2×2` (`Z=2`) + échange `L1–L4` | **`Rolls original (2005, 2014, 2025)`**, `Valence 1D`, `Russell 2D`, `PAD 3D`, **inversion centrale `(-X,-Y)`** | 4/4 top-1 **ET** $\text{BF}_{10} > 10$ (4/4) + victoire LOO vs rivaux + $r_{\Delta\text{dom}} > 0{,}50$ + victoire LOO/BF vs `(-X,-Y)` | Échec 1 cellule, victoire d'un rival, $r_{\Delta\text{dom}} \le 0$, ou victoire `(-X,-Y)` |
| **1D (P4-b)** | `(+X faible, −Y fort) → V > 0` | Modèle additif ($\beta_X, \beta_Y > 0$) | Manipulation OK, $\bar{V} > +0{,}10$, $\text{BF}_{10} > 10$, victoire LOO `M_CARTO_lexicographic` | Échec manipulation, $\bar{V} \le 0$, $\text{BF}_{01} > 10$, ou victoire modèle additif |
| **1E (P5a/b)** | `Peur + Y↑ → Colère` & `Y↓ → Dégoût` | **`M_Rival_P5_Tristesse`**, `M_Null_P5` | Manipulation OK, `P5a` **ET** `P5b` corroborés ($\text{BF}_{10} > 10$ `Dégoût` vs `Tristesse` + victoire LOO) | Échec manipulation, `P5a` ou `P5b` réfuté, ou victoire `Tristesse` |

---

## 6. Vérification Technique Pré-Gel OSF (`pilot_pipeline_dry_run`, `V3 = 0`)

Avant tout gel OSF (`https://osf.io/z89sg`) et avant toute collecte humaine (`V3 = 0`), le double dry-run hiérarchique (`python protocols/study1_analysis_pipeline.py --dry-run --profile fast`, `N_brut = 660`) vérifie :
1. **Monde `cartograffect_v3`** → **`overall_study1_verdict = CORROBORATED`** (5/5 tests `1A–1E` corroborés en poolé, FR séparé et EN séparé ; `HTMT < 0,85` ; Tucker $\phi \ge 0,90$ ; 100 % des modèles `arviz.loo` à `k̂ < 0,7`) ;
2. **Monde `rival_world`** (Russell $L_2$, anneau plat, couplage `Y/A`, `X ≡ V`, inversion centrale pure, mapping Rolls original `Pun+ → Peur`, modèle additif P4-b, bifurcation P5b `Tristesse`) → **`overall_study1_verdict = REFUTED`** (5/5 tests `1A–1E` réfutés en poolé, FR séparé et EN séparé ; 100 % des modèles `arviz.loo` à `k̂ < 0,7`).

**Résultats vérifiés du double dry-run (`epistemic_status = pilot_pipeline_dry_run`, `V3 = 0`, `N_brut = 660`, `--profile fast`, `runtime = 487,89 s`) :**
*Environnement : Python `3.15.2` · NumPy `2.5.4` · SciPy `1.18.1` · Pandas `3.1.0` · JAX `0.12.0.1` · NumPyro `0.22.0` · ArviZ `1.3.0` (`138` modèles hiérarchiques PSIS-LOO, **`0`** modèle $\ge 0{,}70$).*

| Métrique / Test | Monde `cartograffect_v3` (`V3 = 0`) | Monde `rival_world` (`V3 = 0`) |
|:---|:---|:---|
| **QC 4 filtres (`N_analysés / 660`)** | `612` (`301` FR / `311` EN ; excl. : `20` att., `12` speed., `6` NA, `10` straight-line) | `609` (`306` FR / `303` EN ; excl. : `20` att., `13` speed., `8` NA, `10` straight-line) |
| **Invariance FR/EN** | Tucker $\phi = 0{,}9970$ (`X/Y/A/V/D` $\ge 0{,}9844$), Procrustes $r = 0{,}9982$ (**PASS**) | Tucker $\phi = 0{,}9992$, Procrustes $r = 0{,}9990$ (**PASS**) |
| **1A + 3A-HTMT** | **`CORROBORATED`** : $d_{z,Y} = 5{,}02$, $d_{z,r_1} = 3{,}66$ ($\Delta\text{ELPD} = +79{,}5$, $z = +30{,}5$), $r(r_1,A) = 0{,}130$, $r(Y,A) = 0{,}251$ ; `CARTO` bat `Russell 2D` ($+13\,421$), `PAD (V,A,Y)` ($+4\,569$), `PAD (V,A,D)` ($+5\,573$), `Valence 1D` ($+16\,271$) ; `1A-iv` $\bar{V} = +0{,}230$ (`BF10 > 10^12`) ; **`HTMT = 0,5695` IC 95 % `[0,5517, 0,5879]`** | **`REFUTED`** : $r(Y,A) = 0{,}826$ (`0,975` items) ; `PAD (V,A,Y)` ($-842$) et `PAD (V,A,D)` ($-800$) battent `CARTO` ; `1A-iv` $\bar{V} = -0{,}053$ ; **`HTMT = 0,9939` IC 95 % `[0,9907, 0,9970]`** |
| **1B (P1, `Calme` inclus, `82` items)** | **`CORROBORATED`** : $\hat{p} = 1{,}082$ ICr 95 % `[1,060, 1,105]`, `Corr = -0,996` ; `L1 - L2`: $\Delta\text{ELPD} = +108{,}7$ ($z = +17{,}6$, $\text{BF}_{10} > 10^{12}$) ; `L1 - M_free`: $\Delta\text{ELPD} = +110{,}0$ ($z = +17{,}9$, $\text{BF}_{10} > 10^{12}$) | **`REFUTED`** : $\hat{p} = 2{,}129$ ICr 95 % `[2,078, 2,180]`, `Corr = -0,910` ; `L1 - L2`: $\Delta\text{ELPD} = -172{,}9$ ($z = -22{,}6$, $\text{BF}_{01} > 10^{12}$) ; `L1 - M_free`: $\Delta\text{ELPD} = -183{,}1$ ($z = -25{,}4$, $\text{BF}_{01} > 10^{12}$) |
| **1C-i (Rolls `2×2`)** | **`CORROBORATED`** : 4/4 top-1 (`Rew+` `73,4%`, `Rew-` `77,8%`, `Pun+` `74,4%`, `Pun-` `77,0%`, tous $\text{BF}_{10} > 10^{12}$) ; `CARTO - RollsOrig` $\Delta\text{ELPD} = +622{,}8$ ($z = +16{,}9$) ; bat `Valence 1D` ($+1\,155$), `Russell 2D` ($+640$), `PAD 3D` ($+159$) | **`REFUTED`** : 1/4 top-1 (`Rew+` `26,9%`, `Rew-` `30,9%`, `Pun+` `15,8%`, `Pun-` `55,5%`) ; `CARTO - RollsOrig` $\Delta\text{ELPD} = -752{,}2$ ($z = -19{,}4$) |
| **1C-ii (`L1–L4`, `25` paires)** | **`CORROBORATED`** : $r_{\Delta\text{dom}} = +0{,}999$, `RMSE = 0,022` vs `0,512`, $\Delta\text{ELPD} = +7\,671{,}7$ ($z = +60{,}4$, $\text{BF}_{10} > 10^{12}$) | **`REFUTED`** : $r_{\Delta\text{dom}} = -0{,}999$, `RMSE = 0,888` vs `0,863`, $\Delta\text{ELPD} = -183{,}0$ ($z = -6{,}5$, $\text{BF}_{01} > 10^{12}$) |
| **1D (P4-b)** | **`CORROBORATED`** : manip OK (`X=+0,229, Y=-0,787`), $\bar{V} = +0{,}307$ (`[+0,297, +0,316]`, $\text{BF}_{10} > 10^{12}$), $\Delta\text{ELPD} = +28{,}2$ ($z = +3{,}11$) | **`REFUTED`** : $\bar{V} = -0{,}394$ (`[-0,404, -0,385]`), $\Delta\text{ELPD} = -11{,}2$ ($z = -1{,}65$) |
| **1E (P5a & P5b)** | **`CORROBORATED`** : `P5a` `Colère` `77,5%` (`CORROBORATED`), `P5b` `Dégoût` `67,7%` vs `Tristesse` `15,4%` ($\text{BF}_{10} > 10^{12}$, $\Delta\text{ELPD} = +143{,}4$, $z = +6{,}50$) | **`REFUTED`** : `P5a` `Colère` `78,0%` (`CORROBORATED`), `P5b` `Dégoût` `14,3%` vs `Tristesse` `70,1%` ($\Delta\text{ELPD} = -131{,}4$, $z = -6{,}15$, `REFUTED`) |
| **Réplications FR / EN** | **5/5 `CORROBORATED`** en `FR` et **5/5 `CORROBORATED`** en `EN` | **5/5 `REFUTED`** en `FR` et **5/5 `REFUTED`** en `EN` |
| **Diagnostic Pareto $\max \hat{k}$** | Poolé `0,5675` · FR `0,6030` · EN `0,5611` (**69/69 `< 0,70`**) | Poolé `0,4882` · FR `0,5252` · EN `0,4864` (**69/69 `< 0,70`**) |
| **Verdict global** | **`CORROBORATED`** | **`REFUTED`** |

---

## 7. Éthique, Science Ouverte, Transparence IA & Porte de Validation Clinique

- **Éthique et consentement :** Collecte anonyme auprès d'adultes majeurs consentants après approbation d'un comité d'éthique de la recherche (IRB / CER) ; rémunération équitable ($\ge 9{,}00$ £/h ou équivalent CAD/EUR).
- **Science ouverte (TOP Niveau 3 / FAIR4RS) :** Gel horodaté sur OSF (`https://osf.io/z89sg`) **exclusivement après validation clinique formelle des vignettes (§8) par l'auteur**. Données brutes anonymisées sous `CC-BY-4.0`, code et preuves sous `AGPL-3.0-or-later`.
- **Transparence IA :** L'auteur (Manuel Cabelguen, Ph. D., psychologue clinicien) assume intégralement la théorie, les hypothèses falsifiables, le plan expérimental et la validation clinique des vignettes ; des outils d'IA générative ont assisté l'implémentation logicielle du pipeline et la formalisation Lean 4, publiés intégralement pour audit indépendant.

---

## 8. Annexe — Scénarios verbatim non lexicalisés bilingues FR/EN *(EN ATTENTE DE VALIDATION CLINIQUE AVANT GEL OSF)*

> **Statut obligatoire avant gel OSF :** `validation_status = PENDING_AUTHOR_CLINICAL_VALIDATION_BEFORE_OSF_FREEZE` (`V3 = 0`).
> Ces 18 unités textuelles bilingues (36 textes FR/EN : 8 vignettes Rolls `2×2`, 4 scénarios P4-b, 2 amorces + 4 bifurcations P5) sont synchronisées caractère par caractère avec [`protocols/study1_vignettes.json`](./study1_vignettes.json) et contrôlées automatiquement (**0 mot d'émotion / 0 label Voie B `246`** dans `tests/test_study1_pipeline.py`, longueur 45–85 mots). Elles requièrent la **validation clinique formelle de l'auteur** avant tout gel OSF.

### 8.1. Bijection `2 × 2` de Rolls (`Z = 2`, 2 variantes parallèles par cellule)

#### `Rew+_A` — `Rew+` (CARTOGRAFFECT : `Désir` · Rolls original : `Joie / Désir`)

- **FR :** Un appel à projets annuel vient de s'ouvrir pour financer la réalisation d'un prototype matériel que vous préparez depuis plusieurs mois. Le dossier correspond exactement aux critères techniques que vous maîtrisez, la date limite vous laisse le temps de soumettre votre candidature et le formulaire d'envoi est désormais accessible sur votre écran. Un simple clic lance immédiatement votre dépôt.
- **EN :** An annual grant call has just opened to fund a hardware prototype you have been building for several months. Your proposal matches the exact technical specifications you know well, the deadline gives you ample time to apply, and the submission portal is open on your screen. One click immediately initiates your application.

#### `Rew+_B` — `Rew+` (CARTOGRAFFECT : `Désir` · Rolls original : `Joie / Désir`)

- **FR :** En passant devant la vitrine d'une librairie spécialisée, vous repérez l'unique exemplaire d'un manuel technique épuisé depuis longtemps et directement utile à votre travail en cours. Le magasin est encore ouvert, l'article figure bien en stock au tarif habituel et vous avez sur vous le moyen de paiement nécessaire. Il suffit de franchir la porte et de le demander au comptoir.
- **EN :** Walking past a specialty bookstore window, you spot the sole copy of a long-out-of-print technical manual directly useful to your current project. The shop is still open, the item sits on the shelf at its standard price, and you carry the required payment card. All it takes is stepping inside and bringing it to the counter.

#### `Rew-_A` — `Rew-` (CARTOGRAFFECT : `Colère` · Rolls original : `Colère / Tristesse`)

- **FR :** Après avoir validé tous les tests requis pour obtenir une prime annuelle inscrite dans votre contrat écrit, vous constatez sur le relevé mensuel que le versement prévu n'y figure pas. Aucun motif ne vous a été communiqué alors que le règlement est contractuellement dû. Vous avez sous les yeux le numéro direct du service comptable, la procédure interne de rectification et les pièces justificatives prêtes à être transmises.
- **EN :** After passing every requirement for an annual bonus written into your signed contract, you notice on the monthly statement that the promised payment is missing. No justification has been provided even though the sum is contractually owed. Right in front of you are the direct phone line to payroll, the formal correction form, and the signed supporting documents ready to send.

#### `Rew-_B` — `Rew-` (CARTOGRAFFECT : `Colère` · Rolls original : `Colère / Tristesse`)

- **FR :** Vous avez retenu et payé d'avance un créneau prioritaire dans un atelier communautaire pour terminer une fabrication avant demain matin. À votre arrivée, le responsable vous indique qu'il a attribué votre poste à quelqu'un d'autre sans vous prévenir. Votre reçu confirmé est affiché sur votre téléphone, le panneau d'horaires libres montre deux établis inutilisés et le gérant de l'établissement se tient juste derrière le comptoir.
- **EN :** You booked and prepaid a priority slot at a community workshop to finish a build before tomorrow morning. Upon arrival, the clerk informs you that your bench was reassigned to someone else without notice. Your confirmed receipt is displayed on your phone, the booking board shows two unused workbenches nearby, and the facility manager is standing right behind the counter.

#### `Pun+_A` — `Pun+` (CARTOGRAFFECT : `Dégoût` · Rolls original : `Peur`)

- **FR :** Au moment où vous débouchez une bouteille d'eau conservée dans un sac de transport, vous avalez une gorgée d'un liquide épais à l'odeur âcre et fermentée avant de réaliser qu'un résidu noirâtre tapisse le goulot. La saveur rance persiste contre votre palais dans une salle d'attente où les portes sont maintenues closes et sans aucun point d'eau ni mouchoir à portée immédiate.
- **EN :** Opening a water bottle stored in a travel bag, you swallow a mouthful of thick, sour, fermented liquid before noticing dark slime coating the rim. The rancid taste clings to the roof of your mouth inside a waiting area whose doors remain locked during maintenance, with no sink, water fountain, or napkin anywhere within reach.

#### `Pun+_B` — `Pun+` (CARTOGRAFFECT : `Dégoût` · Rolls original : `Peur`)

- **FR :** En vous asseyant dans le dernier compartiment d'un train bondé déjà parti, votre main et la manche de votre manteau s'appuient dans une flaque collante et odorante mêlant des restes alimentaires avariés dissimulés sous l'accoudoir. La rame est en pleine accélération entre deux gares éloignées, les toilettes sont signalées hors service et les passagers serrés vous empêchent de quitter votre siège.
- **EN :** Sitting down in the rear car of a packed moving train, your bare hand and coat sleeve press into a sticky, pungent puddle of spoiled food debris tucked beneath the armrest. The train is accelerating between two distant stations, the onboard restroom carries an out-of-order sign, and tightly crowded aisles prevent you from leaving your seat.

#### `Pun-_A` — `Pun-` (CARTOGRAFFECT : `Calme` · Rolls original : `Calme`)

- **FR :** Depuis deux heures, une sirène sonore stridente liée à un test municipal résonne dans votre rue et traverse vos fenêtres à double vitrage sans que vous disposiez du moindre moyen pour l'interrompre. Sans aucune intervention de votre part, le panneau de contrôle du quartier éteint soudainement le signal. Le bruit cesse complètement, le calendrier annoncé précise que l'essai est clos et vous actualisez simplement vos plans d'après-midi.
- **EN :** For two hours, a shrill municipal test siren has blasted along your street, penetrating your closed double-glazed windows while you hold no means whatsoever to switch it off. Without any action on your part, the city control system terminates the broadcast. The sound halts completely, the posted schedule states that the test has ended, and you simply update your afternoon agenda.

#### `Pun-_B` — `Pun-` (CARTOGRAFFECT : `Calme` · Rolls original : `Calme`)

- **FR :** Bloqué dans un train arrêté en rase campagne par une panne du réseau caténaire dont vous ignorez la durée, vous êtes contraint d'attendre assis dans la voiture sans aucune possibilité d'accélérer la réparation. Au bout de quarante minutes, sans démarche de votre part, l'opérateur annonce le rétablissement complet de la ligne. L'électricité revient, le convoi repart à vitesse régulière et vous ajustez votre heure d'arrivée prévue.
- **EN :** Halted in a stalled train in open countryside by an overhead electrical failure with no stated duration, you can only remain seated inside the car without any way to speed up repairs. Forty minutes later, without any step on your part, the rail operator announces that full line voltage has been restored. Lights steady, the train resumes cruising speed, and you adjust your expected arrival window.

### 8.2. Prédiction risquée P4-b (Test 1D — 2 cibles `(+X faible, −Y fort)` + 2 calibrages)

#### `P4b_target_A` — `P4b_target` (`weak_X_pos_strong_Y_neg`, attendu : `V > 0`)

- **FR :** Les archives municipales annoncent une modification mineure du règlement d'urbanisme confirmant que le petit sentier piétonnier situé derrière votre immeuble sera finalement maintenu en l'état pendant l'année, un détail pratique facile à intégrer dans vos trajets habituels. Parallèlement, la date de condamnation définitive du grand bassin extérieur par décision administrative irrévocable reste inchangée : aucune pétition, aucune démarche ni aucun recours citoyen ne permet de modifier ce chantier déjà voté.
- **EN :** City archives post a minor zoning update confirming that the small footpath behind your building will remain unchanged for the coming year, a modest detail easy to incorporate into your routine walks. At the same time, the permanent shutdown of the main outdoor pool under a final municipal mandate remains completely fixed: no petition, appeal, or resident action can alter that legally settled construction plan.

#### `P4b_target_B` — `P4b_target` (`weak_X_pos_strong_Y_neg`, attendu : `V > 0`)

- **FR :** À la suite d'une révision mineure du règlement météorologique national, les scientifiques publient un graphique légèrement plus lisible permettant de comprendre pourquoi les marées automnales de la côte ouest varient de deux centimètres selon les cycles lunaires. En revanche, l'événement d'érosion côtière qui emporte chaque hiver la falaise inhabitée demeure strictement hors de toute portée humaine : aucun ouvrage technique ni aucune intervention locale ne peut infléchir ce phénomène géologique.
- **EN :** Following a minor revision of the national weather dataset, researchers publish a slightly clearer chart explaining why autumn tides along the western shore shift by two centimeters across lunar cycles. Meanwhile, the seasonal coastal erosion wearing down the uninhabited cliff remains strictly beyond human reach: no engineering device or local intervention can alter or stop that geological process.

#### `P4b_ctrl_neg` — `P4b_ctrl_neg` (`weak_X_neg_strong_Y_neg`, attendu : `V < 0`)

- **FR :** Le relevé trimestriel de votre copropriété comporte une ligne comptable ambiguë dont l'intitulé ne correspond à aucune rubrique connue et que le syndic ne parvient pas encore à éclaircir. De plus, la coupure complète de l'ascenseur de l'immeuble imposée par l'arrêté municipal de conformité reste totalement verrouillée : aucun locataire ni aucun artisan local n'est autorisé à intervenir avant la fin de l'inspection administrative obligatoire.
- **EN :** Your building's quarterly ledger includes one ambiguous accounting entry whose label matches no known category and which the administrator cannot yet clarify. In addition, the complete shutdown of the building elevator mandated by a municipal compliance order remains fully locked: neither tenants nor local technicians are permitted to intervene until the mandatory regulatory inspection concludes.

#### `P4b_ctrl_pos` — `P4b_ctrl_pos` (`strong_X_pos_strong_Y_pos`, attendu : `V > 0`)

- **FR :** Le manuel de votre atelier vous livre une explication limpide et complète sur la méthode de réglage qui vous manquait pour calibrer vos outils avec exactitude. En outre, l'ensemble du matériel, les pièces de rechange et un créneau libre de deux heures sont disposés devant vous sur l'établi : vous disposez de toute la latitude nécessaire pour exécuter et finaliser immédiatement le montage complet.
- **EN :** Your workshop manual provides a crystal-clear, complete explanation of the calibration method you previously lacked to align your instruments precisely. Furthermore, every tool, spare component, and an uninterrupted two-hour bench slot sit ready in front of you: you hold full freedom and means to carry out and finish the entire assembly right away.

### 8.3. Médiation instrumentale P5a / P5b depuis `Peur` (Test 1E — 2 jeux parallèles)

#### `P5_setA` — Amorce Temps 1 (`-X` saillant, `Y ≈ 0`)

- **FR :** Alors que vous rentrez chez vous tard dans la soirée, le terminal de la porte d'entrée affiche un code d'erreur inhabituel qui n'apparaît dans aucun manuel, accompagné d'un bourdonnement intermittent provenant de la cloison électrique. À cet instant précis, vous ne savez pas encore si un disjoncteur peut être réarmé ni si l'installation est devenue totalement inaccessible.
- **EN :** Returning home late in the evening, the entry keypad displays an unusual error code absent from every manual, accompanied by an intermittent humming sound inside the electrical wall panel. At this exact moment, you do not yet know whether a breaker can be reset or whether the entire wiring system is completely sealed off.

#### `P5_setA` — Bifurcation Temps 2 `P5a_Y_up` (`+Y↑`, `-X` constant → `Colère`)

- **FR :** Le code d'erreur inhabituel et le bourdonnement persistent sans explication claire dans la cloison. Toutefois, vous constatez que la trappe du tableau électrique n'est pas verrouillée, que l'interrupteur principal est clairement identifié et qu'une lampe de poche ainsi qu'un levier de coupure manuelle se trouvent exactement à portée de votre main pour agir immédiatement sur le boîtier.
- **EN :** The unusual error code and humming persist inside the wall panel with no clear explanation. However, you notice that the breaker door is unlocked, the main disconnect switch is clearly labeled, and a flashlight plus manual cutoff lever sit directly within arm's reach so you can act on the panel right away.

#### `P5_setA` — Bifurcation Temps 2 `P5b_Y_down` (`-Y↓`, `-X` constant → `Dégoût` vs `Tristesse`)

- **FR :** Le code d'erreur inhabituel et le bourdonnement persistent sans explication claire dans la cloison, et une fumée âcre à odeur de plastique brûlé commence à suinter le long des joints. En tentant d'atteindre le boîtier, vous constatez que la trappe est scellée par une serrure de blindage propriétaire dont vous n'avez pas la clé et qu'aucun interrupteur externe ni outil ne permet de couper le circuit.
- **EN :** The unusual error code and humming persist inside the wall panel with no clear explanation, and acrid fumes smelling of scorched plastic begin seeping through the seams. Reaching for the enclosure, you find the door sealed by a proprietary armored lock without any key on site, and no external switch or tool allows you to shut off the circuit.

#### `P5_setB` — Amorce Temps 1 (`-X` saillant, `Y ≈ 0`)

- **FR :** Pendant un trajet en mer par visibilité réduite, l'écran de navigation principale indique une dérive non répertoriée et un clignotement rouge d'anomalie interne dont la cause ne correspond à aucune fiche de procédure embarquée. À cette seconde précise, vous ignorez encore si le gouvernail de secours répond ou si le navire ne peut plus être commandé depuis la passerelle.
- **EN :** During a coastal crossing in low visibility, the primary navigation screen shows an uncharted drift vector and a blinking red system indicator that matches none of the onboard troubleshooting cards. At this exact second, you do not yet know whether the backup rudder responds or whether steering can no longer be operated from the bridge.

#### `P5_setB` — Bifurcation Temps 2 `P5a_Y_up` (`+Y↑`, `-X` constant → `Colère`)

- **FR :** La dérive non répertoriée et le clignotement rouge restent actifs sans explication technique claire sur l'écran principal. Cependant, la barre de secours mécanique se débloque immédiatement sous votre main, la radio VHF émet sur un canal dégagé et la carte papier annotée se trouve déployée devant vous pour corriger directement la trajectoire.
- **EN :** The uncharted drift vector and blinking red indicator remain active on the primary screen with no clear technical explanation. However, the mechanical backup tiller releases immediately under your hand, the VHF radio transmits cleanly on an open channel, and the annotated paper chart lies spread before you to correct the course directly.

#### `P5_setB` — Bifurcation Temps 2 `P5b_Y_down` (`-Y↓`, `-X` constant → `Dégoût` vs `Tristesse`)

- **FR :** La dérive non répertoriée et le clignotement rouge restent actifs sans explication technique claire, tandis qu'une odeur épaisse de carburant mélangé à l'eau stagnante envahit la cabine fermée. La barre mécanique de secours demeure coincée dans sa gaine rouillée, le boîtier radio est noyé et aucun outil embarqué ne permet d'intervenir sur la commande.
- **EN :** The uncharted drift vector and blinking red indicator remain active with no clear technical explanation, while a heavy stench of fuel mixed with stagnant bilge water fills the sealed cabin. The mechanical backup tiller stays jammed inside its rusted sleeve, the radio unit is flooded, and no tool onboard allows any action on the controls.

---

## Références Clés du Protocole (APA 7)

- Bradley, M. M., & Lang, P. J. (1994). Measuring emotion: The Self-Assessment Manikin and the Semantic Differential. *Journal of Behavior Therapy and Experimental Psychiatry*, *25*(1), 49–59.
- Carver, C. S., & Harmon-Jones, E. (2009). Anger is an approach-related affect: Evidence and implications. *Psychological Bulletin*, *135*(2), 183–204.
- Chung, Y., Rabe-Hesketh, S., Dorie, V., Gelman, A., & Liu, J. (2013). A nondegenerate penalized likelihood estimator for variance parameters in multilevel models. *Psychometrika*, *78*(4), 685–709.
- Fontaine, J. R., Scherer, K. R., Roesch, E. B., & Ellsworth, P. C. (2007). The world of emotions is not two-dimensional. *Psychological Science*, *18*(12), 1050–1057.
- Hayes, S. C., Wilson, K. G., Gifford, E. V., Follette, V. M., & Strosahl, K. (1996). Experiential avoidance and behavioral disorders. *Journal of Consulting and Clinical Psychology*, *64*(6), 1152–1168.
- Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity in variance-based structural equation modeling. *Journal of the Academy of Marketing Science*, *43*(1), 115–135.
- Jackson, J. C., et al. (2019). Emotion semantics show both cultural variation and universal structure. *Science*, *366*(6472), 1517–1522.
- Judd, C. M., Westfall, J., & Kenny, D. A. (2012). Treating stimuli as a random factor in social psychology. *Journal of Personality and Social Psychology*, *103*(1), 54–69.
- Lorenzo-Seva, U., & ten Berge, J. M. F. (2006). Tucker's congruence coefficient as a meaningful index of factor similarity. *Methodology*, *2*(2), 57–64.
- Mehrabian, A., & Russell, J. A. (1974). *An approach to environmental psychology*. MIT Press.
- Meng, X.-L., & Wong, W. H. (1996). Simulating ratios of normalizing constants via a simple identity. *Statistica Sinica*, *6*(4), 831–860.
- Merkle, E. C., Furr, D., & Rabe-Hesketh, S. (2019). Bayesian comparison of latent variable models: Conditional versus marginal likelihoods. *Psychometrika*, *84*(3), 802–829.
- Mesquita, B., Boiger, M., & De Leersnyder, J. (2017). Doing emotions: The role of culture in everyday emotions. *European Review of Social Psychology*, *28*(1), 95–133.
- Roemer, E., Schuberth, F., & Henseler, J. (2021). HTMT2–an improved criterion for assessing discriminant validity in structural equation modeling. *Industrial Management & Data Systems*, *121*(12), 2637–2650.
- Rolls, E. T. (2005). *Emotion explained*. Oxford University Press.
- Rolls, E. T. (2014). *Emotion and decision-making explained*. Oxford University Press.
- Rolls, E. T. (2025). Emotion, motivation, reasoning, and how their brain systems are related. *Brain Sciences*, *15*(5), 507. https://doi.org/10.3390/brainsci15050507
- Rothbaum, F., Weisz, J. R., & Snyder, S. S. (1982). Changing the world and changing the self: A two-process model of perceived control. *Journal of Personality and Social Psychology*, *42*(1), 5–37.
- Rouder, J. N., Speckman, P. L., Sun, D., Morey, R. D., & Iverson, G. (2009). Bayesian *t* tests for accepting and rejecting the null hypothesis. *Psychonomic Bulletin & Review*, *16*(2), 225–237.
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, *39*(6), 1161–1178.
- Schönbrodt, F. D., & Wagenmakers, E.-J. (2018). Bayes factor design analysis: Planning for compelling evidence. *Psychonomic Bulletin & Review*, *25*(1), 128–142.
- Skinner, B. F. (1953). *Science and human behavior*. Macmillan.
- Sykes, G. M., & Matza, D. (1957). Techniques of neutralization: A theory of delinquency. *American Sociological Review*, *22*(6), 664–670.
- Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC. *Statistics and Computing*, *27*(5), 1413–1432.
