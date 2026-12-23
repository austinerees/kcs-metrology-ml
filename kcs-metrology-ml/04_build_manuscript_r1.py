#!/usr/bin/env python3
"""
04_build_manuscript_r1.py
Builds JoE-4575-manuscript-R1-highlighted.docx with native Word OMML equations
(via pandoc), embedded 600-DPI figures, formal tables, Nomenclature, References,
revised Arabic Abstract, and yellow highlighting on all R1 additions/revisions.
Inline markup:
  {{...}} -> yellow Word highlight (R1 addition/revision)
  $...$   -> native OMML inline equation (or superscript for $^{-1}$)
"""
import copy, re, subprocess, zipfile, os
from pathlib import Path
from lxml import etree
import docx
from docx.shared import Pt, Inches
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT

FIG_PNG = Path(os.environ.get("KCS_FIG_DIR", "/tmp/r1_codebase/figs")) / "png"
OUT_DOCX = Path(os.environ.get("KCS_OUT_DOCX", "JoE-4575-manuscript-R1-highlighted.docx"))
TMP_DIR = Path("/tmp/r1_docx_tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)

W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
TEXT_W = 9354  # twips (16.5 cm)

# ==============================================================================
# REVISED R1 CONTENT (all additions/revisions wrapped in {{...}} for yellow highlight)
# ==============================================================================
TITLE = "Metrology-Aware Machine Learning of Experimental Hull, [[HL]]Propeller and Rudder[[/HL]] Loads for a Container Ship in Regular Waves"

ABSTRACT = (
    "Machine-learning surrogates of towing-tank loads can report optimistic accuracy when asynchronous instruments and repeated operating "
    "conditions are treated as independent samples. This study develops a metrology-aware framework for coupled hull, propeller and rudder "
    "loads of a 1:60.96 KRISO Container Ship (KCS) model tested at leeway in calm water and two regular head-wave states [[HL]]within a specific "
    "43-run, 40-condition-group towing-tank campaign[[/HL]]. Towing events were detected separately on three acquisition clocks and aligned on a "
    "cumulative-distance coordinate, yielding 171 equal-distance plateaux from 43 runs grouped into 40 indivisible hydrodynamic conditions. "
    "[[HL]]A formal Type A and Type B metrology uncertainty budget quantified the irreducible repeatability floor across three duplicate run pairs, "
    "and alignment-induced encounter-phase uncertainty was bounded analytically.[[/HL]] Drag, hull side force, propeller thrust and torque were "
    "learned jointly [[HL]]alongside an explicit evaluation of six-component rudder drag and side-force channels[[/HL]], whereas shaft power was obtained "
    "by exact rotational projection. Every model selection, test and calibration step was separated by condition group. [[HL]]Under repeated 3×5 "
    "grouped cross-validation, a multi-output extremely randomized tree ensemble (mean NRMSE 0.507, mean R² 0.714) and an expanded anisotropic "
    "low-rank multi-task Gaussian process (NRMSE 0.521, R² 0.689) performed comparably, while low-variance physics-parametric (NRMSE 0.402, "
    "R² 0.790) and ridge regression (NRMSE 0.431, R² 0.763) baselines achieved lower grouped error on this 40-group dataset.[[/HL]] Random-row "
    "splitting understated the grouped tree error by [[HL]]56.9%[[/HL]]. [[HL]]An advance-ratio-grounded thrust–torque consistency screen identified six "
    "runs whose recorded positive thrust was physically incompatible with near-zero torque or windmilling shaft speed; like-for-like grouped "
    "evaluation on the 34 unflagged condition groups confirmed that measurement inconsistency drives most of the thrust error, while rudder "
    "load prediction was limited by high experimental repeatability noise.[[/HL]] Rotating group-conformal intervals provided [[HL]]indicative "
    "finite-sample empirical bounds[[/HL]] with whole-group coverage of 0.900–1.000 at the nominal 0.95 level, and 169 of 171 recorded power "
    "values fell inside the propagated power intervals. Heave harmonics were learnable on the 41-plateau subset, but side-force and thrust "
    "harmonics were limited by the two-state wave design and inter-DAQ phase jitter. The framework makes synchronization, experimental "
    "dependence, physical identities, metrology uncertainty and operating limits explicit parts of [[HL]]a campaign-specific experimental "
    "surrogate and uncertainty-screening workflow[[/HL]]."
)

KEYWORDS = "Conformal prediction, Grouped cross-validation, Hull–propeller–rudder interaction, KCS container ship, Towing-tank metrology"

BLOCKS = []
h1 = lambda t: BLOCKS.append(('h1', t))
h2 = lambda t: BLOCKS.append(('h2', t))
p  = lambda t: BLOCKS.append(('p', t))
eq = lambda l, n: BLOCKS.append(('eq', l, n))
fig = lambda f, c, w=6.3: BLOCKS.append(('fig', f, c, w))
tbl = lambda c, h, r, w=None: BLOCKS.append(('table', c, h, r, w))

# 1. INTRODUCTION
h1("INTRODUCTION")
p("Reliable prediction of propulsion and manoeuvring loads away from the design condition underpins energy-efficient and safe ship "
  "operation and the decarbonization targets of the International Maritime Organization (IMO, 2023). At leeway in waves, resistance, hull "
  "side force, propeller thrust and torque, rudder loads and motions are coupled through the incident waves, the asymmetric hull cross-flow "
  "and the propeller slipstream (Faltinsen, 1990; Molland et al., 2017; Turnock et al., 2024). Towing-tank campaigns resolve these "
  "interactions, but their multi-instrument records cannot automatically be used as independent machine-learning samples: separate "
  "data-acquisition systems (DAQs) run on different clocks and archive different sampling rates, and repeated rudder plateaux from one tow "
  "share the same hydrodynamic state, calibration history and wave realization.")
p("The Southampton campaign on a 1:60.96 model of the KRISO Container Ship (KCS) (Kim et al., 2001) is an exacting case: the model was towed "
  "at several leeway, rudder and propeller settings in calm water and two regular head-wave states, and time-accurate hull, propeller and "
  "rudder loads were archived from three DAQs (Turnock et al., 2024; Hosseinzadeh et al., 2025a). The Tokyo 2015 workshop provides an "
  "independent calm-water resistance reference for the hull (Hino et al., 2021).")
p("Machine learning is established in fluid mechanics (Brunton et al., 2020), and physics-informed learning embeds governing relations in "
  "the loss (Raissi et al., 2019; Karniadakis et al., 2021). A soft penalty, however, does not resolve asynchronous sensors, repeated-condition "
  "leakage or sparse support, and competing loss terms can make optimization ill-conditioned (Wang et al., 2022). Extreme-learning machines "
  "solve only an output layer (Huang et al., 2006), randomized tree ensembles are data-efficient for mixed inputs (Breiman, 2001; Geurts et "
  "al., 2006), and multi-task Gaussian processes share information among coupled outputs while exposing predictive variance (Bonilla et al., "
  "2007; Álvarez et al., 2012). In every case, credible claims require validation barriers that respect the dependence structure of the data "
  "(Roberts et al., 2017). Leakage across such barriers is a leading cause of irreproducible machine-learning results (Kapoor and Narayanan, "
  "2023; Király and Tóth, 2025), and distribution-free predictive inference is valid only when exchangeability is posed at the correct "
  "experimental unit (Vovk et al., 2005; Lei et al., 2018; Angelopoulos and Bates, 2023).")
p("No previous study of ship-model load data has combined multi-DAQ provenance, physical-event synchronization, [[HL]]a formal experimental "
  "uncertainty budget[[/HL]], condition-level dependence, separation of measured and derived targets, encounter-frequency structure, indicative "
  "uncertainty bounds and an explicit support boundary in one workflow. [[HL]]Rather than posing formal statistical hypotheses for established "
  "or definitional properties, this study addresses that gap through three methodological demonstrations specific to this 43-run campaign: "
  "(D1) quantifying the magnitude of error understatement caused by row-wise splitting relative to condition-grouped validation; (D2) "
  "demonstrating that exact post-prediction projection enforces the shaft-power identity without soft-penalty tuning overhead; and (D3) "
  "evaluating whether plateau-mean hull, propeller and rudder loads are more learnable than encounter-frequency harmonics under the available "
  "two-state wave coverage and experimental repeatability floor.[[/HL]] The contributions of this [[HL]]paper[[/HL]] are (i) distance-based multi-DAQ "
  "alignment with full provenance [[HL]]and a Type A + Type B metrology uncertainty budget[[/HL]], (ii) an [[HL]]advance-ratio-grounded[[/HL]] thrust–torque "
  "consistency screen [[HL]]evaluated under a like-for-like protocol[[/HL]], (iii) a hierarchical multi-output learning benchmark [[HL]]spanning tree, "
  "anisotropic Gaussian process, physics-informed ELM, linear, nearest-neighbor and physics-parametric baselines[[/HL]] with exact power projection, "
  "(iv) nested, structured and leakage-quantifying validation at the condition-group level, and (v) [[HL]]indicative[[/HL]] rotating group-conformal "
  "intervals with a support-distance use label. Fig. 1 depicts the overall workflow.")
fig("Figure_01_framework", "Figure 1. Metrology-aware learning architecture: (A) multi-DAQ alignment, [[HL]]metrology uncertainty budget[[/HL]] and "
    "plateau extraction, (B) multi-output learning [[HL]]and baseline benchmarking[[/HL]] with exact power projection, and (C) group-separated "
    "validation, [[HL]]indicative[[/HL]] uncertainty bounds and [[HL]]percentile-defined[[/HL]] use labelling.")

# 2. MATERIALS AND METHODS
h1("MATERIALS AND METHODS")
h2("Source Experiment and Retained Design")
p("The deposited archive, test plan and data descriptor were used without modifying the raw files (Turnock et al., 2024; Hosseinzadeh et al., "
  "2024; 2025a). Tests were performed in the Boldrewood towing tank (Malas et al., 2024) at $Fn=0.26$ ($U\\approx1.58$ m s$^{-1}$). "
  "[[HL]]Of the 49 raw runs archived across the National Instruments (NI, 49 files), Lasso (47 files), and IMU (47 files) folders, six runs "
  "were excluded prior to modelling: Runs 1–4 were calm-water speed-sweep runs at off-design speeds ($1.20$–$1.76$ m s$^{-1}$, with Runs 1–2 "
  "also missing Lasso/IMU files), Run 9 was an aborted stationary record (maximum speed $0.01$ m s$^{-1}$, missing IMU), and Run 23 was "
  "flagged in the campaign audit. The remaining 43 runs each executed four sequential rudder-angle plateaux ($\\delta\\in\\{-10^\\circ, "
  "0^\\circ, 10^\\circ, 20^\\circ\\}$), yielding 172 nominal plateaux; excluding one incomplete final plateau in Run 40 ($\\beta=-5^\\circ$, "
  "pot-550, R2) yielded the exact 171 retained plateaux. Three replicate run pairs shared identical hydrodynamic conditions (Runs 8 and 10 at "
  "$2.5^\\circ$/off/R2; Runs 24 and 25 at $5.0^\\circ$/pot-300/R2; and Runs 35 and 36 at $-5.0^\\circ$/pot-550/calm), grouping the 43 runs "
  "into 40 indivisible condition groups.[[/HL]] Because the archive comprised dependent plateaux recorded on non-common clocks, a hierarchical "
  "procedure was adopted: the physical event was reconstructed first, condition groups were defined second, models were trained third, and "
  "uncertainty was quantified only after every information barrier had been fixed. The retained design is listed in Table 1 and the reporting "
  "frames are shown in Fig. 2.")
tbl("Table 1. KCS model and retained experimental design [[HL]]with measured potentiometer shaft-speed ranges[[/HL]].",
    ["Particulars", "Retained value", "Role in the analysis"],
    [["Hull", "1:60.96 KCS; $L_{PP}=3.773$ m; $D_p=0.130$ m", "model-scale geometry"],
     ["Leeway angle, $\\beta$", "−5°, 0°, 2.5°, 5°, 7.5°", "structured leeway holdout"],
     ["Rudder sequence, $\\delta$", "−10°, 0°, 10°, 20° per tow", "equal-distance plateaux"],
     ["Sea state", "calm, R1 ($f_0=0.798$ Hz), R2 ($f_0=0.600$ Hz)", "categorical wave encoding"],
     ["[[HL]]Propulsion (motor potentiometer setpoint)[[/HL]]", "[[HL]]off ($\\approx 0$ rev min$^{-1}$); pot-300 (592–622 rev min$^{-1}$); pot-400 (826–914 rev min$^{-1}$); pot-550 (1089–1206 rev min$^{-1}$)[[/HL]]", "structured propulsion holdout"],
     ["Retained evidence", "43 runs (from 49 raw); 171 plateaux; 40 groups", "experimental units"]],
    [1.6, 2.9, 2.0])
fig("Figure_02_kcs_frames", "Figure 2. KCS geometry and reporting convention: (a) hull profile and (b) plan view at leeway with the "
    "tank-fixed and ship-fixed frames and the measured drag and side-force resultants (global resultants, not local pressure fields).")

h2("Metrology Audit, Event Alignment, [[HL]]Uncertainty Budget[[/HL]] and Plateau Extraction")
p("The inertial measurement unit (IMU), Lasso (shaft and rudder dynamometry) and National Instruments (NI, hull dynamometry) streams were "
  "audited on their native clocks. [[HL]]Exclusion criteria required all three DAQ files to be present, a sustained steady-speed window at "
  "$U\\ge 1.45$ m s$^{-1}$ corresponding to $Fn=0.26$, and non-corrupted target channels; in addition, the six-component rudder dynamometry "
  "audit identified a flatline rudder side-force channel in Run 8 (plateau range $0.14$ N across all four rudder angles versus a campaign "
  "median range of $29.23$ N), which was evaluated explicitly via sensitivity exclusion.[[/HL]] Stable towing events were detected separately from "
  "the carriage speed in each system, and the cumulative distance and normalized event coordinate were")
eq(r"s_a(t)=\int_{t_{0,a}}^{t}U_a(\tau)\,d\tau,\qquad \xi_a(t)=\frac{s_a(t)-s_a(t_{0,a})}{s_a(t_{1,a})-s_a(t_{0,a})},\qquad 0\le\xi_a\le1", 1)
p("where $a$ is the DAQ, $t_{0,a}$ and $t_{1,a}$ the detected event limits (s) and $U_a$ the carriage speed (m s$^{-1}$). Signals were mapped "
  "by equal $\\xi_a$ rather than equal timestamps, and four equal-distance rudder plateaux were extracted per tow after removing transitions, "
  "incomplete channels and flagged runs. A provenance record was kept for every plateau. The stable-speed threshold was 1.45 m s$^{-1}$ with "
  "8% edge trimming (sensitivity: 1.40–1.50 m s$^{-1}$, 0.05–0.12). Archived sampling rates were recalculated from the median positive "
  "timestamp increment, and no samples were interpolated. [[HL]]To quantify the experimental noise floor, a GUM-compliant metrology uncertainty "
  "budget (Coleman and Steele, 2018) combined Type A repeatability standard uncertainty $u_A$, pooled across all three replicate run pairs "
  "(Runs 8/10, 24/25, and 35/36) via $u_A=\\sqrt{\\mathrm{mean}[(x_1-x_2)^2/2]}$, with Type B dynamometer calibration standard uncertainty "
  "$u_B$ ($0.25$ N drag, $0.80$ N hull side force, $0.40$ N thrust, $0.006$ N m torque, $0.20$ N rudder $F_{x,R}$, and $0.35$ N rudder "
  "$F_{y,R}$) to form combined standard uncertainty $u_c=\\sqrt{u_A^2+u_B^2}$ and expanded uncertainty $U_{95}=2u_c$. For encounter-frequency "
  "harmonics, residual inter-DAQ timing uncertainty $\\Delta t$ was propagated to phase uncertainty via $\\Delta\\phi_e=\\omega_e\\Delta t$.[[/HL]]")

h2("Coordinates, Plateau Means and Encounter Harmonics")
p("Tank-fixed hull forces and ship-fixed rudder forces were related by the leeway rotation")
eq(r"\begin{bmatrix}F_x^{b}\\F_y^{b}\end{bmatrix}=\begin{bmatrix}\cos\beta&\sin\beta\\-\sin\beta&\cos\beta\end{bmatrix}\begin{bmatrix}F_x^{t}\\F_y^{t}\end{bmatrix}", 2)
p("where $t$ and $b$ denote the tank and ship frames (N); resistance was $D=-F_x^{t}$, native definitions were retained as targets, and "
  "Eq. (2) served as a consistency audit. Plateau means represented the slowly varying loads. Wave plateaux were also fitted at the encounter "
  "frequency by least squares,")
eq(r"y(t)=\bar{y}+c_d(t-\bar{t})+a_s\sin(\omega_e t)+a_c\cos(\omega_e t)+\varepsilon(t)", 3)
p("where $\\bar{y}$ is the mean, $c_d$ a drift coefficient, $a_s$, $a_c$ the quadratures and $\\omega_e$ the encounter frequency "
  "(rad s$^{-1}$). Amplitude and wave-referenced phase were reconstructed after prediction,")
eq(r"A_1=\sqrt{a_s^2+a_c^2},\qquad \phi_1=\mathrm{atan2}(a_c,a_s)-\phi_\eta", 4)
p("where $\\phi_\\eta$ is the wave-elevation phase; learning quadratures avoids the discontinuity of wrapped phase (Welch, 1967). Only "
  "harmonic fits with $R_h^2\\ge0.5$ were kept, giving a common subset of 41 plateaux in 11 groups.")

h2("Physics-Aware Inputs and [[HL]]Advance-Ratio-Grounded[[/HL]] Thrust–Torque Screen")
p("Because only two non-zero wave states existed, categorical sea-state indicators were the primary wave encoding. The input vector was")
eq(r"\mathbf{z}=\left[\beta,\ \delta,\ N^{*},\ \kappa,\ \epsilon_w,\ \Omega_e,\ \mathbf{s}_{sea}^{T},\ \mathbf{s}_{prop}^{T}\right]^{T},\quad N^{*}=\frac{(n_{rpm}/60)D_p}{U},\quad \kappa=kL_{PP},\quad \epsilon_w=kA,\quad \Omega_e=\omega_e\sqrt{L_{PP}/g}", 5)
p("where $\\delta$ is the rudder angle, $n_{rpm}$ the measured shaft speed, $A$ the wave amplitude and $\\mathbf{s}$ one-hot state vectors. "
  "The wavenumber $k$ followed from the finite-depth dispersion relation,")
eq(r"\omega_0^2=gk\tanh(kh),\qquad \omega_e=\omega_0+kU", 6)
p("with $h=3.5$ m, solved by Brent's method and checked by back-substitution. For an operating propeller at advance ratio $J=U/(nD_p)$, the "
  "thrust-to-torque ratio is governed by the open-water characteristics,")
eq(r"\frac{T}{|Q|}=\frac{K_T(J)\,\rho n^2D_p^4}{K_Q(J)\,\rho n^2D_p^5}=\frac{K_T(J)}{K_Q(J)\,D_p}", 7)
p("where $K_T(J)$ and $K_Q(J)$ are the advance-ratio-dependent thrust and torque coefficients. [[HL]]Although $K_T(J)/K_Q(J)$ varies modestly "
  "across powered advance ratios, leeway angles and wave states, open-water momentum balance strictly prohibits a nearly stationary or "
  "windmilling propeller ($J>16$) from generating large positive thrust at near-zero torque.[[/HL]] The reference ratio was taken as the median "
  "$T/|Q|$ of powered plateaux with $|T|>5$ N, and runs with mean thrust above 10 N and median ratio above a threshold multiplier of the "
  "reference were flagged; [[HL]]a threshold sensitivity sweep from $2.0\\times$ to $4.0\\times$ verified screen stability. Because excluding "
  "flagged groups alters the test set, the screen was evaluated via a strictly like-for-like 34-group comparison in which models trained "
  "with and without the flagged groups were tested on the exact same 34 unflagged condition groups, while headline benchmarks retain all "
  "171 plateaux as recorded.[[/HL]]")

h2("Hierarchical Multi-Output Learning [[HL]]and Reference Baselines[[/HL]]")
p("Drag $D$, hull side force $Y_H$, thrust $T$ and torque magnitude $|Q|$ formed the four-target core vector, [[HL]]complemented by an explicit "
  "grouped-CV evaluation of rudder drag $F_{x,R}$ and rudder side force $F_{y,R}$ from the Lasso six-component rudder dynamometer[[/HL]]. The "
  "non-parametric ensemble was a multi-output extremely randomized tree ensemble (MO-ExtraTrees) with shared partitions (Geurts et al., 2006),")
eq(r"\hat{\mathbf{y}}(\mathbf{z})=\frac{1}{B}\sum_{b=1}^{B}\mathbf{h}_b(\mathbf{z})", 8)
p("with $B=500$ trees. A low-rank intrinsic-coregionalization multi-task Gaussian process (LR-MTGP) was the probabilistic comparator "
  "(Rasmussen and Williams, 2006; Bonilla et al., 2007),")
eq(r"\mathrm{Cov}\left[f_j(\mathbf{z}),f_\ell(\mathbf{z}')\right]=B_{j\ell}\,k_x(\mathbf{z},\mathbf{z}'),\qquad \mathbf{B}=\mathbf{W}\mathbf{W}^{T}+\mathrm{diag}(\boldsymbol{\kappa}_{task})", 9)
p("where $k_x$ is a Matérn-5/2 kernel [[HL]]searched over both isotropic and automatic-relevance-determination (ARD) length scales, latent "
  "ranks 1–4, and a five-point nugget grid[[/HL]] and $\\mathbf{W}$ is a low-rank task-loading matrix. A physics-informed extreme-learning machine "
  "(PIELM) was the soft-constraint comparator,")
eq(r"\mathcal{L}=\left\|\tilde{\mathbf{Y}}-\mathbf{H}\mathbf{B}_o\right\|_F^2+\lambda\left\|\mathbf{B}_o\right\|_F^2+\lambda_p\left\|\hat{P}-\frac{2\pi n_{rpm}}{60}\hat{Q}\right\|_2^2", 10)
p("with hidden-layer matrix $\\mathbf{H}$, output weights $\\mathbf{B}_o$, ridge weight $\\lambda$, physics weight $\\lambda_p$, [[HL]]and "
  "predicted shaft power $\\hat{P}$ (W) and torque magnitude $\\hat{Q}$ (N m). During PIELM training, $\\hat{P}$ is predicted as an "
  "independent fifth output column coupled to $\\hat{Q}$ solely through the soft penalty in Eq. (10), and $\\lambda\\in\\{10^{-2},10^{-1},1,10\\}$ "
  "is selected via inner grouped cross-validation alongside hidden-layer width. To contextualize non-parametric accuracy on 40 condition "
  "groups, four reference baselines were added under the identical grouped CV protocol: (i) a training-mean predictor, (ii) $k$-nearest "
  "neighbors ($k$NN), (iii) regularized ridge regression, and (iv) a domain physics-parametric baseline coupling quadratic open-water "
  "$K_T(J),K_Q(J)$ propulsion terms ($n^2, nU, U^2$) with quadratic leeway/rudder hull-load terms ($\\beta,\\beta^2,\\delta,\\delta^2,\\beta\\delta$).[[/HL]] "
  "Shaft power, being deterministic given torque and measured shaft speed, was excluded from the four-target score and obtained by exact projection,")
eq(r"\hat{Q}^{+}=\max(\hat{Q},0),\qquad \hat{P}=\frac{2\pi n_{rpm}}{60}\hat{Q}^{+}", 11)
p("A zero residual of Eq. (11) verifies the identity only; it is not independent evidence of energy conservation. Expanded search spaces "
  "are given in Table 2.")
tbl("Table 2. Model families, [[HL]]reference baselines[[/HL]] and training-only search spaces.",
    ["Model", "Training-only search or setting", "Role"],
    [["MO-ExtraTrees", "500 trees; 4 candidates (depth 8–unlimited, leaf 1–2, feature fraction 0.7–1.0)", "non-parametric tree ensemble"],
     ["[[HL]]LR-MTGP (expanded)[[/HL]]", "[[HL]]Isotropic & ARD Matérn-5/2; rank 1–4; nugget $\\{10^{-3},10^{-2},0.03,0.1,0.3\\}$[[/HL]]", "probabilistic comparator"],
     ["[[HL]]PIELM (expanded)[[/HL]]", "[[HL]]32–128 hidden units; inner-CV $\\lambda\\in\\{10^{-2},10^{-1},1,10\\}$; $\\lambda_p\\in\\{0,0.1,1,3,10\\}$[[/HL]]", "soft-constraint comparator"],
     ["[[HL]]Physics-Parametric[[/HL]]", "[[HL]]Quadratic $K_T(J),K_Q(J)$ propulsion + quadratic $\\beta,\\delta$ hull ridge[[/HL]]", "[[HL]]domain physics baseline[[/HL]]"],
     ["[[HL]]Ridge / $k$NN / Mean[[/HL]]", "[[HL]]Ridge $\\alpha\\in[10^{-2},10^2]$; $k\\in\\{3,5,7,11,15\\}$ (uniform/distance); training mean[[/HL]]", "[[HL]]simple reference baselines[[/HL]]"],
     ["Projection", "Eq. (11) with observed shaft speed", "derived power"]],
    [1.45, 3.65, 1.4])

h2("Group-Separated Validation, [[HL]]Indicative[[/HL]] Conformal Inference and Support Distance")
p("The experimental unit was the condition group (leeway × propulsion × sea state). Grouped interpolation used three repetitions of five-fold "
  "outer GroupKFold with grouped inner hyperparameter selection. Structured holdouts withheld one leeway, one propulsion state or one wave "
  "state; a five-fold random-row split was run only to quantify leakage. Accuracy was measured by")
eq(r"\mathrm{RMSE}_j=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(y_{ij}-\hat{y}_{ij}\right)^2},\qquad \mathrm{NRMSE}_j=\frac{\mathrm{RMSE}_j}{s_{y_j}},\qquad R_j^2=1-\frac{\sum_i\left(y_{ij}-\hat{y}_{ij}\right)^2}{\sum_i\left(y_{ij}-\bar{y}_j\right)^2}", 12)
p("where $s_{y_j}$ is the standard deviation of target $j$. Model differences used 5,000 paired condition-group bootstrap replicates. "
  "Because a 95% split-conformal quantile does not exist with 10 calibration groups, 40 rotations were run, each with 20 training groups "
  "(hyperparameters re-selected), 19 calibration groups and one untouched test group. [[HL]]Because the 40 rotations share overlapping training "
  "and calibration subsets, the resulting evaluations are not mutually independent; these intervals are therefore reported strictly as "
  "indicative finite-sample empirical bounds rather than marginally calibrated guarantees.[[/HL]] The group score and interval were")
eq(r"s_{g,j}=\max_{i\in g}\frac{\left|y_{ij}-\hat{\mu}_{ij}\right|}{\hat{\sigma}_{ij}+\epsilon_j},\qquad C_{j}(\mathbf{z})=\hat{\mu}_j\pm q_{j}\left(\hat{\sigma}_j+\epsilon_j\right)", 13)
p("where $\\hat{\\mu}$, $\\hat{\\sigma}$ are the ensemble mean and tree spread, $\\epsilon_j$ a scale floor and $q_j$ the score of rank "
  "$\\lceil(19+1)(0.95)\\rceil=19$ (Vovk et al., 2005; Barber et al., 2021). A group was covered only if all its plateaux were, and torque "
  "intervals were propagated monotonically to power through Eq. (11). Support was measured by the nearest training-group Mahalanobis distance,")
eq(r"d_{OOD}(\mathbf{z})=\min_{g\in\mathcal{G}_{train} }\sqrt{\left(\tilde{\mathbf{z}}-\tilde{\mathbf{z}}_g\right)^{T}\boldsymbol{\Sigma}_z^{-1}\left(\tilde{\mathbf{z}}-\tilde{\mathbf{z}}_g\right)}", 14)
p("[[HL]]where $\\tilde{\\mathbf{z}}_g$ are standardized training-group feature centroids and $\\boldsymbol{\\Sigma}_z=\\mathrm{Cov}(\\tilde{\\mathbf{Z}}_{train})+10^{-6}\\mathbf{I}$ "
  "applies ridge regularization to guarantee numerical invertibility despite collinearity among one-hot categorical indicators.[[/HL]] Its 90th "
  "and 97.5th training percentiles [[HL]]($P_{90}=3.06$, $P_{97.5}=3.56$)[[/HL]] defined the campaign-specific labels validated interpolation, elevated "
  "uncertainty and no-use. Verification comprised file and run audits, recalculated sampling rates and event metrics, back-substitution of "
  "Eq. (6), checks of Eq. (11) and group-disjointness assertions for every partition (Oberkampf and Roy, 2010; Coleman and Steele, 2018). "
  "The analysis used Python with NumPy (Harris et al., 2020), pandas (McKinney, 2010), SciPy (Virtanen et al., 2020), scikit-learn "
  "(Pedregosa et al., 2011) and Matplotlib (Hunter, 2007), seed 20260809.")

# 3. RESULTS AND DISCUSSION
h1("RESULTS AND DISCUSSION")
h2("Archive Integrity, Synchronization [[HL]]and Metrology Uncertainty Budget[[/HL]]")
p("The archived rates were 50.0 Hz (IMU), 50.0 Hz (Lasso) and 101.0 Hz (NI), not the nominal 250 Hz (Fig. 3a; Hosseinzadeh et al., 2025a); "
  "no down-sampling step is documented, so the effective rates were used. NI–Lasso clock offsets ranged from −40.96 to 58.15 s (Fig. 3b), "
  "ruling out timestamp matching, yet after distance alignment the median stable-event duration difference was [[HL]]0.019 s[[/HL]] (original 44-event "
  "audit 0.011 s) and the median aligned speed RMSE [[HL]]5.0 mm s$^{-1}$[[/HL]] (Fig. 3c,d). Threshold and edge-trim variation changed plateau means "
  "by a normalized RMSE of at most 0.062. [[HL]]Propagating the alignment timing difference ($\\Delta t_{\\mathrm{med}}=0.019$ s; 95th percentile "
  "$0.070$ s) and the 50 Hz Lasso/IMU sampling interval ($0.020$ s) through $\\Delta\\phi_e=\\omega_e\\Delta t$ yields inter-DAQ phase "
  "uncertainties of $9.7^\\circ$ median ($36.4^\\circ$ at P95; $10.4^\\circ$ per sample) in R1 ($f_e=1.442$ Hz) and $6.5^\\circ$ median "
  "($24.3^\\circ$ at P95; $6.9^\\circ$ per sample) in R2 ($f_e=0.964$ Hz). Thus, intra-DAQ heave phase (recorded on NI alongside wave "
  "elevation) is immune to clock offset, whereas cross-DAQ thrust phase is directly exposed to alignment jitter.[[/HL]]")
p("[[HL]]Pooling all three duplicate run pairs (Runs 8/10, 24/25, and 35/36) with Type B calibration uncertainties yields the formal metrology "
  "uncertainty budget in Table 3. Combined standard uncertainties $u_c$ are $1.43$ N for drag ($0.137\\,s_y$), $10.19$ N for hull side force "
  "($0.252\\,s_y$), $3.52$ N for propeller thrust ($0.153\\,s_y$), and $0.0064$ N m for torque ($0.027\\,s_y$). Strikingly, rudder dynamometry "
  "exhibits severe repeatability scatter: $u_c=4.54$ N ($0.811\\,s_y$) for rudder drag $F_{x,R}$ and $u_c=10.77$ N ($0.656\\,s_y$; median "
  "Run 35/36 difference $16.23$ N) for rudder side force $F_{y,R}$, demonstrating that experimental noise dominates rudder-load variance.[[/HL]]")
tbl("[[HL]]Table 3. Formal Type A and Type B metrology uncertainty budget across duplicate run pairs (Runs 8/10, 24/25, 35/36).[[/HL]]",
    ["Target", "Dataset $s_y$", "Type A $u_A$", "Type B $u_B$", "Combined $u_c$", "Expanded $U_{95}$", "$u_c / s_y$"],
    [["Drag, $D$ (N)", "10.44", "1.41", "0.25", "1.43", "2.86", "0.137"],
     ["Hull side force, $Y_H$ (N)", "40.40", "10.16", "0.80", "10.19", "20.37", "0.252"],
     ["Propeller thrust, $T$ (N)", "22.98", "3.49", "0.40", "3.52", "7.03", "0.153"],
     ["Torque, $|Q|$ (N m)", "0.237", "0.0023", "0.0060", "0.0064", "0.0128", "0.027"],
     ["Rudder drag, $F_{x,R}$ (N)", "5.60", "4.54", "0.20", "4.54", "9.08", "0.811"],
     ["Rudder side force, $F_{y,R}$ (N)", "16.42", "10.77", "0.35", "10.77", "21.54", "0.656"]],
    [1.85, 0.78, 0.78, 0.78, 0.82, 0.82, 0.67])
fig("Figure_03_metrology", "Figure 3. Metrology audit: (a) archived sampling rates, (b) NI–Lasso clock offsets, (c) differences between "
    "independently detected event durations and (d) aligned speed RMSE versus stable-distance difference.")

h2("Experimental Support and Wave Identifiability")
p("Support is strongly unbalanced (Fig. 4): 39, 4, 52, 40 and 36 plateaux at −5°, 0°, 2.5°, 5° and 7.5° leeway; 60 calm, 52 R1 and 59 R2; "
  "and 56 off, 52 pot-300, 12 pot-400 and 51 pot-550. The frequency descriptors ($f_0$, $f_e$, $\\kappa$, $\\Omega_e$) were perfectly correlated "
  "and strongly anti-correlated with amplitude (Fig. 4c), and the centred design across the two wave states had rank one, so amplitude and "
  "frequency effects are not separately identifiable (Apley and Zhu, 2020).")
fig("Figure_04_support_identifiability", "Figure 4. Plateau counts by (a) leeway and sea state and (b) propulsion and sea state, and (c) "
    "correlation of the wave descriptors over the wave plateaux.")

h2("Thrust–Torque Consistency [[HL]]and Like-for-Like Screen Evaluation[[/HL]]")
p("The reference ratio was 82.3 m$^{-1}$, i.e., $K_T/K_Q\\approx10.7$, typical of open-water characteristics at moderate advance ratio "
  "(Molland et al., 2017), and most powered plateaux follow it (Fig. 5a). Six runs did not: four nominally propeller-off runs (5, 6, 7, 33) "
  "rotating at about 14–15 rev min$^{-1}$ [[HL]]($J>16$, deep windmilling regime)[[/HL]] recorded 39–42 N of positive thrust with less than 0.09 N m "
  "of torque, and two pot-300 runs (37, 45) recorded 41–43 N with 0.002–0.015 N m, whereas other pot-300 runs produced −2 to 8 N. A nearly "
  "stationary propeller at 1.58 m s$^{-1}$ cannot physically deliver $+40$ N of positive thrust; while the metadata cannot confirm the exact "
  "hardware root cause, these six runs represent physically inconsistent records rather than hydrodynamic $K_T(J)/K_Q(J)$ variation. [[HL]]A "
  "threshold sensitivity sweep confirmed that multipliers from $2.5\\times$ to $4.0\\times$ ($205.8$–$329.3$ m$^{-1}$) are completely invariant, "
  "flagging the exact same six runs (24 plateaux), whereas lowering the threshold to $2.0\\times$ ($164.6$ m$^{-1}$) additionally flags "
  "pot-550 Runs 26–27 ($T/|Q|\\approx 176$ m$^{-1}$).[[/HL]]")
p("[[HL]]To avoid comparing models on different test sets, Fig. 5b reports a strictly like-for-like evaluation on the exact same 34 unflagged "
  "condition groups (147 plateaux). Training MO-ExtraTrees without the six flagged groups reduced clean-set thrust RMSE from $18.21$ to "
  "$12.48$ N (raising clean-set $R^2$ from $0.395$ to $0.714$), improved drag ($6.45$ to $5.98$ N) and torque ($0.120$ to $0.108$ N m), "
  "and slightly degraded hull side force ($19.55$ to $20.11$ N; $R^2$ $0.757$ to $0.743$) due to the loss of six training groups. This "
  "like-for-like audit confirms that thrust-channel inconsistency drives most of the thrust error without overstating accuracy on a smaller "
  "test set.[[/HL]]")
fig("Figure_05_thrust_screen", "Figure 5. (a) Plateau thrust versus torque with the reference ratio of Eq. (7) and the [[HL]]six invariant "
    "flagged runs ($2.5\\times$–$4.0\\times$)[[/HL]]; (b) [[HL]]strictly like-for-like grouped out-of-fold $R^2$ evaluated on the identical 34 unflagged "
    "condition groups when trained with all 40 groups versus 34 clean groups.[[/HL]]")

h2("Grouped Prediction, [[HL]]Reference Baselines, Rudder Loads[[/HL]] and Leakage")
p("[[HL]]Table 4 and Fig. 6 report repeated $3\\times 5$ grouped cross-validation across all seven model families. Expanding LR-MTGP to include "
  "anisotropic ARD length scales and a wider rank/nugget grid reduced its mean NRMSE substantially to $0.521$ ($R^2=0.689$), closing the "
  "gap with MO-ExtraTrees ($0.507$, $R^2=0.714$) to a statistically indistinguishable bootstrap difference of $0.015$ (95% CI $-0.046$ to "
  "$0.073$). Crucially, benchmarking against simple and domain baselines revealed that on only 40 condition groups, low-variance parametric "
  "models outperform high-variance non-parametric learners: the Physics-Parametric baseline achieved the lowest mean NRMSE of $0.402$ "
  "($R^2=0.790$, beating MO-ExtraTrees by $-0.073$ [$-0.132, -0.015$]), followed by Ridge regression ($0.431$, $R^2=0.763$) and expanded "
  "PIELM ($0.450$, $R^2=0.762$), while $k$NN ($0.625$) and the Training-Mean predictor ($1.030$) trailed. For hull side force ($Y_H$), "
  "all models face an irreducible experimental repeatability floor of $u_c=10.19$ N (Table 3), which already accounts for over half of the "
  "best model RMSE ($17.54$ N). Random-row splitting gave a tree NRMSE of $0.219$ versus $0.507$ grouped—a $56.9\\%$ understatement "
  "(Demonstration D1), confirming severe within-tow leakage (Roberts et al., 2017; Kapoor and Narayanan, 2023; Király and Tóth, 2025).[[/HL]]")
p("[[HL]]Evaluating the six-component rudder dynamometry channels directly under the identical grouped CV protocol yielded MO-ExtraTrees RMSE "
  "of $5.92$ N (NRMSE $1.060$, $R^2=-0.132$) for rudder drag $F_{x,R}$ and $15.72$ N (NRMSE $0.960$, $R^2=0.072$) for rudder side force "
  "$F_{y,R}$; excluding the flatline Run 8 channel changed these only marginally to $R^2=-0.100$ and $0.105$. Comparing these errors directly "
  "against Table 3 ($u_c=4.54$ N for $F_{x,R}$ and $10.77$ N for $F_{y,R}$) proves that rudder loads are bounded by experimental repeatability "
  "noise rather than model architecture in this archive.[[/HL]]")
tbl("Table 4. Repeated $3\\times 5$ grouped interpolation performance across [[HL]]all seven model families[[/HL]] for the four core targets.",
    ["Model", "Drag NRMSE ($R^2$)", "Side force NRMSE ($R^2$)", "Thrust NRMSE ($R^2$)", "Torque NRMSE ($R^2$)", "Mean NRMSE ($R^2$)"],
    [["[[HL]]Physics-Parametric[[/HL]]", "[[HL]]0.290 (0.916)[[/HL]]", "[[HL]]0.436 (0.810)[[/HL]]", "[[HL]]0.738 (0.454)[[/HL]]", "[[HL]]0.145 (0.979)[[/HL]]", "[[HL]]0.402 (0.790)[[/HL]]"],
     ["[[HL]]Ridge[[/HL]]", "[[HL]]0.307 (0.906)[[/HL]]", "[[HL]]0.466 (0.781)[[/HL]]", "[[HL]]0.778 (0.394)[[/HL]]", "[[HL]]0.173 (0.970)[[/HL]]", "[[HL]]0.431 (0.763)[[/HL]]"],
     ["[[HL]]PIELM (expanded)[[/HL]]", "[[HL]]0.362 (0.868)[[/HL]]", "[[HL]]0.458 (0.789)[[/HL]]", "[[HL]]0.744 (0.446)[[/HL]]", "[[HL]]0.233 (0.946)[[/HL]]", "[[HL]]0.450 (0.762)[[/HL]]"],
     ["MO-ExtraTrees", "0.469 (0.776)", "0.494 (0.755)", "0.756 (0.427)", "0.309 (0.898)", "0.507 (0.714)"],
     ["[[HL]]LR-MTGP (expanded)[[/HL]]", "[[HL]]0.422 (0.821)[[/HL]]", "[[HL]]0.572 (0.673)[[/HL]]", "[[HL]]0.808 (0.341)[[/HL]]", "[[HL]]0.283 (0.920)[[/HL]]", "[[HL]]0.521 (0.689)[[/HL]]"],
     ["[[HL]]$k$NN[[/HL]]", "[[HL]]0.409 (0.833)[[/HL]]", "[[HL]]1.072 (-0.149)[[/HL]]", "[[HL]]0.753 (0.433)[[/HL]]", "[[HL]]0.265 (0.928)[[/HL]]", "[[HL]]0.625 (0.511)[[/HL]]"],
     ["[[HL]]Training-Mean[[/HL]]", "[[HL]]1.028 (-0.057)[[/HL]]", "[[HL]]1.036 (-0.073)[[/HL]]", "[[HL]]1.031 (-0.062)[[/HL]]", "[[HL]]1.024 (-0.049)[[/HL]]", "[[HL]]1.030 (-0.060)[[/HL]]"]],
    [1.35, 1.03, 1.03, 1.03, 1.03, 1.03])
fig("Figure_06_grouped_performance", "Figure 6. (a) Random-row versus grouped mean NRMSE (MO-ExtraTrees), (b) [[HL]]grouped mean NRMSE across "
    "all seven benchmarked model families[[/HL]] and (c) paired condition-group bootstrap differences versus MO-ExtraTrees with 95% CIs.")
p("Drag and side force follow the identity line over their full ranges (Fig. 7), torque is reproduced in propulsion-state clusters, and the "
  "flagged runs appear as thrust outliers near 40 N. [[HL]]Within this 40-group campaign, structured parametric inductive bias (quadratic $K_T/K_Q$ "
  "and leeway/rudder terms) reduces variance relative to unconstrained tree partitions, while both tree and ARD-GP learners capture nonlinear "
  "interactions comparably once tuned; all rankings remain specific to this dataset and search budget.[[/HL]]")
fig("Figure_07_oof_parity", "Figure 7. Grouped out-of-fold parity of MO-ExtraTrees for (a) drag, (b) side force, (c) thrust and (d) "
    "torque, coloured by sea state.")

h2("Structured Operating-Boundary Holdouts")
p("Withholding a whole operating state confirmed that [[HL]]the surrogate cannot extrapolate beyond its tested operating envelope[[/HL]] (Fig. 8): "
  "tree mean NRMSE was 0.530 (leeway), 1.176 (propulsion) and 0.528 (wave), against 0.739, 1.405 and 1.018 for the baseline isotropic GP. "
  "Withholding pot-550 raised NRMSE to 3.20 and 3.34—[[HL]]substantially worse than predicting the training mean ($1.030$)[[/HL]]—because no remaining "
  "state reaches its thrust and torque, and −5° was the hardest leeway (1.06) because it alone reverses the side-force sign. Predictions "
  "must therefore carry an explicit operating-domain validity label.")
fig("Figure_08_structured_holdouts", "Figure 8. Mean four-target NRMSE for each withheld leeway, propulsion and wave state.")

h2("[[HL]]Indicative[[/HL]] Group-Conformal Uncertainty and Domain of Use")
p("Across the 40 rotating splits, whole-group empirical coverage was 1.000 (drag), 0.900 (side force), 0.975 (thrust) and 1.000 (torque), "
  "and plateau coverage 1.000, 0.965, 0.977 and 1.000 (Fig. 9a). Mean widths were 36.7 N, 126.0 N, 139.3 N and 0.447 N m, i.e., 1.9–6.1 "
  "standard deviations (Fig. 9b), [[HL]]reflecting both the 40-group sample size and the underlying metrology uncertainty floor (Table 3)[[/HL]]. One "
  "group changes coverage by 0.025, so the four missed side-force groups fall below the nominal 0.95 target by two groups; [[HL]]because the "
  "40 rotations share overlapping training and calibration groups and produce wide intervals, these bands are presented strictly as "
  "indicative finite-sample uncertainty bounds rather than calibrated operational tolerances[[/HL]] (Hjort et al., 2024). Of 513 out-of-fold "
  "predictions, 416 were labelled validated interpolation, 69 elevated uncertainty and 28 no-use, with mean normalized errors 0.32, 0.46 and "
  "0.29 (Fig. 9c,d). [[HL]]Crucially, $d_{OOD}$ flags input-space covariate shift (epistemic extrapolation risk, e.g., sparse $\\beta=0^\\circ$ "
  "points that may still interpolate smoothly if local physics are gentle), whereas Run 26 is an in-support target-space metrology anomaly "
  "(elevated $T/|Q|$ ratio inside a dense design region); thus $d_{OOD}$ and interval width play distinct, non-redundant screening roles "
  "and do not guarantee low error inside anomalous records.[[/HL]]")
fig("Figure_09_conformal_support", "Figure 9. (a) Whole-group and plateau coverage against the nominal 0.95, (b) indicative interval width "
    "relative to target standard deviation, (c) error versus support distance by use class and (d) counts per class.")

h2("Derived Shaft Power, Harmonics and External Plausibility")
p("Projection through Eq. (11) gave zero identity residual and preserved the power clusters (Fig. 10a), and propagated intervals contained "
  "169 of 171 recorded powers (0.988; Fig. 10b). [[HL]]As noted in Section 2.5, zero residual and 169/171 coverage verify deterministic algebraic "
  "consistency with the torque prediction and its interval rather than independent validation of energy conservation.[[/HL]] In a grouped PIELM "
  "ablation, raising $\\lambda_p$ from 0 to 10 (32 hidden units) reduced the 95th-percentile power residual from 19.6 to 4.2 W with a "
  "[[HL]]negligible[[/HL]] change in mean NRMSE (0.574 to 0.578), illustrating Demonstration D2: exact output-layer projection enforces known algebraic "
  "identities cleanly without penalty-weight tuning, while soft penalties remain appropriate for uncertain or differential relations "
  "(Karniadakis et al., 2021; Wang et al., 2022). On the [[HL]]limited[[/HL]] 41-plateau (11-group) harmonic subset, heave amplitude was recovered "
  "($R^2=0.866$, phase error $3.0^\\circ$, immune to inter-DAQ clock offset because heave and wave elevation share the NI clock), whereas "
  "side-force and thrust amplitudes were not ($R^2=-0.971$, $-0.375$; Fig. 10c), illustrating Demonstration D3; this failure reflects the two "
  "confounded wave states and cross-DAQ phase jitter ($6.5^\\circ$–$36.4^\\circ$). Calm-water resistance differed from rescaled Tokyo 2015 "
  "values by 0.25–4.46% (Fig. 10d), consistent with facility and scale effects (ITTC, 2011; Terziev et al., 2022); this supports the drag "
  "channel only and does not validate the multivariate surrogate.")
fig("Figure_10_power_harmonic_plausibility", "Figure 10. (a) Recorded versus projected power, (b) propagated 95% power intervals, (c) "
    "harmonic-amplitude $R^2$ and (d) calm-water resistance against rescaled Tokyo 2015 values.")
p("The evidence is bounded by 40 groups, two coupled wave states, four zero-leeway plateaux, an undocumented sampling-rate difference, six "
  "thrust-inconsistent runs, [[HL]]high rudder repeatability noise[[/HL]], and reliance on measured shaft speed for power; all results are model-scale "
  "and specific to this campaign.")

# 4. CONCLUSIONS (Narrative format - Reviewer #3)
h1("CONCLUSIONS")
p("[[HL]]A metrology-aware machine-learning and uncertainty-screening workflow was developed and audited for experimental hull, propeller and "
  "rudder loads of the 1:60.96 KRISO Container Ship model across 43 towing-tank runs (171 plateaux, 40 indivisible condition groups). "
  "Reconciling three asynchronous data-acquisition systems on a cumulative-distance coordinate eliminated clock offsets up to 58.2 s, "
  "achieving a median stable-event duration difference of 0.019 s and bounding alignment-induced inter-DAQ encounter-phase uncertainty at "
  "6.5°–36.4°. Quantifying validation leakage demonstrated that random row-wise splitting understates condition-grouped error by 56.9%, "
  "confirming that the experimental condition group must define every training, selection and calibration barrier.[[/HL]]")
p("[[HL]]Benchmarking seven model families under strict group-separated validation revealed that expanding the multi-task Gaussian process to "
  "anisotropic ARD kernels closed its performance gap with the tree ensemble (NRMSE 0.521 versus 0.507), while low-variance domain "
  "physics-parametric (NRMSE 0.402) and ridge regression (0.431) baselines outperformed non-parametric learners on this 40-group dataset. "
  "A formal Type A and Type B metrology uncertainty budget across three replicate run pairs quantified the irreducible experimental floor "
  "(e.g., 10.19 N for hull side force) and demonstrated that high repeatability scatter (4.54 N drag, 10.77 N side force) explains why "
  "six-component rudder loads could not be learned reliably at the condition-group level. An advance-ratio-grounded thrust–torque screen "
  "(invariant across 2.5×–4.0× thresholds) isolated six physically inconsistent runs, and a strictly like-for-like 34-group evaluation "
  "confirmed that measurement inconsistency drives most of the thrust prediction error without inflating headline accuracy.[[/HL]]")
p("[[HL]]Finally, exact rotational projection enforced the shaft-power identity without penalty tuning, whereas structured operating-boundary "
  "holdouts confirmed that the surrogate cannot extrapolate beyond the tested propulsion envelope (withholding pot-550 raised NRMSE to 3.20, "
  "worse than a mean predictor). Rotating group-conformal intervals—interpreted strictly as indicative finite-sample bounds rather than "
  "calibrated guarantees—remain wide (1.9–6.1 standard deviations) given 40 exchangeable units, and support-distance labels screen input-space "
  "extrapolation rather than in-support sensor anomalies. Encounter-frequency heave harmonics were learnable on the 41-plateau subset, "
  "whereas side-force and thrust harmonics require future campaigns that vary wave amplitude and frequency independently on a unified clock. "
  "All models, bounds and use labels remain specific to this model-scale campaign.[[/HL]]")

NOMENCLATURE_LATIN = [
    ("$A$", "Incident-wave amplitude, m"), ("$A_1$", "First-harmonic response amplitude, response unit"),
    ("$a_s, a_c$", "Sine and cosine quadrature coefficients, response unit"), ("$B$", "Number of trees, –"),
    ("$D$", "Drag (resistance), N"), ("$D_p$", "Propeller diameter, m"), ("$d_{OOD}$", "Support (Mahalanobis) distance, –"),
    ("$Fn$", "Froude number, –"), ("$F_{x,R}, F_{y,R}$", "[[HL]]Rudder drag and side force, N[[/HL]]"),
    ("$f_0$", "Generated wave frequency, Hz"), ("$g$", "Gravitational acceleration, m s$^{-2}$"),
    ("$h$", "Tank water depth, m"), ("$J$", "[[HL]]Propeller advance ratio $U/(nD_p)$, –[[/HL]]"),
    ("$K_T, K_Q$", "Thrust and torque coefficients, –"), ("$k$", "Wavenumber, m$^{-1}$"),
    ("$L_{PP}$", "Length between perpendiculars, m"), ("$N^{*}$", "Dimensionless shaft-speed descriptor, –"),
    ("$n_{rpm}$", "Shaft speed, rev min$^{-1}$"), ("$P, \\hat{P}$", "Measured and [[HL]]predicted[[/HL]] shaft power, W"),
    ("$Q, \\hat{Q}$", "Measured and [[HL]]predicted[[/HL]] propeller torque, N m"), ("$R^2$", "Coefficient of determination, –"),
    ("$s_a$", "Cumulative stable-event distance, m"), ("$T$", "Propeller thrust, N"),
    ("$U$", "Model (carriage) speed, m s$^{-1}$"), ("$u_A, u_B, u_c$", "[[HL]]Type A, Type B and combined standard uncertainty[[/HL]]"),
    ("$Y_H$", "Hull side force, N"), ("$\\mathbf{z}$", "Input vector, –")]
NOMENCLATURE_GREEK = [
    ("$\\beta$", "Leeway angle, deg"), ("$\\delta$", "Rudder angle, deg"), ("$\\epsilon_w$", "Wave steepness $kA$, –"),
    ("$\\kappa$", "Relative wavenumber $kL_{PP}$, –"), ("$\\lambda, \\lambda_p$", "Ridge and physics weights, –"),
    ("$\\xi_a$", "Normalized event coordinate, –"), ("$\\rho$", "Water density, kg m$^{-3}$"), ("$\\phi_1$", "Harmonic phase, rad"),
    ("$\\omega_e$", "Encounter angular frequency, rad s$^{-1}$"), ("$\\Omega_e$", "Dimensionless encounter frequency, –")]
ABBREV = [("ARD", "[[HL]]Automatic relevance determination[[/HL]]"), ("DAQ", "Data-acquisition system"),
          ("IMU", "Inertial measurement unit"), ("KCS", "KRISO Container Ship"),
          ("kNN", "[[HL]]k-nearest neighbors[[/HL]]"), ("LR-MTGP", "Low-rank multi-task Gaussian process"),
          ("MO-ExtraTrees", "Multi-output extremely randomized trees"), ("NI", "National Instruments DAQ"),
          ("NRMSE", "Normalized root-mean-square error"), ("OOF", "Out-of-fold"),
          ("PIELM", "Physics-informed extreme-learning machine"), ("RMSE", "Root-mean-square error")]

REFS = [
 "Álvarez, M.A., Rosasco, L., and Lawrence, N.D., 2012. Kernels for vector-valued functions: A review. Foundations and Trends in Machine Learning, 4(3), pp. 195–266. https://doi.org/10.1561/2200000036.",
 "Angelopoulos, A.N., and Bates, S., 2023. Conformal prediction: A gentle introduction. Foundations and Trends in Machine Learning, 16(4), pp. 494–591. https://doi.org/10.1561/2200000101.",
 "Apley, D.W., and Zhu, J., 2020. Visualizing the effects of predictor variables in black box supervised learning models. Journal of the Royal Statistical Society Series B: Statistical Methodology, 82(4), pp. 1059–1086. https://doi.org/10.1111/rssb.12377.",
 "Barber, R.F., Candès, E.J., Ramdas, A., and Tibshirani, R.J., 2021. Predictive inference with the jackknife+. The Annals of Statistics, 49(1), pp. 486–507. https://doi.org/10.1214/20-AOS1965.",
 "Bonilla, E.V., Chai, K.M.A., and Williams, C.K.I., 2007. Multi-task Gaussian process prediction. In: Advances in Neural Information Processing Systems 20 (NIPS 2007). Vancouver, Canada, pp. 153–160.",
 "Breiman, L., 2001. Random forests. Machine Learning, 45(1), pp. 5–32. https://doi.org/10.1023/A:1010933404324.",
 "Brunton, S.L., Noack, B.R., and Koumoutsakos, P., 2020. Machine learning for fluid mechanics. Annual Review of Fluid Mechanics, 52, pp. 477–508. https://doi.org/10.1146/annurev-fluid-010719-060214.",
 "Coleman, H.W., and Steele, W.G., 2018. Experimentation, Validation, and Uncertainty Analysis for Engineers. 4th ed. Hoboken, NJ: John Wiley and Sons. https://doi.org/10.1002/9781119417989.",
 "Faltinsen, O.M., 1990. Sea Loads on Ships and Offshore Structures. Cambridge: Cambridge University Press. ISBN-13: 978-0521458702.",
 "Geurts, P., Ernst, D., and Wehenkel, L., 2006. Extremely randomized trees. Machine Learning, 63(1), pp. 3–42. https://doi.org/10.1007/s10994-006-6226-1.",
 "Harris, C.R., Millman, K.J., van der Walt, S.J., Gommers, R., Virtanen, P., Cournapeau, D., et al., 2020. Array programming with NumPy. Nature, 585, pp. 357–362. https://doi.org/10.1038/s41586-020-2649-2.",
 "Hino, T., Stern, F., Larsson, L., Visonneau, M., Hirata, N., and Kim, J. (eds.), 2021. Numerical Ship Hydrodynamics: An Assessment of the Tokyo 2015 Workshop. Lecture Notes in Applied and Computational Mechanics, Vol. 94. Cham: Springer. https://doi.org/10.1007/978-3-030-47572-7.",
 "Hjort, A., Williams, J.P., and Pensar, J., 2024. Clustered conformal prediction for the housing market. In: Proceedings of the Thirteenth Symposium on Conformal and Probabilistic Prediction with Applications. Proceedings of Machine Learning Research, 230, pp. 366–386. https://proceedings.mlr.press/v230/hjort24a.html.",
 "Hosseinzadeh, S., Turnock, S., Lee, H., and Olvera, R., 2024. Experimental dataset of a model-scale ship in calm water and waves [Dataset]. University of Southampton ePrints. https://doi.org/10.5258/SOTON/D3076.",
 "Hosseinzadeh, S., Turnock, S., Lee, H., and Olvera, R., 2025a. Experimental dataset of a model-scale ship in calm water and waves. Data in Brief, 58, P. 111257. https://doi.org/10.1016/j.dib.2024.111257.",
 "Hosseinzadeh, S., Hudson, D., Turnock, S.R., Prince, M., and Banks, J., 2025b. Influence of hull–propeller–rudder interaction on the self-propulsion of wind-assisted ships. Physics of Fluids, 37(8), P. 087216. https://doi.org/10.1063/5.0281083.",
 "Huang, G.-B., Zhu, Q.-Y., and Siew, C.-K., 2006. Extreme learning machine: Theory and applications. Neurocomputing, 70(1–3), pp. 489–501. https://doi.org/10.1016/j.neucom.2005.12.126.",
 "Hunter, J.D., 2007. Matplotlib: A 2D graphics environment. Computing in Science and Engineering, 9(3), pp. 90–95. https://doi.org/10.1109/MCSE.2007.55.",
 "IMO, 2023. 2023 IMO Strategy on Reduction of GHG Emissions from Ships. Resolution MEPC.377(80). London: International Maritime Organization.",
 "ITTC, 2011. Recommended Procedures and Guidelines 7.5-02-02-01: Resistance Test. International Towing Tank Conference.",
 "Kapoor, S., and Narayanan, A., 2023. Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 4(9), P. 100804. https://doi.org/10.1016/j.patter.2023.100804.",
 "Karniadakis, G.E., Kevrekidis, I.G., Lu, L., Perdikaris, P., Wang, S., and Yang, L., 2021. Physics-informed machine learning. Nature Reviews Physics, 3(6), pp. 422–440. https://doi.org/10.1038/s42254-021-00314-5.",
 "Kim, W.J., Van, S.H., and Kim, D.H., 2001. Measurement of flows around modern commercial ship models. Experiments in Fluids, 31(5), pp. 567–578. https://doi.org/10.1007/s003480100332.",
 "Király, P., and Tóth, G., 2025. Being aware of data leakage and cross-validation scaling in chemometric model validation. Journal of Chemometrics, 39(4), P. e70026. https://doi.org/10.1002/cem.70026.",
 "Lei, J., G’Sell, M., Rinaldo, A., Tibshirani, R.J., and Wasserman, L., 2018. Distribution-free predictive inference for regression. Journal of the American Statistical Association, 113(523), pp. 1094–1111. https://doi.org/10.1080/01621459.2017.1307116.",
 "Malas, B., Creasey, L., Buckland, D., and Turnock, S.R., 2024. Design, development and commissioning of the Boldrewood towing tank – A decade of endeavour. International Journal of Maritime Engineering, 165(A3), pp. 255–272. https://doi.org/10.5750/ijme.v165iA3.1248.",
 "McKinney, W., 2010. Data structures for statistical computing in Python. In: Proceedings of the 9th Python in Science Conference. Austin, TX, USA, pp. 56–61. https://doi.org/10.25080/Majora-92bf1922-00a.",
 "Molland, A.F., Turnock, S.R., and Hudson, D.A., 2017. Ship Resistance and Propulsion: Practical Estimation of Ship Propulsive Power. 2nd ed. Cambridge: Cambridge University Press. https://doi.org/10.1017/9781316494196.",
 "Oberkampf, W.L., and Roy, C.J., 2010. Verification and Validation in Scientific Computing. Cambridge: Cambridge University Press. https://doi.org/10.1017/CBO9780511760396.",
 "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al., 2011. Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, pp. 2825–2830.",
 "Raissi, M., Perdikaris, P., and Karniadakis, G.E., 2019. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378, pp. 686–707. https://doi.org/10.1016/j.jcp.2018.10.045.",
 "Rasmussen, C.E., and Williams, C.K.I., 2006. Gaussian Processes for Machine Learning. Cambridge, MA: MIT Press. ISBN-13: 978-0262182539.",
 "Roberts, D.R., Bahn, V., Ciuti, S., Boyce, M.S., Elith, J., Guillera-Arroita, G., et al., 2017. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40(8), pp. 913–929. https://doi.org/10.1111/ecog.02881.",
 "Terziev, M., Tezdogan, T., and Incecik, A., 2022. Scale effects and full-scale ship hydrodynamics: A review. Ocean Engineering, 245, P. 110496. https://doi.org/10.1016/j.oceaneng.2021.110496.",
 "Turnock, S., Hosseinzadeh, S., Zhang, Y., Bowker, J., Buckland, D., Gregory, M., and Townsend, N., 2024. Hull-propeller-rudder interactions: Time-accurate data of a scaled model ship in waves. Ocean Engineering, 312, P. 119258. https://doi.org/10.1016/j.oceaneng.2024.119258.",
 "Virtanen, P., Gommers, R., Oliphant, T.E., Haberland, M., Reddy, T., Cournapeau, D., et al., 2020. SciPy 1.0: Fundamental algorithms for scientific computing in Python. Nature Methods, 17(3), pp. 261–272. https://doi.org/10.1038/s41592-019-0686-2.",
 "Vovk, V., Gammerman, A., and Shafer, G., 2005. Algorithmic Learning in a Random World. New York: Springer. https://doi.org/10.1007/b106715.",
 "Wang, S., Yu, X., and Perdikaris, P., 2022. When and why PINNs fail to train: A neural tangent kernel perspective. Journal of Computational Physics, 449, P. 110768. https://doi.org/10.1016/j.jcp.2021.110768.",
 "Welch, P.D., 1967. The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms. IEEE Transactions on Audio and Electroacoustics, 15(2), pp. 70–73. https://doi.org/10.1109/TAU.1967.1161901.",
]

AR_TITLE = "تعلّم آلي واعٍ بالقياسات لأحمال البدن والمروحة والدفة التجريبية لسفينة حاويات في أمواج منتظمة"
AR_ABSTRACT = (
    "[[HL]]قد تُظهر النماذج البديلة القائمة على التعلّم الآلي لأحمال حوض السحب دقةً متفائلةً بصورةٍ غير واقعية عندما تُعامَل منظومات اقتناء البيانات "
    "غير المتزامنة وظروف التشغيل المتكررة كعيّنات مستقلة. تطوّر هذه الدراسة إطاراً واعياً بالقياسات للتنبؤ بالأحمال المترابطة للبدن والمروحة "
    "والدفة لنموذج سفينة الحاويات KCS بمقياس 1:60.96 المُختبَر بزوايا انحراف جانبي (leeway) في المياه الهادئة وفي حالتين من الأمواج الأمامية "
    "المنتظمة ضمن حملة تجريبية محدّدة تضم 43 تجربة (171 هضبة متساوية المسافة ومجمّعة في 40 ظرفاً هيدروديناميكياً غير قابل للتجزئة). تم رصد "
    "أحداث السحب المستقر بشكل منفصل على ثلاث ساعات اقتناء بيانات ومُحاذاتها على إحداثي المسافة التراكمية، مع إعداد ميزانية عدم يقين قياسية "
    "(النوعان A وB) وحدود خطأ طور التلاقي. أظهر التحقق المتقاطع المُجمّع (3×5) أن التقسيم العشوائي للصفوف يُقلّل خطأ التحقق المُجمّع بنسبة "
    "56.9%، وأن النموذج البارامتري الفيزيائي (NRMSE = 0.402) وانحدار ريدج (0.431) تفوّقا على الأشجار العشوائية المتطرفة متعددة المخرجات (0.507) "
    "والعملية الغاوسية متعددة المهام الموسّعة (0.521) ضمن هذه العيّنة المحدودة، في حين فُرضت متطابقة قدرة العمود بإسقاط دوراني دقيق وحدّ تشتّت "
    "التكرارية التجريبية من قابلية تعلّم أحمال الدفة. وكشف فحص اتساق الدفع والعزم المستند إلى نسبة التقدّم عن ست تجارب غير متسقة قياسياً جرى "
    "تقييم أثرها بمقارنة متكافئة على المجموعات الـ34 السليمة، كما وفّرت فترات التنبؤ المطابِق الدوّارة على مستوى المجموعات حدوداً استرشادية لعدم "
    "اليقين إلى جانب مؤشر مسافة الدعم لتحديد نطاق الاستخدام الصالح ضمن هذه الحملة النموذجية.[[/HL]]"
)
AR_KEYWORDS = "التحقق المتقاطع المُجمّع، التنبؤ المطابِق، تداخل البدن والمروحة والدفة، سفينة الحاويات KCS، قياسات حوض السحب"

# ==============================================================================# PANDOC -> OMML MATH CONVERSION
# ==============================================================================
MATH = {}
def collect_math():
    snippets = set()
    def scan(t):
        t_clean = t.replace("[[HL]]", "").replace("[[/HL]]", "")
        for m in re.finditer(r'\$([^$]+)\$', t_clean):
            s = m.group(1)
            if not re.fullmatch(r'\^\{(-?\d)\}', s):
                snippets.add(('i', s))
    scan(TITLE); scan(ABSTRACT)
    for b in BLOCKS:
        if b[0] in ('h1', 'h2', 'p'): scan(b[1])
        elif b[0] == 'eq': snippets.add(('d', b[1]))
        elif b[0] == 'fig': scan(b[2])
        elif b[0] == 'table':
            scan(b[1])
            for h in b[2]: scan(h)
            for r in b[3]:
                for c in r: scan(c)
    for s, d in NOMENCLATURE_LATIN + NOMENCLATURE_GREEK + ABBREV:
        scan(s); scan(d)

    snippets = sorted(snippets)
    fix = lambda s: re.sub(r'_\{(rpm|OOD|sea|prop|task|train|PP)\}', r'_{\\mathrm{\1}}', s)
    md = '\n\n'.join((f'${fix(s)}$' if k == 'i' else f'$${fix(s)}$$') for k, s in snippets)
    (TMP_DIR / 'math.md').write_text(md, encoding='utf-8')
    subprocess.run(['pandoc', str(TMP_DIR / 'math.md'), '-o', str(TMP_DIR / 'math.docx')], check=True)
    x = etree.fromstring(zipfile.ZipFile(TMP_DIR / 'math.docx').read('word/document.xml'))
    paras = x.findall(f'.//{{{W_NS}}}body/{{{W_NS}}}p')
    assert len(paras) == len(snippets), (len(paras), len(snippets))
    for (k, s), pr in zip(snippets, paras):
        om = pr.find(f'.//{{{M_NS}}}oMath')
        assert om is not None, s
        MATH[(k, s)] = om

def omml(kind, s, size=22, highlight=False):
    om = copy.deepcopy(MATH[(kind, s)])
    for r in om.iter(f'{{{M_NS}}}r'):
        rpr = r.find(f'{{{W_NS}}}rPr')
        if rpr is None:
            rpr = etree.SubElement(r, f'{{{W_NS}}}rPr')
            r.remove(rpr)
            r.insert(1 if r.find(f'{{{M_NS}}}rPr') is not None else 0, rpr)
        for tag in ('rFonts', 'sz', 'szCs', 'highlight'):
            e = rpr.find(f'{{{W_NS}}}{tag}')
            if e is not None: rpr.remove(e)
        f = etree.SubElement(rpr, f'{{{W_NS}}}rFonts')
        f.set(f'{{{W_NS}}}ascii', 'Cambria Math'); f.set(f'{{{W_NS}}}hAnsi', 'Cambria Math')
        z = etree.SubElement(rpr, f'{{{W_NS}}}sz'); z.set(f'{{{W_NS}}}val', str(size))
        z = etree.SubElement(rpr, f'{{{W_NS}}}szCs'); z.set(f'{{{W_NS}}}val', str(size))
        if highlight:
            hl = etree.SubElement(rpr, f'{{{W_NS}}}highlight'); hl.set(f'{{{W_NS}}}val', 'yellow')
    return om

def add_run(p, text, size=11, bold=False, italic=False, sup=False, highlight=False, font='Cambria', rtl=False):
    r = p.add_run(text)
    r.font.name = font; r.font.size = Pt(size)
    if bold: r.bold = True
    if italic: r.italic = True
    if sup: r.font.superscript = True
    rpr = r._r.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None: rf = etree.SubElement(rpr, qn('w:rFonts'))
    rf.set(qn('w:ascii'), font); rf.set(qn('w:hAnsi'), font)
    rf.set(qn('w:cs'), 'Simplified Arabic' if rtl else font)
    if rtl:
        rpr.append(parse_xml(f'<w:rtl {nsdecls("w")}/>'))
        rpr.append(parse_xml(f'<w:szCs {nsdecls("w")} w:val="{int(size*2)}"/>'))
        if bold: rpr.append(parse_xml(f'<w:bCs {nsdecls("w")}/>'))
    if highlight:
        rpr.append(parse_xml(f'<w:highlight {nsdecls("w")} w:val="yellow"/>'))
    return r

def rich(p, text, size=11, bold=False, italic=False, rtl=False):
    """Parses {{yellow highlight}} spans and $math$ spans cleanly."""
    # Split by {{...}}
    parts = re.split(r'(\[\[HL\]\].*?\[\[/HL\]\])', text, flags=re.S)
    for part in parts:
        if not part: continue
        hl = False
        if part.startswith('[[HL]]') and part.endswith('[[/HL]]'):
            hl = True
            part = part[6:-7]
        pos = 0
        for m in re.finditer(r'\$([^$]+)\$', part):
            if m.start() > pos:
                add_run(p, part[pos:m.start()], size, bold, italic, highlight=hl, rtl=rtl)
            s = m.group(1)
            sm = re.fullmatch(r'\^\{(-?\d)\}', s)
            if sm:
                add_run(p, sm.group(1).replace('-', '−'), size, bold, italic, sup=True, highlight=hl, rtl=rtl)
            else:
                p._p.append(omml('i', s, int(size * 2), highlight=hl))
            pos = m.end()
        if pos < len(part):
            add_run(p, part[pos:], size, bold, italic, highlight=hl, rtl=rtl)

def fmt_p(p, align='both', before=0, after=4, keep_next=False, hanging=None, rtl=False):
    pf = p.paragraph_format
    pf.alignment = {'both': WD_ALIGN_PARAGRAPH.JUSTIFY, 'center': WD_ALIGN_PARAGRAPH.CENTER,
                    'left': WD_ALIGN_PARAGRAPH.LEFT, 'right': WD_ALIGN_PARAGRAPH.RIGHT}[align]
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.08
    if keep_next: pf.keep_with_next = True
    if hanging is not None:
        pf.left_indent = Pt(hanging); pf.first_line_indent = Pt(-hanging)
    if rtl:
        p._p.get_or_add_pPr().append(parse_xml(f'<w:bidi {nsdecls("w")} w:val="1"/>'))
    return p

def set_grid(t, widths_in):
    tblPr = t._tbl.tblPr
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    for row in t.rows:
        for c, w in zip(row.cells, widths_in):
            c.width = Inches(w)

def main():
    collect_math()
    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85); sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85); sec.right_margin = Inches(0.85)

    # Title
    pt = fmt_p(doc.add_paragraph(), 'center', before=0, after=8)
    rich(pt, TITLE, size=14, bold=True)

    # Abstract
    pa_h = fmt_p(doc.add_paragraph(), 'left', before=4, after=3, keep_next=True)
    add_run(pa_h, "ABSTRACT", size=11.5, bold=True)
    pa = fmt_p(doc.add_paragraph(), 'both', before=0, after=4)
    rich(pa, ABSTRACT, size=10.5)
    pk = fmt_p(doc.add_paragraph(), 'both', before=0, after=8)
    add_run(pk, "Keywords: ", size=10.5, bold=True)
    add_run(pk, KEYWORDS, size=10.5)

    # Body
    sec_num = [0, 0]
    for b in BLOCKS:
        k = b[0]
        if k == 'h1':
            sec_num[0] += 1; sec_num[1] = 0
            ph = fmt_p(doc.add_paragraph(), 'left', before=10, after=4, keep_next=True)
            add_run(ph, f"{sec_num[0]}. {b[1]}", size=12, bold=True)
        elif k == 'h2':
            sec_num[1] += 1
            ph = fmt_p(doc.add_paragraph(), 'left', before=8, after=3, keep_next=True)
            rich(ph, f"{sec_num[0]}.{sec_num[1]} {b[1]}", size=11, bold=True)
        elif k == 'p':
            pp = fmt_p(doc.add_paragraph(), 'both', before=0, after=4)
            rich(pp, b[1], size=11)
        elif k == 'eq':
            pe = fmt_p(doc.add_paragraph(), 'left', before=5, after=5)
            ppr = pe._p.get_or_add_pPr()
            ppr.append(parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="center" w:pos="{TEXT_W // 2}"/><w:tab w:val="right" w:pos="{TEXT_W}"/></w:tabs>'))
            add_run(pe, '\t', size=11)
            pe._p.append(omml('d', b[1], size=22))
            add_run(pe, f'\t({b[2]})', size=11)
        elif k == 'fig':
            fname, cap, w_in = b[1], b[2], b[3]
            pf = fmt_p(doc.add_paragraph(), 'center', before=6, after=2, keep_next=True)
            pf.add_run().add_picture(str(FIG_PNG / f"{fname}.png"), width=Inches(w_in))
            pc = fmt_p(doc.add_paragraph(), 'center', before=2, after=8)
            m = re.match(r'(Figure \d+\.)(.*)', cap, re.S)
            add_run(pc, m.group(1), size=10.5, bold=True)
            rich(pc, m.group(2), size=10.5)
        elif k == 'table':
            cap, header, rows, widths = b[1], b[2], b[3], b[4]
            pc = fmt_p(doc.add_paragraph(), 'center', before=6, after=3, keep_next=True)
            rich(pc, cap, size=10.5, bold=True)
            t = doc.add_table(rows=1 + len(rows), cols=len(header))
            t.style = 'Table Grid'; t.alignment = 1
            widths = widths or [6.5 / len(header)] * len(header)
            set_grid(t, widths)
            for j, h in enumerate(header):
                c = t.rows[0].cells[j]; cp = c.paragraphs[0]
                fmt_p(cp, 'center', before=2, after=2)
                rich(cp, h, size=9.5, bold=True)
                c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="E7EEF5"/>'))
            for i, r in enumerate(rows):
                for j, val in enumerate(r):
                    c = t.rows[i + 1].cells[j]; cp = c.paragraphs[0]
                    fmt_p(cp, 'left' if j == 0 else 'center', before=1.5, after=1.5)
                    rich(cp, val, size=9.5)
            fmt_p(doc.add_paragraph(), 'both', before=0, after=3)

    # Nomenclature
    pn = fmt_p(doc.add_paragraph(), 'left', before=10, after=4, keep_next=True)
    add_run(pn, "NOMENCLATURE", size=12, bold=True)
    left = [('', 'Latin symbols')] + NOMENCLATURE_LATIN
    right = [('', 'Greek symbols')] + NOMENCLATURE_GREEK + [('', 'Abbreviations')] + ABBREV
    n_rows = max(len(left), len(right))
    left += [('', '')] * (n_rows - len(left))
    right += [('', '')] * (n_rows - len(right))
    tn = doc.add_table(rows=n_rows + 1, cols=4)
    tn.style = 'Table Grid'; tn.alignment = 1
    set_grid(tn, [0.85, 2.40, 0.95, 2.30])
    for j, h in enumerate(['Symbol', 'Description', 'Symbol', 'Description']):
        c = tn.rows[0].cells[j]; cp = c.paragraphs[0]; fmt_p(cp, 'left', before=1, after=1)
        add_run(cp, h, size=9.5, bold=True)
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="E7EEF5"/>'))
    for i in range(n_rows):
        for j, (s, d) in enumerate([left[i], right[i]]):
            for jj, txt in enumerate([s, d]):
                c = tn.rows[i + 1].cells[2 * j + jj]; cp = c.paragraphs[0]; fmt_p(cp, 'left', before=1, after=1)
                is_hdr = txt in ('Latin symbols', 'Greek symbols', 'Abbreviations')
                rich(cp, txt, size=9.0, bold=is_hdr)

    # References
    pr_h = fmt_p(doc.add_paragraph(), 'left', before=10, after=4, keep_next=True)
    add_run(pr_h, "REFERENCES", size=12, bold=True)
    for ref in sorted(REFS, key=lambda s: s.replace('Á', 'A').lower()):
        pr = fmt_p(doc.add_paragraph(), 'left', before=0, after=2, hanging=18)
        add_run(pr, ref, size=10)

    # Arabic Page (Page Break)
    doc.add_page_break()
    par_t = fmt_p(doc.add_paragraph(), 'center', before=4, after=6, rtl=True)
    rich(par_t, AR_TITLE, size=14, bold=True, rtl=True)
    par_h = fmt_p(doc.add_paragraph(), 'right', before=4, after=3, rtl=True)
    add_run(par_h, "الخلاصة", size=12, bold=True, rtl=True)
    par_b = fmt_p(doc.add_paragraph(), 'both', before=0, after=4, rtl=True)
    rich(par_b, AR_ABSTRACT, size=11, rtl=True)
    par_k = fmt_p(doc.add_paragraph(), 'right', before=2, after=4, rtl=True)
    add_run(par_k, "الكلمات المفتاحية: ", size=11, bold=True, rtl=True)
    add_run(par_k, AR_KEYWORDS, size=11, rtl=True)

    doc.save(OUT_DOCX)
    print(f"Saved revised yellow-highlighted manuscript: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
