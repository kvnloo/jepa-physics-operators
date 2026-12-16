# Claim–evidence audit map

[Manuscript](../paper/paper.tex) · [Receipt manifest](../receipts/manifest.json) · [Offline audit](../scripts/audit_claims.py) · [Mathematical checks](../src/jepa_ops/theorems.py)

The IDs below follow the paper. Percentages describe task success unless an endpoint is named. **pp** means percentage points. An ordered pair of seed results always lists **11 then 29**. Differences and intervals use the units given in their row. Decimal rates such as 0.6013 are fractions. Costs are in USD.

- **Scope.** The 15 studies are FES-JEPA, Exp 1–4, WC1–5, W4A, W4B and WC6–8. R5-1 is an earlier, separately sealed comparison. The mathematical examples are checks inside these studies.
- **Unit.** A family is the replication unit for a family sign test. Tapes are matched random inputs. Seeds repeat training on shared evaluation families. Neither seeds nor time steps multiply the number of independent families.
- **Inference.** The p-values are the reported tails. Intervals are 95% unless stated otherwise. For a deterministic identity, numerical audit, predeclared threshold or descriptive result, the comparison itself is the check. No unreported p-value is imputed.
- **Decision.** PASS or KEEP applies only to the indicated gate. KILL records a failed claim. INCONCLUSIVE marks missing evidence. A mechanistic comparison can survive a benchmark admission failure only as a labeled diagnostic.
- **Provenance.** Record paths are relative to [`receipts/`](../receipts/). A file link followed by an arrow names the key inside its `sources` object. For example, `w4a.json` → `p2_analysis.json`, `study.arms` means `receipts/w4a.json#/sources/p2_analysis.json/study/arms`. The ledger and manifest use top-level fields. Where a report supplies information beyond the retained JSON, the row identifies the limit explicitly. Offline arithmetic checks cannot regenerate missing trajectories.

## Mathematical checks

After installation, `python -m jepa_ops.theorems` exercises the finite examples in [`theorems.py`](../src/jepa_ops/theorems.py) using [`operators.py`](../src/jepa_ops/operators.py). The paper gives the proofs. A numerical fixture checks the construction under its stated assumptions.

| Claim | Executable entry point | What can be verified without training |
|---|---|---|
| C4, C7 | `fes_moment_pair_recovery` | Local translation, equal centroids, opposite cross-covariances and unordered recovery. The code also uses a translated and rescaled pair. |
| C9 | `wc6_sym3_ghost` | Axial null direction, distinct vs redundant fourth plane, mixed cubic and reconstruction. |
| C12a | `ring_action_bellman_vs_naive_fk` | Forward physical cost, backward action choice and deterministic parity. |
| C13 | `mori_zwanzig_identity`, `thin_qr_cca_precision` | Hidden-state elimination and numerical precision of the spectral calculation. |
| C14 | `wc1_cyclic_monotonicity` | Pairwise feasibility and positive cycle on the same probes. |
| C15 | `wc2_defensive_is` | Exact paired difference, defensive support and enumerated variance under competing proposals. |
| C16 | `wc3_signature` | Signed lift of the nested word and its inverse, and ordered concatenation. |
| C17 | `wc4_first_exit` | Identical endpoints, unequal first departures and survival mass. |
| C18 | `wc5_persistent_dro` | Reversal of the preferred decision under a persistent adverse prior. |
| C19 | `w4a_enumeration_and_associativity` | Hard intervention rates, associativity and probability conservation. |
| C35 | `wc8_two_port_lcp` | Distinct complementarity solutions with identical diagonal responses. |
| C36a | `wc7_evalue` | Exact null crossing count and both persistent polarities. |

## Admission and spatial geometry

| ID and paper | Population and claim | Exact evidence or test | Receipt and interpretation |
|---|---|---|---|
| **C1** §2.1 | Earlier `wmaudit` inventory, 38 benchmark entries | 19 passed floor, 18 straight, 0 lookup, 0 combined admission. | [Inventory excerpt](#inventory-excerpt), `existing_wmaudit_reports`. Historical inventory, including variants. No population-wide inference. |
| **C2** §2.1 | Exp 1, five families, 4 seeds × 50 tasks per family | 5/5 KEEP. Each oracle 200/200. Random, straight and pixel lookup 0 throughout. State lookup 3/200 on multi-door, 0 elsewhere. All at or below 30, oracle cutoff 196. | [`w1_exp1.json`](../receipts/w1_exp1.json) → `exp1_receipt.json`, `certification.families`. Zero layout overlap and zero geometry disagreements. Benchmark admission only. |
| **C3** §§2.1, 6.5 | Exp 1 warm sweep, 4,096 environments, horizon 128, 32 configurations | 50,331,648 steps, 204,749,339.2015822 steps/s. Repriced EU-West4 yield 57.56× versus ideal eight-core on-demand CPU. US-South scenario about 223×. | [`w1_exp1.json`](../receipts/w1_exp1.json) → `exp1_receipt.json`, `sweep_and_throughput`. Early 211.48× used the wrong region price. Repricing in C37. The CPU reference extrapolates one core. |
| **C4** §3.1 | FES-JEPA on unseen L1 and L2, 200 paired tasks each | 200/200 versus B0 21 and 16. Gains +89.5 and +92.0 pp. Two-sided exact McNemar p = 2.61e-54 and 8.16e-56. Floor .015, ceiling 1.0, zero solved at reset. Strongest covered lookup .1218274111675127 and .16751269035532992. Pixel lookup 0.0% and 1.5%, planning lookup 1.5% both, p = 9.96e-60 against planning lookup on each. | [`a100.json`](../receipts/a100.json) → `fes_jepa_grid9_wmaudit_receipt.json`, `wmaudit_multimaze_certification`, `paired_mcnemar_a1`. KEEP for FES, REJECT for B0. |
| **C5** §3.1 | Standard Grid9 regression, ten panels of 200 | 1,982/2,000 (99.10%), 10/10 within 2 pp of best. Far L1 and L2 each 192/200, Wilson [92.3%, 98.0%], paired p = 1 against reference. | [`a100.json`](../receipts/a100.json) → `fes_jepa_grid9_wmaudit_receipt.json`, `grid9_regression` and `grid9_summary`. Regression coverage is distinct from admission. |
| **C6** §3.1 | Four zero-shot topology conditions | Shifted columns 100%, four-room cross 100%, random 14 walls 88.6%, horizontal walls 67–73%. | [`a100.json`](../receipts/a100.json) → `fes_jepa_grid9_wmaudit_receipt.json` is the related maze record. The extreme rates are from the Waves 1–3 synthesis only. No matching paired denominator or tail in that record. Descriptive. |
| **C7** §3.2 | Exp 2 twins, 200 paired tasks per arm | Moment 185 (92.5%), local map 45 (22.5%), sham 3 (1.5%), centroid and heatmap 0 each. Candidate-only wins 140, 182, 185 and 185, respectively, no reference-only wins. Holm McNemar p = 1.4349296274686127e-42, 6.525304467998525e-55, 1.6313261169996311e-55 and 1.6313261169996311e-55. The unadjusted centroid p is 4.078315292499078e-56. | [`w1_exp2.json`](../receipts/w1_exp2.json) → `exp2_receipt.json`, `benchmarks.repeated_obj_twins.mcnemar_moment_vs`. PASS. Pair inversion assumes equal mass and known common blur. |
| **C8** §§2.3, 3.2 | Exp 2, 3 task sets × 5 arms, 200 each, FP32 batch 64 | All 15 cells complete. Moment, local and sham 200/200 on both mazes. Centroid 14 and 16, heatmap 5 and 6. Moment versus local p = 1 on each. Probe separation 1.1218 versus 2.95e-13. Dynamic max difference 4.77e-7, static 0.0. | [`w1_exp2.json`](../receipts/w1_exp2.json) → `exp2_receipt.json`, `benchmarks`, `canonical_matched_centroid_pixel_probes`, `batch_leakage_audit_fp32`. PASS under 1e-5 tolerance. |
| **C9** §3.3 | WC6 exact projection and 483 accepted rigs | Three axial planes rank 9, four distinct planes rank 10. Canonical condition number 2.70. Maximum pre-pixel FP64 error 3.504464236018675e-15 and TPU FP32 error 1.1920928955078125e-07. | [`wc6.json`](../receipts/wc6.json) → `gates.json` and [`wc6.json`](../receipts/wc6.json) → `recon.json`. Check `exact_ghost` and `prepixel_fp64`. Rigs above condition number 50 count as failed deliveries. |
| **C10** §3.3 | WC6, 32 families × 128 tapes × 4 bays per seed | Sign 100%, abstention 0%, three-view control 49.6% and 49.9%. MSE reduction 99.8% against each challenger. Active vs sham +93.09 [92.29, 93.87] and +92.87 [92.21, 93.55] pp. Vs transformer +92.63 [91.63, 93.55] and +91.99 [91.06, 92.85] pp. All four 32/32, one-sided sign p = 2.33e-10. | [`wc6.json`](../receipts/wc6.json) → `train_seed11.json` and [`wc6.json`](../receipts/wc6.json) → `train_seed29.json`, `sealed.summary` and `comparisons`. Learning PASS. Analytic reference ties physical SR, gap 0.00 pp, p = 1. |
| **C11** §3.3 | WC6 fixed versus active on same panel, plus 64-tape stress tests | Active 98.6% and 98.5% raw, 96.2% and 96.1% after fee. Fixed 98.5% and 98.4%. Paired −2.24 [−2.63, −1.84] and −2.29 [−2.67, −1.89] pp, 0/32, one-sided p = 1 both. Jitter 98.7/98.5%, missing 92.5/92.9%, perspective 96.9/96.9%, triple noise 0/0%. | [`wc6.json`](../receipts/wc6.json) → `train_seed11.json` and [`wc6.json`](../receipts/wc6.json) → `train_seed29.json`, `comparisons` and `stress`. Active KILL against +3 pp. Under perspective the seed-29 negative control reaches 64.7% sign. Noise defeats even the analytic socket test. |

### Inventory excerpt

For C1 the following fields are transcribed from the existing-report summary of `wmaudit_gate_receipt.json`. They describe the collection screened before generating new families. The two multi-maze candidate records in C4 cover a separate experiment.

```json
{
  "existing_wmaudit_reports": {
    "floor_pass_count": 19,
    "lookup_pass_count": 0,
    "octave_pregate_pass_count": 0,
    "straight_pass_count": 18,
    "total_benchmarks": 38,
    "wmaudit_clean_count": 0
  }
}
```

## Dynamics, planning and risk

| ID and paper | Population and claim | Exact evidence or test | Receipt and interpretation |
|---|---|---|---|
| **C12a** §4.1 | Exp 3, 20-state ring, horizon 16, failure .15, temperature 1 | Linear FK risky action 96.0935%, crash 69.15%, physical cost 74.22. Corrected risky action probability 2.521e-7, crash probability 3.88e-8, cost 12.75. Deterministic max value difference 0.0. | [`w2_exp3.json`](../receipts/w2_exp3.json) → `phase0_cpu_verification.json`. Exact transition propagation in FP64, no sampling test. |
| **C12b** §4.1 | Exp 3, 32 × 16 discrete and 16 × 16 continuous episodes per arm | Dense success 100.00/92.58%, crash 0/0%. CEM 11.91/10.16%, linear FK 33.98/21.48% with 55.66/56.64% crashes. Corrected vs CEM +88.09/+82.42 pp. CPU FP64 non-tie agreement 100%, SR gap 0.00 pp. | [`w2_exp3.json`](../receipts/w2_exp3.json) → `exp3_results.json` and [`w2_exp3.json`](../receipts/w2_exp3.json) → `independent_cpu_fp64_audit.json`. PASS. Separate 64-episode linear FK check had 75.00% crashes. |
| **C13** §4.2 | Exp 4, 256 train and 64 held-out mazes, 4 seeds × 64 episodes per arm | 74.22% versus SIGReg 27.34%, vanilla 16.41%, shuffled 0.39%, Bayes 79.69%. Nuisance drop 100%, wall retention 99.51%, late wind accuracy 90.39%, future leakage 0.0. Linear reconstruction error 2.84e-14. | [`w2_exp4.json`](../receipts/w2_exp4.json) → `exp4_results.json`, `hidden_wind_planning_unseen` and `representation_audit_unseen`, plus [`w2_exp3.json`](../receipts/w2_exp3.json) → `phase0_cpu_verification.json`. PASS. Baseline and proposed crash rates 12.11%. |
| **C14** §4.3 | WC1, 8 rational probes, 128 train and 32 sealed geometries, 256 probes per geometry, 640 control episodes | Circulation 4, maximum mean 1, pair violation 0. RMSE reductions 40.58/48.81%, 32/32 wins. SR 75.3/75.5% vs 17.8/17.8% and sham 65.8/67.8%. Control wins 29/32 and 26/32. | [`wc1.json`](../receipts/wc1.json) → `counterexamples_cpu_receipt.json` and [`wc1.json`](../receipts/wc1.json) → `wc1_results.json`. PASS on convex family means. Only 31/32 and 30/32 individual geometries below 1e-3. Padding 8→128, coupled-port failure C31. |
| **C15** §4.4 | WC2, 65,536-tape example and 32 × 65,536 physical rollouts | Fixture 115.97× variance reduction, marginal targeting 3.20× worse. Learned geometric reductions 18.50/18.70×, full campaign gains 7.55/9.51×, bias ≤3.47e-18, 32/32 wins. | [`wc1.json`](../receipts/wc1.json) → `counterexamples_cpu_receipt.json`, [`wc2.json`](../receipts/wc2.json) → `wc2_results_run1.json` and [`wc2.json`](../receipts/wc2.json) → `wc2_results_run2.json`. PASS after simulator and loss recalibration, v6e-1 confirmation. These cost ratios use the original campaign convention. See C25. |
| **C16** §4.5 | WC3, 32 groups, 20 control episodes per group | Nested words agree through order two and give opposite third-order responses w = +1 and −1. Direction 100/100% vs sequence 76.27/77.83%. SR 97.97/99.06% vs 4.06/5.78%, 32/32 direction and control wins. | [`wc3.json`](../receipts/wc3.json) → `counterexamples_cpu_receipt.json` and [`wc3.json`](../receipts/wc3.json) → `wc3_results.json`. PASS for this drive. No general finite-order robot sufficiency. |
| **C17** §4.6 | WC4, two-state chain and 32 sealed groups per seed | Endpoint 7/32 both, first departures 15/64 and 63/64. Joint MAE .016443/.018806, reductions 90.47/89.95%. Violation cuts 85.59/84.6%, 32/32 wins. Completion loss against sham 1.54/1.57 pp. BF16 vs FP32 conservation errors .4492 vs 1.19e-7. | [`wc3.json`](../receipts/wc3.json) → `counterexamples_cpu_receipt.json` and [`wc4.json`](../receipts/wc4.json) → `wc4_results.json`. PASS after a 04:00 UTC smoke floor of 13.67% failed the 5% bar. Final floor 0.62%. Early smoke is a synthesis disclosure. |
| **C18** §4.7 | WC5, binary fixture and 32 sealed panels | Default 1/16 nominal and 1/2 robust versus probe 5/32 in both. Learned worst cost .2960/.2969 vs .5713, reductions 48.19/48.03%, 32/32 wins. Nominal .1963/.1965 vs .1204. Null-probe overhead .0000. | [`wc3.json`](../receipts/wc3.json) → `counterexamples_cpu_receipt.json` and [`wc5.json`](../receipts/wc5.json) → `wc5_results.json`. PASS with nominal cost increase. Mode sampled once, response policy fixed. |

## Composition and transfer to a student

W4A distinguishes the **primary 128-tape subset** from the **full enumeration of two modes × 256 strata per family**. In the primary analysis, utility is negative robust cost. Single-component effects are Full minus a retrained replacement. The interaction adds back the double replacement after subtracting both singles.

The proposed nine-claim one-sided correction differs from the executed W4A statistics. W4A used two-sided exact sign tests after dropping ties, with Holm across six singles and fifteen pairs within each seed. The required win count still uses all 32 families. The p-values below are unadjusted unless marked otherwise. No global error rate across this repository is claimed.

| ID and paper | Population and claim | Exact evidence or test | Receipt and interpretation |
|---|---|---|---|
| **C19** §§5.2–5.3 | Exact same-trip anchor, 4,096 equiprobable rows | Full 63/64. Fixed decisions without M or H 63/128, without C or R 1/2, without E or A 189/256. The marked product gives the same exit polynomial under both groupings. | [Executable checks](../src/jepa_ops/theorems.py) and [operator definitions](../src/jepa_ops/operators.py). [`w4a.json`](../receipts/w4a.json) → `p2_analysis.json` is the separate learned comparison. The enumeration is an identity, not a sampled SR. |
| **C20** §5.4 | 28 arms × 32 families × 2 modes × 256 strata per seed | 458,752 traces per seed, 917,504 total, zero cost, event or success mismatches. KL parity over 8,512 pairs, max error 1.19e-7. Mean TV / upper 95% .0136/.0195 and .0315/.0524. | [`w4a.json`](../receipts/w4a.json) → `verify_p2_s11.json` and [`w4a.json`](../receipts/w4a.json) → `verify_p2_s29.json`, `totals` and `kl_parity`. Replay PASS. TV is the separate run-summary diagnostic. Seed 29 exceeds .02/.05, so sufficiency remains unverified. |
| **C21** §5.4 | Primary 128 tapes, 32 families on each seed | Full .2243/.2243 vs AllSham 1.0034/1.0022 and UnrestrictedSeq .9886/1.0168. Full won 32/32 each, p = 4.656612873077393e-10. FullMap tied, p = 1. | [`w4a.json`](../receipts/w4a.json) → `p2_analysis.json`, `study.arms` and `study.controls`. PASS against both controls. Main sequence/adapter parameter ratio 1.020. Earlier screen was mismatched. |
| **C22** §5.4 | Six single removals, need ≥5 components on ≥16 common families | C +.734 and H +.760 each 32 wins, p = 4.656612873077393e-10. R +.330, 29 wins, p = 3.725290298461914e-9. M +.255/+.382, 13/17 wins, p = .000244140625/.0000152587890625. E +.133, 11 wins, p = .00634765625. A +.089, 7 wins, p = .015625. | [`w4a.json`](../receipts/w4a.json) → `p2_analysis.json`, `study.components`, `study.study.seeds` and `study.same_world`. Only C,H,R qualify. M misses 24/32, E and A miss Holm. Five-of-six fallback 8 and 9 families with 7 common, all six 0 common. Headline FAIL. |
| **C23** §5.4 | Fifteen pair interactions, both seeds, 32 families | C×H +.727 [.649, .802] and +.729 [.649, .805], 32 wins, p = 4.656612873077393e-10 each. MC, MR, CH, CR and HR clear Holm, common sign and magnitude ≥.02. | [`w4a.json`](../receipts/w4a.json) → `p2_analysis.json`, `study.interactions.CH`. CH is the largest observed effect. Only MC among the designated MC, HE, RA passes. Pointwise CIs are separate from Holm decisions. |
| **C24** §5.4 | All tapes, control gates | Full .2114 both seeds, CEM .2540/.2537, margins .043/.042 below .05. Nominal SR 92.4%, shifted 83.1%, irreversible 7.6% and 16.9% vs 10% limit. Primary CEM sign comparison 30 wins and 2 losses, p = 2.4633482098579407e-7 each. | [`w4a.json`](../receipts/w4a.json) → `p2_analysis.json`, `study.arms` → `robust_exact_enum`, and [`w4a.json`](../receipts/w4a.json) → `student_summary.json`, `teacher`. FAIL on margin and shifted harm. Do not substitute primary rates for all-tape gates. |
| **C25** §5.4 | WC2 inside W4A, 3 and 4 close contrasts | Bias below 1e-12 and realized ESS pass. Variance gains vs uniform 1.0092385832569368 and 0.9904289777311452 miss 2×. All-in ratios vs failure targeting 1.1076466973900456 and 1.1113031413315386 miss 1.25×. | [`w4a.json`](../receipts/w4a.json) → `p2_analysis.json`, `wc2`. Efficiency KILL. See the normalization note below. Uniform paired study retained. |
| **C26** §5.5 | Seed-11 teacher, 466,913-parameter student, 1,024 steps, 37,486 off-tie student decisions | Agreement .556 vs .97 target, teacher-visited .466. Probe agreement .90625 with student probe rate 1.0, command .2847123495403279. Shifted SR .000, irreversible 1.000, cost 1.0006. TPU p99 .27 ms, CPU 2.37/3.17 ms. | [`w4a.json`](../receipts/w4a.json) → `student_summary.json`, `agreement_student_visited`, `student`, `latency` and `gates`. Latency PASS, deployment KILL. Flat command KL was part of a larger training objective. |

**C25 normalization audit.** In `wc2.per_seed`, compare `result.expected_ess_over_n.uniform_crn` with `result.realized_ess_over_n_min`. The historical expected fraction divides the reciprocal second moment of the importance weights by the number of strata a second time. Equal weights therefore score 0.00390625 instead of 1. We report the original failed flag but exclude it as evidence of weight degeneracy. The realized minima were 0.9899963996304992 and 0.9826185837575176. The variance and cost gates use separate calculations.

**C21–C24 interpretation.** The W4A contact head predicts a scene-specific matrix, while the replacement shares a fixed-form symmetric response across scenes. Its removal also removes information about signed coupling. The result cannot establish that the full WC1 cycle test was necessary. The risk replacement jointly suppresses the cue update and replaces the root adversary by a nominal mix. The sequence arm learns values directly. Parameter matching alone does not control for these differences.

## Robotics

All results in this section use simulation. The primary R5-1 randomization test flips whole ABBA/BAAB blocks. W4B used a development screen, so no confirmatory p-values are reported for that controller.

| ID and paper | Population and claim | Exact evidence or test | Receipt and interpretation |
|---|---|---|---|
| **C27** §6.1 | LIBERO-40, 40 tasks × 12 states, 480 pairs, 960 rollouts, 240 blocks | Candidate 303/480 (63.12%) vs reference 223/480 (46.46%). +80 (+16.67 pp). Discordant 108/28. Block +/−/tie = 80/20/140. One-sided block p = 1.113270e-10, one-sided paired McNemar p = 1.392478e-12. Corresponding two-sided tails 2.2265397693738614e-10 and 2.784955761611638e-12. Block 95% CI [11.67, 21.67] pp and 99.9% CI [8.54, 25.00] pp. | [`r5_1.json`](../receipts/r5_1.json) → `r5_f100_480_certification.json`, `overall.block_randomization` and `overall.mcnemar`. KEEP against ≥24 net pairs and both p < .001. Frozen checkpoint comparison. |
| **C28** §6.1 | Four suites of 120 pairs, subgroups descriptive | Spatial 42→85, object 89→90, goal 80→93, long 12→35. One-sided block p = 5.8208e-11, .5, 2.6230e-2 and 9.4414e-5 respectively. Non-spatial 181→218 of 360, +10.28 pp, p = 2.4453e-4. | [`r5_1.json`](../receipts/r5_1.json) → `r5_f100_480_certification.json`, `suites` and `non_spatial_subtotal`. No uniform effect across suites. |
| **C29** §6.1 | Wall 1 cached probe | 0 eligible tasks, USD 0 training. Inventory stream USD 0.022442. | [`w4b.json`](../receipts/w4b.json) → `wall1.json`. INCONCLUSIVE. No training-only cache with ordered labels. No sealed data used to fill the gap. |
| **C30** §§2.3, 6.1 | R5-1 batch and numerical controls | Max leak and forbidden Jacobian 0.0, frozen BN buffers 34/34 unchanged. Leaking control 1.01660472917165. L4/A100 forward max difference 0.0. Short reference panel 5/12 vs 7/12. | [`r5_1.json`](../receipts/r5_1.json) → `leakage_audit.json` and [`r5_1.json`](../receipts/r5_1.json) → `parity_audit.json`. PASS on tested forward fixtures. Rollouts can diverge. |
| **C31** §6.2 | MuJoCo 3.1.6 local contact, 64 poses, 1,024 forks | 0/64 normalized cycle means below .001. Average .0167416, range [.0148381, .0218456]. Rejection fraction zero. | [`w4b.json`](../receipts/w4b.json) → `port.json`, `rows` and `admit`. Single-port transfer KILL. Normal forces can change under coupled probes. WC1 removed before fitting. |
| **C32** §6.2 | W4B, 8 arms × 80 shared keys = 640 development rollouts | Locked FULL 0/32 vs RAW 2/32, 0 wins, 2 losses, 30 ties, −6.25 pp. DATA and SHAM 0/32. Locked chatter RAW 1.3750, FULL 5.0625, DATA 5.6875. FULL clutter 10.6875. | [`w4b.json`](../receipts/w4b.json) → `dev_summary.json` and [`w4b.json`](../receipts/w4b.json) → `paired.json`. Development KILL. Device confounding and unmatched DATA time. Native success and a stricter bilateral-release check disagreed. |
| **C33** §6.2 | W4B timing eligibility, 80 FULL keys | Reset had maximum score 80/80. Detection 0/32 locked and 0/16 free within two visible ticks. False alarms 0/32 clean plus clutter. | [`w4b.json`](../receipts/w4b.json) → `alarm_diag.json` and [`w4b.json`](../receipts/w4b.json) → `dev_summary.json`. Calibration included an ineligible tick. No clean WC4 inference. |
| **C34** §§2.3, 6.2 | 16 GPU arm–seed checks, 32 batches each in train and evaluation. L4 timing after 200 warmups, 3 × 1,000 calls per path | Same-shape difference, forbidden Jacobian and reset difference 0.0. BN 34 statistics and 17 counters fixed. Slowest p99 2.563640 ms. | [`w4b.json`](../receipts/w4b.json) → `cpu_audit.json` and [`w4b.json`](../receipts/w4b.json) → `dev_summary.json`, `meta` by arm and seed. Latency PASS with forced triggering and rendering excluded. No natural FULL trigger. |

## Coupled-contact and change-detection pilots

| ID and paper | Population and claim | Exact evidence or test | Receipt and interpretation |
|---|---|---|---|
| **C35** §6.3 | WC8, 32 sealed families × 128 scenes per seed | RMSE reductions .2442/.2439 < .25. Dock gains .0825 [.0674, .0979] and .0752 [.0623, .0886]. Against selected controls 31/32 (sign p = 7.683411240577668e-9) and 32/32 (p = 2.328306436538698e-10). Active-set .9681, constant .9428 despite .0107 dock SR. | [`wc8.json`](../receipts/wc8.json) → `wc8_main.json`, `gates.per_seed` and `sealed`, plus [`wc8.json`](../receipts/wc8.json) → `wc8_verifier.json`. KILL. Seed 29 misses .08. Time ratio .8929 outside band. Normal-flip sensitivity 1.0000 does not validate prediction. |
| **C36a** §6.4 | WC7 exact 256 sign tapes and 200-task admission per family | E at tick 8 = 2,882,401/65,536, threshold 32, null crossing 1/128. 31/32 families pass. One planning lookup 34/200 > 30. | [`wc7.json`](../receipts/wc7.json) → `wc7_verifier.json` and [`wc7.json`](../receipts/wc7.json) → `wc7_main.json`. Admission KILL. The failed family is retained in mechanism analysis. |
| **C36b** §6.4 | WC7 mechanism, 32 × 128 scenes per seed, 512 FP64 crossing checks each | Delivery gains .6013 [.5544, .6484] and .6099 [.5652, .6538] vs unrestricted, 32/32 both, sign p = 2.33e-10. No replay disagreements. Null upper 95% bounds .0119/.0124. Detection by tick 16 .6125/.6143 < .80, privileged .7598, certified δ = 1 gives zero. Spearman .2398/.2282 < .25. | [`wc7.json`](../receipts/wc7.json) → `wc7_main.json`, `sealed`, `bound_gap` and `gates`. KILL. Seed-11 nine-claim Holm record includes a failed detection tail p = 1. The empirical alarm lacks the certified conditional-mean assumption. |

## Economics

Rates below apply to the measured campaign. Kernel yield uses steady execution. All-in yield includes the lifecycle overhead defined by that study. CPU proxy prices and alternate-region projections are assumptions.

| ID and paper | Unit and comparison | Exact evidence or test | Receipt and interpretation |
|---|---|---|---|
| **C37** §§2.3, 6.5 | 15-study accounting, USD per Spot v6e-4 hour and elapsed spend | EU-West4 7.128, US-South 1.839, US-East 2.417. Waves 1–3 originally 10.7707, repriced 21.6477. Wave 4 reported 7.43–7.66. Synthesis 29.10–29.33, conservative accrual 37.67. | [`ledger.json`](../receipts/ledger.json), `groups`, `regional_rates_tpu_v6e4_usd_per_hr` and `reported_totals`. See also [`manifest.json`](../receipts/manifest.json). Historical summary estimate. Subtotals do not reconcile exactly to the headline. No provider invoice or CPU subscription price. R5-1 excluded. |
| **C38** §6.5 | Exp 3 dense FP32, horizon 64 | 32 scenes × 256 goals = 8,192 solves in 3.764 ms at 146.06 TFLOP/s. Saturated 128-scene batch 11.960 ms at 183.87 TFLOP/s. Warm repriced EU 9.10e-7 USD per thousand solves on the former. | [`w2_exp3.json`](../receipts/w2_exp3.json) → `exp3_results.json`, `throughput_and_economics`. Repricing from the synthesis. The larger rate and the smaller batch latency are different observations. |
| **C39** §6.5 | WC6 contraction, 128 images per chip, 4 chips | Width 256 vs 10, 25.6× FLOPs, maximum cubic difference 0.0. HIGHEST .117 vs .109 ms, 1.4292 vs 1.5394 useful TFLOP/s per chip. Padded DEFAULT .108 ms. | [`wc6.json`](../receipts/wc6.json) → `bench.json`. Padding KILL. The arithmetic ratio is not a latency ratio. |
| **C40** §6.5 | WC8 native dimensions 8, 32, 64, 128 | All-in TPU/CPU accepted solves per USD .0230, .0148, .0352, .1077. End-to-end 2.58, 1.96, 4.60, 11.90 respectively. | [`wc8.json`](../receipts/wc8.json) → `wc8_main.json`, `economics` and [`wc8.json`](../receipts/wc8.json) → `wc8_cpu_bench.json`. KILL against 1.25× at every size. Unpadded CPU priced at a planning rate of 0.388472 USD/hour. |
| **C41** §6.5 | WC7 scalar and vector CPU monitors vs TPU | CPU 8.53 and 1.06 ms/episode. Single-launch TPU yield ratios .2314709084694549 and .02863502979175096. At 64 launches, 13.972266425098336 and 1.7284948159857834. | [`wc7.json`](../receipts/wc7.json) → `wc7_main.json`, `economics` and [`wc7.json`](../receipts/wc7.json) → `wc7_cpu_bench.json`. Single-launch KILL. Same CPU proxy as WC8. |

### Cost reconciliation

| Study group | Early logged USD | Repriced or elapsed USD |
|---|---:|---:|
| FES-JEPA | 0.7336 | 0.7336 |
| Exp 1 and 2 | 5.1220 | 10.5459 |
| Exp 3 and 4 | 0.7456 | 2.4067 |
| WC1 and WC2 | 1.7044 | 5.4964 |
| WC3 through WC5 | 2.4651 | 2.4651 |
| W4A | — | 1.2079–1.4396 |
| W4B | — | 2.967638 |
| WC6 | — | 1.086713 |
| WC8 | — | 0.5223 |
| WC7 | — | 1.6370 |

The W4A range spans ready-to-teardown and launch-to-teardown pricing. Its full reservation was USD 6.4444. WC6 uses the ready-time estimate. W4B includes development, inventory and ancillary provisions. The early subtotals and the combined range are transcribed independently from the campaign summaries. Do not infer invoice precision or combine an early log with its repriced replacement.
