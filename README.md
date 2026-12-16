<div align="center">

# Mathematical Operators for JEPA World Models

### Exact Counterexamples, Compositional Limits, and Hardware Boundaries

**Kevin Rajan** (Zer0, Ortalos) · **Harsha Vankayalapati** (AgentWeb) · **John Knowles** (Ortalos)  
Research preprint · December 16, 2026

[Manuscript](paper/paper.tex) · [Claim–evidence map](docs/claim-evidence-map.md) · [Receipts](receipts/manifest.json) · [Citation](CITATION.cff) · [MIT license](LICENSE)

<img src="assets/fig1_teaser.png" width="98%" alt="Spatial and control operators improve selected tasks. Only contact, action order and persistent belief meet the composite necessity gates. Transfer and accelerator comparisons expose further failures.">

</div>

Two pairs of objects can have the same centroid and require opposite moves. Two action sequences can agree through second order and drive a mechanism in opposite directions. **Which distinctions must a predictive world model preserve to choose the right action?**

We test that question with exact counterexamples, matched controls and physical replay. The collection covers 15 preregistered studies plus an earlier, separate LIBERO checkpoint comparison. All robotics results are in simulation.

## Start here

| Artifact | What you can check |
|---|---|
| [Paper](paper/paper.tex) and [bibliography](paper/references.bib) | Proofs, experimental design, all 28 composition arms and limits of the results |
| [Claim–evidence map](docs/claim-evidence-map.md) | Sample units, tests, confidence intervals, source records, failed gates and protocol differences |
| [Reference operators](src/jepa_ops/operators.py) and [counterexamples](src/jepa_ops/theorems.py) | The computations behind the mathematical examples |
| [Receipt manifest](receipts/manifest.json) and [audit](scripts/audit_claims.py) | Scrubbed study records and offline consistency checks |
| [Tests](tests/) and [figure script](scripts/reproduce_figures.py) | Numerical checks and the five PDF/PNG figures |

## Quick start

From the repository root, use an isolated environment with Python 3.9 or later.

```bash
pip install -e ".[dev]" && pytest && python scripts/audit_claims.py && python scripts/reproduce_figures.py
```

For just the finite examples, run `python -m jepa_ops.theorems` after installation. The full workflow checks the retained results and regenerates the figures in [assets](assets/). For the checked values and their JSON paths, run `python scripts/audit_claims.py --json`. The audit covers selected headline values. The map also records outcomes that survive only in summaries. Full accelerator training, simulator campaigns and robot checkpoints are outside this release.

To build the paper with LaTeX and BibTeX, start at the repository root after generating the figures.

```bash
cd paper
pdflatex -halt-on-error paper.tex
bibtex paper
pdflatex -halt-on-error paper.tex
pdflatex -halt-on-error paper.tex
```

## What held up

| Test | Result | Boundary |
|---|---|---|
| [Spatial geometry](assets/fig2_spatial_moments.pdf) | FES-JEPA solved 200/200 on each unseen maze panel. FES-Moment raised twin success from 22.5% to 92.5%. | Horizontal walls remained difficult. Two equal point masses are a special case. |
| [Cubic tomography](assets/fig2_spatial_moments.pdf) | An oblique cubic recovered the hidden sign on 100% of the sealed panel and matched analytic pin-route success. | The fixed fourth camera won after fees. All arms failed at triple pixel noise. |
| [Dynamics and planning](assets/fig3_dynamics_planning.pdf) | Action-Bellman reached 100% discrete and 92.58% continuous success. The hidden-wind model reached 74.22%. | The action-only result assumes physical outcome probabilities. A hazard remained in hidden wind. |
| [Contact, order and risk](assets/fig3_dynamics_planning.pdf) | Contact control reached 75.3% versus 17.8% on seed 11. Third-order signatures resolved 100% of held-out word twins. | The contact result assumed a fixed convex port. Worst-case gains from probing carried a nominal cost. |
| [Composition](assets/fig4_composite_interactions.pdf) | Full beat sham and sequence controls in 32/32 families on each seed. Its all-tape robust cost was 0.2114. | Only contact, word order and persistent belief/risk qualified. The primary 128-tape cost was 0.2243. |
| [LIBERO-40](docs/claim-evidence-map.md#robotics) | 303/480 versus 223/480, +16.67 percentage points, one-sided block p = 1.113270e-10. | This compares two frozen checkpoints. It cannot attribute the gain to the composite operators. |

## What failed

| Decision | Evidence |
|---|---|
| **Reject the six-component claim** | Only 3/6 qualified. The cost advantage over CEM missed 0.05, shifted irreversible loss was 16.9% against a 10% limit, and adaptive sampling missed its variance and cost gates. [C25](docs/claim-evidence-map.md#composition-and-transfer-to-a-student) documents a separate error in the effective sample size diagnostic. |
| **Block student deployment** | The student always probed. Probe agreement was 90.6%, command agreement 28.5% and shifted success 0%, despite a TPU p99 of 0.27 ms. |
| **Stop bimanual recovery at development** | No coupled-contact pose out of 64 cleared the cycle tolerance. With that port removed, FULL solved 0/32 locked handoffs versus RAW 2/32. Calibration included an ineligible reset tick. |
| **Reject the paid camera and padding claims** | Fee-adjusted differences were −2.24 and −2.29 points. Padding used 25.6× the arithmetic for identical cubic output. |
| **Reject both remaining pilots** | Passive-port RMSE reductions missed 25%. The coupling alarm gained about 60 points on delivery but failed a family lookup guard and the timely-detection gate. Both lost the specified all-in CPU comparison. |

The [economics figure](assets/fig5_falsifications_economics.pdf) separates warm throughput from launch costs. The synthesis reports **USD 29.10–29.33** for Waves 1–4 at recorded regional rates. This is an estimate. The stated subtotals do not reconcile exactly, and the earlier LIBERO run and CPU subscription are outside that ledger. See the [cost ledger](receipts/ledger.json) and [accounting notes](docs/claim-evidence-map.md#economics) before reusing the figure.

## Citation

```bibtex
@unpublished{rajan2026jepa,
  author = {Rajan, Kevin and Vankayalapati, Harsha and Knowles, John},
  title  = {Mathematical Operators for {JEPA} World Models:
            Exact Counterexamples, Compositional Limits, and Hardware Boundaries},
  year   = {2026},
  month  = dec,
  note   = {Research preprint, Zer0}
}
```

Kevin Rajan directed the work. Frontier coding and reasoning agents assisted with design, implementation, verification and drafting under human oversight. The paper and audit map distinguish exact rational examples, independent CPU FP64 checks, sealed outcomes and development-only evidence.
