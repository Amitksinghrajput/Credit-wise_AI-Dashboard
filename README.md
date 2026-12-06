# CreditLens India – AI-powered Credit Early-Warning Dashboard

A decision-support dashboard for a **credit analyst at a bank / NBFC** assessing NSE-listed borrowers.

| Brief question | Answer |
|---|---|
| Who uses it? | Credit analyst / relationship manager evaluating corporate borrowers |
| What problem? | Hundreds of listed borrowers; warning signs hide in cash flow, working capital and accounting choices, not in reported profit |
| What decision? | **Lend on standard terms · Lend with tighter covenants · Watch-list · Decline / escalate** |

## What it does
- **Links every NSE-listed company** (≈2,600, from NSE's live equity master list) to live Yahoo Finance statements and prices.
- Computes the **Tier 1** credit metrics (cash, quick, operating-cash-flow and defensive-interval ratios, DSCR, Altman Z and Z'', Ohlson O-score) and the **Tier 2** metrics (cash burn and runway, working-capital days and cash conversion cycle, CFO/EBITDA, Beneish M-score, Sloan and accrual ratios, Montier C-score, net operating assets (NOA), ROCE, ROIC, Piotroski F-score).
- Combines them into the project's own metric, the **Credit Early-Warning Score (0–100)**, with knock-out rules and a lending recommendation.
- **AI layer:**
  1. *Signal linker* – connects metrics into credit-risk patterns (e.g. "paper profits", "borrowing to fund working capital").
  2. *ML anomaly detection* – Isolation Forest across the screened universe, plus robust sector z-scores.
  3. *LLM credit memo* – Claude writes the memo **only from the computed fact sheet**; a **grounding check** then verifies every number in the memo against the data.
- **Portfolio screener** (rank many borrowers), **Compare** (2–4 borrowers side by side), **Methodology** page.
- **Excel calculation workbook** per company (statements, metrics, score build-up, formulas, alerts) – the verifiable calculation file the brief requires.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py                 # opens http://localhost:8501
```
Optional – enable the LLM memo (otherwise a rule-based template memo is used):
```bash
export ANTHROPIC_API_KEY=sk-ant-...  # or paste it in the sidebar under "AI memo settings"
```
Populate or refresh the peer database for the screener, peer view and anomaly model:
```bash
python batch_screen.py                          # Nifty 500 ex-financials (~1 hour, saves every 25 names, resumable)
python batch_screen.py --sector "Capital Goods" # one sector
python batch_screen.py --symbols TATASTEEL SAIL # specific names
python batch_screen.py --refresh                # re-score names already cached
```
`data/screen_cache.csv` ships pre-filled with the companies screened while the app was being built.

## Deploy (free public link for your submission)
1. Push this folder to a GitHub repo.
2. Go to share.streamlit.io → New app → pick the repo → main file `app.py`.
3. Under *Advanced settings → Secrets*, add `ANTHROPIC_API_KEY = "sk-ant-..."` (optional).

## Files
| File | Role |
|---|---|
| `app.py` | Streamlit dashboard |
| `data_layer.py` | NSE universe, Yahoo Finance fetch, field mapping, CSV override |
| `metrics.py` | All metric formulas + documentation (`METRIC_INFO`) |
| `scoring.py` | Credit Early-Warning Score, knock-outs, alerts |
| `ai_engine.py` | Signal linker, Isolation Forest / peer z-scores, LLM memo + grounding check |
| `analysis.py` | Pipeline glue |
| `batch_screen.py` | Universe screener (CLI) |
| `data/` | Bundled NSE lists (offline fallback) + screen cache |
| `AI_USAGE.md` | Prompts, workflows and reliability checks – for the report |

## Credit Early-Warning Score
| Pillar | Weight | Metrics |
|---|---|---|
| Debt service capacity | 25% | DSCR, interest coverage, Debt/EBITDA |
| Liquidity | 20% | Cash, quick, OCF ratio, defensive interval |
| Distress risk | 20% | Altman Z'' (EM), Ohlson probability |
| Earnings quality | 15% | Beneish M, Sloan (positive), CFO/PAT, Montier C |
| Working capital & cash | 10% | CFO/EBITDA, YoY rise in WC days, runway (if burning) |
| Returns & strength | 10% | ROCE, Piotroski F |

Each metric is scaled to 0–100 between a "bad" and a "good" anchor (see the Methodology page). **Knock-outs** cap the score:
- DSCR < 1.0x → max 54
- Altman Z'' and Ohlson both in the distress zone → max 39
- Beneish > −1.78 with high accruals → max 54
- Runway < 12 months → max 54
- Negative net worth → max 39
- Held-for-sale distortion → max 69

**Bands:** ≥70 Lend · 55–70 Lend + covenants · 40–55 Watch · <40 Decline.

## Known limitations (put these in your report)
- Yahoo Finance provides ~4 annual years for Indian companies; the earliest year has no prior year, so Beneish, Piotroski and C-score start from year 2–3. Use the CSV override with annual-report or Screener.in data for longer history or to fix gaps.
- DSCR principal comes from cash-flow repayments, which include prepayments and refinancing. A sidebar toggle gives three bases; banks use scheduled maturities from the sanction letter.
- Ohlson's size term is adapted for INR (converted to USD; US GNP deflator). Ohlson tends to overstate risk for asset-light, payables-funded firms.
- The score weights and anchors are judgement-based. Back-testing against actual defaults or rating downgrades is the natural next step.
- Not designed for banks, NBFCs or insurers (the app warns you and the screener excludes them).
