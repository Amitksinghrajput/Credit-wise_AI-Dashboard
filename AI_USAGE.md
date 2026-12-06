# How AI is used – and how its reliability is checked

The brief asks for "significant prompts or workflows, and how you checked the reliability of AI-generated
interpretations". This file is written so you can lift sections straight into your report.

## 1. Where AI contributes (beyond describing ratios)

| Component | Technique | What it adds for the credit analyst |
|---|---|---|
| Signal linker (`ai_engine.link_signals`) | Expert-system pattern rules over several metrics at once | Turns separate ratios into a *diagnosis*: e.g. profit ↑ + CFO ↓ + debtor days ↑ ⇒ "paper profits – possible aggressive revenue recognition", with what to investigate |
| Anomaly detection (`isolation_forest`) | Unsupervised ML (Isolation Forest, 300 trees) on 11 credit features across the screened universe | Flags borrowers whose *combination* of metrics is unusual even when no single ratio breaches a threshold |
| Peer positioning (`peer_position`) | Robust z-scores (median / MAD) vs sector peers | Shows where the borrower is an outlier within its own industry, avoiding cross-sector comparison errors |
| Credit memo (`llm_memo`) | Large language model (Claude) on a structured fact sheet | Writes a stakeholder-specific memo: verdict, connected risks, **covenant suggestions**, pre-sanction checks |
| Grounding check (`grounding_check`) | Automatic numeric verification | Every number in the memo is traced back to the computed data; unsupported numbers are highlighted |

## 2. The main prompt (system prompt used by the dashboard)

```
You are a senior credit analyst at an Indian bank writing an internal credit memo.
Rules:
- Use ONLY the numbers in the FACT SHEET. Never introduce figures, news, ratings or facts that are not in it.
- Quote numbers exactly as written in the fact sheet.
- Connect signals: explain which metrics reinforce or contradict each other, not just what each ratio means.
- Be decisive and practical. Write for a loan officer who has 60 seconds.
Output markdown with exactly these sections: Verdict / Repayment capacity / Liquidity & distress /
Earnings quality (are the profits real?) / Key risks connected / Suggested covenants / Investigate before sanction
```
The user message is the JSON **fact sheet**: score, recommendation, pillar scores, knock-outs, 4-year metric
history, key financials (₹ crore), alerts, linked signals and peer outliers. It is visible in the app under
"Fact sheet sent to the AI (audit trail)".

**Design choices to cite in the report**
- *Compute first, interpret second.* The LLM never calculates. All arithmetic happens in Python, so the model
  cannot get a ratio wrong; it can only misinterpret it, and that is what the checks below target.
- *Closed-book prompt.* The model is forbidden from using outside knowledge (news, ratings), which removes the
  main source of hallucinated facts.
- *Fixed output structure.* Fixed sections make memos comparable across borrowers and easy to review.

## 3. Reliability checks

1. **Automated grounding check (every memo).** Every number in the memo is extracted and matched against the
   fact sheet (tolerance 0.5%). The dashboard shows "x/y numbers grounded". Test result: a template memo for
   Suzlon was 17/17 grounded. Adding the made-up sentence "DSCR improved to 3.42x and debt is Rs 12,345 crore"
   was caught (2 unsupported numbers flagged). Covenant suggestions such as "1.25x" may appear as unsupported
   because they are policy thresholds, not data; the analyst confirms these.
2. **Formula verification by hand.** Example: Tata Steel FY2026. DSCR = (PAT 10,794 + Dep 11,957 + Interest 7,167)
   / (Interest 7,167 + Principal 23,897) = 29,918 / 31,064 = **0.96x** (dashboard: 0.96x). Quick ratio =
   (12,072 + 4,917) / 96,918 = **0.18x** (dashboard: 0.18x). Do 5–10 such checks against the annual report and
   put them in an appendix table.
3. **Sanity tests on known cases.** Asian Paints (cash-rich, debt-light) scores 99 → LEND. Tata Steel (heavy
   refinancing) → WATCH on gross DSCR, with sensitivity shown via the principal-basis toggle. Suzlon (fast growth,
   CFO/PAT 0.38x, Beneish −1.44) → forensic-review knock-out. Vedanta FY2026 (demerger: ₹1.59 lakh cr held for
   sale) → data-quality warning and score capped for manual review.
4. **Model cross-checks.** Altman Z'' and Ohlson are compared on the Distress tab and disagreements are explained
   (Ohlson over-penalises payables-funded, asset-light firms).
5. **Human in the loop.** The memo is a draft for the analyst. Knock-out rules and the recommendation come from
   transparent rules, not from the LLM.

## 4. Workflow used to build the project (for the "how AI was used" section)
1. Defined the stakeholder, problem and decision with AI as a sparring partner; chose a credit analyst.
2. Selected the Tier 1 / Tier 2 metric set (liquidity, repayment, distress, earnings quality, working capital, returns).
3. Used an AI coding assistant to write the data pipeline, formulas and dashboard. Every formula was checked
   against its original paper / textbook definition (Altman 1968/1995, Ohlson 1980, Beneish 1999, Sloan 1996,
   Piotroski 2000, Montier 2008) and by hand on real companies.
4. Tested on edge cases (refinancing-heavy, loss-making, demerger, growth companies) and added fixes
   (principal-basis toggle, held-for-sale adjustment, knock-out rules).
5. Added the grounding check so AI-written text cannot introduce unverified numbers.
