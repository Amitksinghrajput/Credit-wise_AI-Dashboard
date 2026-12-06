"""
CreditLens India – AI-powered credit early-warning dashboard for credit analysts.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai_engine import fact_sheet, grounding_check, isolation_forest, llm_memo, peer_position
from analysis import run, screen_row
from data_layer import fetch_financials, load_universe, nifty500, parse_upload, template_csv
from metrics import METRIC_INFO, PRINCIPAL_BASES, fmt
from scoring import PILLARS, SCALES, band_for, _scale

warnings.filterwarnings("ignore")
st.set_page_config(page_title="CreditLens India – Credit Early-Warning Dashboard", page_icon="🏦", layout="wide")

# ---------------------------------------------------------------- palette (validated reference palette)
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GOOD, WARN, SERIOUS, CRIT = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SEV = {"HIGH": (CRIT, "⛔"), "MEDIUM": (SERIOUS, "⚠️"), "LOW": (WARN, "ℹ️")}
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "screen_cache.csv")

st.markdown(f"""
<style>
.block-container {{padding-top: 1.2rem; padding-bottom: 2rem;}}
.tile {{border:1px solid {GRID}; border-radius:10px; padding:10px 12px; background:#fff; height:100%;}}
.tile .lab {{font-size:0.78rem; color:{INK2};}}
.tile .val {{font-size:1.35rem; font-weight:650; color:{INK}; line-height:1.4;}}
.tile .sub {{font-size:0.72rem; color:{INK2};}}
.pill {{display:inline-block; padding:2px 8px; border-radius:20px; font-size:0.72rem; font-weight:600; color:#fff;}}
.decision {{border-radius:12px; padding:14px 18px; color:#fff;}}
.decision .big {{font-size:1.5rem; font-weight:700;}}
.alert {{border-left:4px solid; padding:6px 10px; margin-bottom:6px; background:#fafafa; border-radius:4px; font-size:0.88rem;}}
.sig {{border:1px solid {GRID}; border-radius:10px; padding:10px 14px; margin-bottom:8px;}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def universe():
    return load_universe()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_fin(symbol):
    return fetch_financials(symbol)


def status_of(key, v):
    """Map a metric value to good/watch/weak using the score scales (0-100)."""
    if key not in SCALES:
        return None
    s = _scale(v, SCALES[key][1], SCALES[key][2])
    if np.isnan(s):
        return None
    return ("Strong", GOOD, "✓") if s >= 70 else ("Watch", WARN, "!") if s >= 40 else ("Weak", CRIT, "✕")


def tile(label, value, sub="", status=None):
    badge = ""
    if status:
        txt, col, icon = status
        fg = "#0b0b0b" if col == WARN else "#fff"
        badge = f'<span class="pill" style="background:{col};color:{fg}">{icon} {txt}</span>'
    st.markdown(f'<div class="tile"><div class="lab">{label}</div><div class="val">{value}</div>'
                f'<div class="sub">{badge} {sub}</div></div>', unsafe_allow_html=True)


def mtile(m, key, sub=None):
    lab, _, _, read, _, kind = METRIC_INFO[key]
    y = m.index.max()
    v = m.at[y, key]
    prev = m[key].iloc[-2] if len(m) > 1 else np.nan
    delta = ""
    if pd.notna(prev) and pd.notna(v) and not np.isinf(v) and not np.isinf(prev):
        delta = f"prev {fmt(prev, kind)} · "
    tile(lab, fmt(v, kind), sub or (delta + read), status_of(key, v))


def base_layout(fig, title="", h=320, yfmt=None):
    fig.update_layout(title=dict(text=title, font=dict(size=14, color=INK)), height=h,
                      margin=dict(l=10, r=10, t=40 if title else 10, b=10), plot_bgcolor="#fff", paper_bgcolor="#fff",
                      font=dict(color=INK2, size=12), legend=dict(orientation="h", y=-0.18),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False, linecolor=GRID, type="category")
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor="#cccccc", tickformat=yfmt)
    return fig


def line_chart(m, keys, title, yfmt=None, refs=None, h=300):
    fig = go.Figure()
    cols = [S1, S2, S3, S4]
    for i, k in enumerate(keys):
        s = m[k].replace([np.inf, -np.inf], np.nan)
        fig.add_trace(go.Scatter(x=[str(x) for x in m.index], y=s, name=METRIC_INFO.get(k, (k,))[0],
                                 mode="lines+markers", line=dict(width=2, color=cols[i]), marker=dict(size=8)))
    for val, lab, col in (refs or []):
        fig.add_hline(y=val, line=dict(dash="dot", color=col, width=1.5), annotation_text=lab,
                      annotation_font_color=INK2, annotation_position="top left")
    return base_layout(fig, title, h, yfmt)


def cr(x):
    return x / 1e7


# ---------------------------------------------------------------- sidebar
U = universe()
st.sidebar.markdown("## 🏦 CreditLens India")
st.sidebar.caption("Credit early-warning dashboard for lending decisions on NSE-listed borrowers.")
mode = st.sidebar.radio("View", ["Borrower analysis", "Portfolio screener", "Compare borrowers", "Methodology"])

only500 = st.sidebar.toggle("Limit search to Nifty 500", value=False,
                            help="Off = search all NSE-listed companies. Nifty 500 names carry a sector tag for peer comparison.")
pool = U[U["in_nifty500"]] if only500 else U
labels = (pool["symbol"] + " – " + pool["name"]).tolist()
default = labels.index(next(l for l in labels if l.startswith("ASIANPAINT "))) if any(l.startswith("ASIANPAINT ") for l in labels) else 0

principal_basis = st.sidebar.selectbox("DSCR principal basis", list(PRINCIPAL_BASES),
                                       format_func=lambda k: PRINCIPAL_BASES[k], index=0)
with st.sidebar.expander("AI memo settings"):
    api_key = st.text_input("Anthropic API key (optional)", type="password",
                            value=os.environ.get("ANTHROPIC_API_KEY", ""),
                            help="Without a key the memo uses the rule-based template.")
    model = st.text_input("Model", value=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
st.sidebar.caption(f"Universe: {len(U):,} NSE companies ({U.attrs.get('source', '')}). "
                   "Financials: Yahoo Finance, annual, consolidated where available.")


def load_company(symbol, upload=None):
    if upload is not None:
        return parse_upload(upload)
    return get_fin(symbol)


def company_meta(symbol):
    r = U[U["symbol"] == symbol]
    return (r["name"].iloc[0], r["industry"].iloc[0]) if len(r) else (symbol, "Unknown")


def screen_df():
    return pd.read_csv(CACHE) if os.path.exists(CACHE) else None


# ================================================================= BORROWER ANALYSIS
if mode == "Borrower analysis":
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    pick = c1.selectbox("Search any NSE-listed borrower", labels, index=default)
    symbol = pick.split(" – ")[0]
    with c2.popover("Override data (CSV)"):
        st.caption("If Yahoo data is missing or wrong, upload figures from the annual report / Screener in this template (INR).")
        st.download_button("Download template", template_csv(), "credit_template.csv")
        upload = st.file_uploader("Upload filled template", type="csv")

    name, industry = company_meta(symbol)
    try:
        with st.spinner(f"Fetching live financials for {symbol}…"):
            fin = load_company(symbol, upload)
    except Exception as e:
        st.error(f"Could not load data for {symbol}: {e}. Try again in a minute (Yahoo rate limit) or upload the CSV template.")
        st.stop()
    d = fin["data"]
    if len(d) < 2:
        st.error("Fewer than two years of statements available – trend and forensic metrics need at least two. Upload the CSV template.")
        st.stop()
    res = run(d, principal_basis)
    m, sc, al, sig = res["m"], res["score"], res["alerts"], res["signals"]
    y = sc["latest"]
    code, text, colr = sc["band"]

    st.markdown(f"### {name}  <span style='color:{INK2};font-size:1rem'>NSE: {symbol} · {industry} · FY{y} (March year-end) · "
                f"source: {fin['source']}</span>", unsafe_allow_html=True)
    if industry == "Financial Services":
        st.warning("This is a financial-sector company. Liquidity, DSCR, Altman and working-capital metrics are designed for "
                   "operating companies and are **not meaningful for banks/NBFCs/insurers**. Use CAMELS-type analysis instead.")
    if fin.get("missing"):
        st.caption("Fields not reported by source (treated as zero or derived): " + ", ".join(fin["missing"]))

    # ---------------- hero row: decision + score + pillars + top alerts
    h1, h2, h3 = st.columns([1.15, 1.25, 1.6])
    with h1:
        prev = sc["table"]["score"].iloc[-2] if len(sc["table"]) > 1 else np.nan
        chg = f"{sc['score'] - prev:+.0f} vs FY{sc['table'].index[-2]}" if pd.notna(prev) else ""
        st.markdown(f'<div class="decision" style="background:{colr}"><div style="font-size:.8rem;opacity:.9">'
                    f'RECOMMENDED ACTION</div><div class="big">{code}</div><div>{text}</div></div>', unsafe_allow_html=True)
        st.write("")
        fig = go.Figure(go.Indicator(mode="gauge+number", value=sc["score"],
                                     number=dict(suffix=" /100", valueformat=".0f", font=dict(size=30, color=INK)),
                                     gauge=dict(axis=dict(range=[0, 100], tickcolor=INK2), bar=dict(color=INK, thickness=0.25),
                                                steps=[dict(range=[0, 40], color="#f7d4d4"), dict(range=[40, 55], color="#fbe1d2"),
                                                       dict(range=[55, 70], color="#fdeec5"), dict(range=[70, 100], color="#cdeed3")])))
        fig.update_layout(height=190, margin=dict(l=40, r=40, t=30, b=0),
                          title=dict(text=f"Credit Early-Warning Score  <span style='font-size:12px;color:{INK2}'>{chg}</span>",
                                     font=dict(size=13, color=INK)))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with h2:
        pv = sc["pillars"]
        names = list(PILLARS)
        vals = [pv[p] if pd.notna(pv[p]) else 0 for p in names]
        cols = [GOOD if v >= 70 else WARN if v >= 40 else CRIT for v in vals]
        fig = go.Figure(go.Bar(y=[f"{p} ({int(PILLARS[p]*100)}%)" for p in names], x=vals, orientation="h",
                               marker=dict(color=cols, cornerradius=4), text=[f"{v:.0f}" for v in vals],
                               textposition="outside", textfont=dict(color=INK),
                               hovertemplate="%{y}: %{x:.0f}/100<extra></extra>"))
        fig.update_layout(height=300, margin=dict(l=5, r=25, t=35, b=5), plot_bgcolor="#fff",
                          title=dict(text="Pillar scores (weight)", font=dict(size=13, color=INK)),
                          xaxis=dict(range=[0, 120], gridcolor=GRID, tickvals=[0, 50, 100]), yaxis=dict(autorange="reversed"), bargap=0.35)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with h3:
        st.markdown("**What deserves attention**")
        if sc["knockouts"]:
            for k in sc["knockouts"]:
                st.markdown(f'<div class="alert" style="border-color:{CRIT}">⛔ <b>Knock-out rule:</b> {k}</div>', unsafe_allow_html=True)
        if not al:
            st.markdown(f'<div class="alert" style="border-color:{GOOD}">✓ No early-warning alerts triggered.</div>', unsafe_allow_html=True)
        for a in al[:6]:
            col, ic = SEV[a["severity"]]
            st.markdown(f'<div class="alert" style="border-color:{col}">{ic} <b>{a["severity"]}</b> · {a["area"]}: '
                        f'{a["message"]}</div>', unsafe_allow_html=True)
        if len(al) > 6:
            st.caption(f"+{len(al) - 6} more in the Alerts & AI tab")

    # ---------------- KPI strip (the Tier-1 core)
    k = st.columns(6)
    with k[0]: mtile(m, "dscr")
    with k[1]: mtile(m, "quick_ratio")
    with k[2]: mtile(m, "ocf_ratio")
    with k[3]: mtile(m, "defensive_interval_days")
    with k[4]: mtile(m, "altman_z_em")
    with k[5]: mtile(m, "ohlson_prob")
    st.write("")

    tabs = st.tabs(["📈 Performance", "💧 Liquidity & repayment", "⚠️ Distress", "🔍 Earnings quality",
                    "⏱ Working capital & burn", "🏗 Returns & Piotroski", "🤖 Alerts & AI memo", "👥 Peer view", "📄 Data & export"])

    # ---- Performance
    with tabs[0]:
        yrs = [str(x) for x in d.index]
        c = st.columns([1, 1.6])
        with c[0]:
            fig = go.Figure(go.Bar(x=yrs, y=cr(d["revenue"]), name="Revenue", marker=dict(color=S1, cornerradius=4),
                                   hovertemplate="₹%{y:,.0f} cr<extra>Revenue</extra>"))
            st.plotly_chart(base_layout(fig, "Revenue (₹ crore)", 320), width="stretch")
        with c[1]:
            fig = go.Figure()
            for k_, lab, col in [("ebitda", "EBITDA", S1), ("net_income", "Net profit", S2), ("cfo", "Operating cash flow", S3)]:
                fig.add_trace(go.Scatter(x=yrs, y=cr(d[k_]), name=lab, mode="lines+markers", line=dict(width=2, color=col),
                                         marker=dict(size=8), hovertemplate="₹%{y:,.0f} cr"))
            st.plotly_chart(base_layout(fig, "Is profit turning into cash? (₹ crore)", 320), width="stretch")
        c = st.columns(2)
        with c[0]:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=yrs, y=cr(d["total_debt"]), name="Total debt", marker=dict(color=S1, cornerradius=4)))
            fig.add_trace(go.Bar(x=yrs, y=cr(d["cash_sti"]), name="Cash + ST investments", marker=dict(color=S2, cornerradius=4)))
            st.plotly_chart(base_layout(fig, "Debt vs liquid cash (₹ crore)", 300), width="stretch")
        with c[1]:
            t = sc["table"]
            fig = go.Figure(go.Scatter(x=[str(i) for i in t.index], y=t["score"], mode="lines+markers+text",
                                       text=[f"{v:.0f}" for v in t["score"]], textposition="top center",
                                       line=dict(width=2, color=S1), marker=dict(size=9)))
            for v_, lab in [(70, "Lend"), (55, "Covenants"), (40, "Watch")]:
                fig.add_hline(y=v_, line=dict(dash="dot", color="#bbbbbb", width=1), annotation_text=lab, annotation_font_color=INK2)
            fig.update_yaxes(range=[0, 105])
            st.plotly_chart(base_layout(fig, "Credit Early-Warning Score trend", 300), width="stretch")

    # ---- Liquidity & repayment
    with tabs[1]:
        k = st.columns(5)
        for c_, key in zip(k, ["cash_ratio", "quick_ratio", "ocf_ratio", "defensive_interval_days", "dscr"]):
            with c_: mtile(m, key)
        k = st.columns(5)
        for c_, key in zip(k, ["interest_coverage", "debt_to_ebitda"]):
            with c_: mtile(m, key)
        with k[2]:
            tile("Principal used in DSCR", f"₹{cr(m.at[y, 'principal_due']):,.0f} cr", PRINCIPAL_BASES[principal_basis].split("(")[0])
        with k[3]:
            tile("Interest expense", f"₹{cr(d.at[y, 'interest']):,.0f} cr", f"prev ₹{cr(d['interest'].iloc[-2]):,.0f} cr")
        c = st.columns(2)
        with c[0]:
            st.plotly_chart(line_chart(m, ["cash_ratio", "quick_ratio", "ocf_ratio"], "Liquidity ratios (x)",
                                       refs=[(1.0, "Quick-ratio comfort 1.0x", INK2)]), width="stretch")
        with c[1]:
            mm = m.copy(); mm["dscr"] = mm["dscr"].replace(np.inf, np.nan)
            st.plotly_chart(line_chart(mm, ["dscr", "interest_coverage"], "Debt service (x)",
                                       refs=[(1.25, "Typical DSCR covenant 1.25x", CRIT)]), width="stretch")
        st.info("**Reading DSCR:** below 1.0x the borrower cannot meet scheduled debt service from operations and depends on "
                "refinancing or asset sales. Switch the principal basis in the sidebar to test sensitivity – gross repayments include "
                "prepayments and refinancing, so they are the conservative case.")

    # ---- Distress
    with tabs[2]:
        k = st.columns(3)
        with k[0]: mtile(m, "altman_z_em")
        with k[1]: mtile(m, "altman_z", sub="Manufacturing model; uses year-end market cap. >2.99 safe · <1.81 distress")
        with k[2]: mtile(m, "ohlson_prob", sub=f"O-score {m.at[y, 'ohlson_o']:.2f} · <10% low, >50% high")
        c = st.columns(2)
        with c[0]:
            st.plotly_chart(line_chart(m, ["altman_z_em"], "Altman Z'' (emerging markets)",
                                       refs=[(5.85, "Safe 5.85", GOOD), (4.15, "Distress 4.15", CRIT)]), width="stretch")
        with c[1]:
            st.plotly_chart(line_chart(m, ["ohlson_prob"], "Ohlson default probability", yfmt=".0%",
                                       refs=[(0.5, "50%", CRIT), (0.1, "10%", GOOD)]), width="stretch")
        z_agree = (m.at[y, "altman_z_em"] < 4.15) == (m.at[y, "ohlson_prob"] > 0.5)
        st.markdown(("✓ **Models agree.** " if z_agree else "⚠️ **Models disagree** – ") +
                    ("Altman (ratio-weighted) and Ohlson (logit, size-adjusted) give a consistent distress reading."
                     if z_agree else "Ohlson weights total liabilities/assets and size heavily, so asset-light or highly "
                     "payables-funded firms can look riskier on Ohlson than on Altman. Read the leverage structure before concluding."))

    # ---- Earnings quality
    with tabs[3]:
        k = st.columns(5)
        for c_, key in zip(k, ["beneish_m", "sloan_ratio", "cf_accrual_ratio", "montier_c", "cfo_to_pat"]):
            with c_: mtile(m, key)
        c = st.columns([1.2, 1])
        with c[0]:
            st.plotly_chart(line_chart(m, ["beneish_m"], "Beneish M-score",
                                       refs=[(-1.78, "Likely manipulator −1.78", CRIT), (-2.22, "Grey −2.22", WARN)]), width="stretch")
            st.plotly_chart(line_chart(m, ["sloan_ratio", "bs_accrual_ratio", "cf_accrual_ratio"], "Accrual ratios", yfmt=".0%",
                                       refs=[(0.10, "Sloan +10%", CRIT)]), width="stretch")
        with c[1]:
            st.markdown("**Beneish components (latest year)**")
            comp = {"DSRI – receivables vs sales": ("bm_dsri", 1.465), "GMI – gross-margin decline": ("bm_gmi", 1.193),
                    "AQI – asset quality": ("bm_aqi", 1.254), "SGI – sales growth": ("bm_sgi", 1.607),
                    "DEPI – depreciation slowdown": ("bm_depi", 1.077), "SGAI – SG&A vs sales": ("bm_sgai", 1.041),
                    "LVGI – leverage": ("bm_lvgi", 1.111), "TATA – total accruals/assets": ("bm_tata", 0.031)}
            rows = [{"Index": k_, "Value": round(m.at[y, v[0]], 3) if pd.notna(m.at[y, v[0]]) else None,
                     "Manipulator mean": v[1],
                     "Flag": "⚠️ above" if pd.notna(m.at[y, v[0]]) and m.at[y, v[0]] >= v[1] else ""} for k_, v in comp.items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.markdown("**Montier C-score checklist (latest year)**")
            cl = {"c1_ni_cfo_gap_widening": "Gap between profit and CFO widening", "c2_dso_rising": "Debtor days rising",
                  "c3_dio_rising": "Inventory days rising", "c4_other_ca_to_rev_rising": "Other current assets / revenue rising",
                  "c5_dep_to_ppe_falling": "Depreciation / gross PPE falling", "c6_asset_growth_gt_10pct": "Total assets growing >10%"}
            for k_, lab in cl.items():
                v = m.at[y, k_]
                st.markdown(f"{'🔴' if v is True or v == 1 else '🟢' if pd.notna(v) else '⚪'} {lab}")
            st.caption(f"NOA / lagged total assets: {fmt(m.at[y, 'noa_to_lag_assets'], 'x')} (>0.8 = bloated balance sheet)")

    # ---- Working capital & burn
    with tabs[4]:
        k = st.columns(5)
        for c_, key in zip(k, ["wc_days", "ccc", "dso", "dio", "cfo_to_ebitda"]):
            with c_: mtile(m, key)
        if m.at[y, "data_warning"]:
            st.warning(m.at[y, "data_warning"])
        c = st.columns(2)
        with c[0]:
            st.plotly_chart(line_chart(m, ["dso", "dio", "dpo", "ccc"], "Working-capital cycle (days)"), width="stretch")
        with c[1]:
            st.plotly_chart(line_chart(m, ["wc_days"], "Working-capital days – rising = early warning"), width="stretch")
        st.markdown("**Cash burn & runway**")
        burning = pd.notna(m.at[y, "runway_months"]) and not np.isinf(m.at[y, "runway_months"])
        k = st.columns(4)
        with k[0]: tile("Free cash flow", f"₹{cr(d.at[y, 'fcf']):,.0f} cr", "CFO − capex")
        with k[1]: tile("Monthly burn", f"₹{cr(m.at[y, 'monthly_burn']):,.0f} cr" if burning else "Not burning")
        with k[2]: mtile(m, "runway_months")
        with k[3]: tile("Cash burn ratio", fmt(m.at[y, "cash_burn_ratio"], "%") if burning else "–", "Annual burn / liquid cash")
        if not burning:
            st.caption("Free cash flow is positive, so burn and runway are not binding for this borrower (Tier 2 metric – relevant for loss-making borrowers).")

    # ---- Returns & Piotroski
    with tabs[5]:
        k = st.columns(4)
        for c_, key in zip(k, ["roce", "roic", "piotroski_f"]):
            with c_: mtile(m, key)
        cod = d.at[y, "interest"] / d.at[y, "total_debt"] if d.at[y, "total_debt"] > 0 else np.nan
        with k[3]: tile("Implied cost of debt", fmt(cod, "%"), "Interest / total debt – compare with ROCE")
        c = st.columns([1.3, 1])
        with c[0]:
            st.plotly_chart(line_chart(m, ["roce", "roic"], "Returns on capital", yfmt=".0%",
                                       refs=[(cod, "Cost of debt", CRIT)] if pd.notna(cod) else None), width="stretch")
        with c[1]:
            st.markdown(f"**Piotroski F-score: {fmt(m.at[y, 'piotroski_f'], 'n')}/9**")
            fl = {"f1_roa_pos": "Positive ROA", "f2_cfo_pos": "Positive operating cash flow", "f3_roa_up": "ROA improved",
                  "f4_cfo_gt_ni": "CFO > net income (accrual quality)", "f5_leverage_down": "Long-term leverage fell",
                  "f6_current_ratio_up": "Current ratio improved", "f7_no_dilution": "No new shares issued",
                  "f8_gross_margin_up": "Gross margin improved", "f9_asset_turnover_up": "Asset turnover improved"}
            for k_, lab in fl.items():
                v = m.at[y, k_]
                st.markdown(f"{'✅' if v is True or v == 1 else '❌' if pd.notna(v) else '⚪'} {lab}")

    # ---- Alerts & AI
    with tabs[6]:
        c = st.columns([1, 1])
        with c[0]:
            st.markdown("#### Early-warning alerts")
            for a in al:
                col, ic = SEV[a["severity"]]
                st.markdown(f'<div class="alert" style="border-color:{col}">{ic} <b>{a["severity"]}</b> · {a["area"]}: {a["message"]}</div>',
                            unsafe_allow_html=True)
            if not al:
                st.success("No alerts triggered.")
            st.markdown("#### AI signal linker – connected patterns")
            st.caption("Combines several metrics into known credit-risk patterns instead of reading ratios one at a time.")
            if not sig:
                st.write("No multi-signal patterns detected.")
            for s_ in sig:
                col = CRIT if s_["kind"] == "risk" else GOOD
                st.markdown(f'<div class="sig" style="border-left:4px solid {col}"><b>{"🔴" if s_["kind"]=="risk" else "🟢"} {s_["title"]}</b><br>'
                            f'<span style="color:{INK2};font-size:.85rem">Evidence: {" · ".join(s_["evidence"])}</span><br>{s_["meaning"]}<br>'
                            f'<i>Investigate:</i> {s_["investigate"]}</div>', unsafe_allow_html=True)
        with c[1]:
            st.markdown("#### AI credit memo")
            scr = screen_df()
            peer_df = None
            if scr is not None and industry in set(scr["industry"]):
                peers = scr[(scr["industry"] == industry) & (scr["symbol"] != symbol)]
                if len(peers) >= 3:
                    peer_df = peer_position(m.loc[y], peers)
            facts = fact_sheet(name, symbol, industry, d, m, sc, al, sig, peer_df)
            if st.button("Generate credit memo", type="primary"):
                with st.spinner("Writing memo from the computed fact sheet…"):
                    memo, engine = llm_memo(facts, api_key or None, model)
                st.session_state[f"memo_{symbol}"] = (memo, engine)
            if f"memo_{symbol}" in st.session_state:
                memo, engine = st.session_state[f"memo_{symbol}"]
                st.caption(f"Engine: {engine}")
                st.markdown(memo)
                gc = grounding_check(memo, facts)
                colg = GOOD if gc["pct"] >= 95 else WARN if gc["pct"] >= 80 else CRIT
                st.markdown(f'<div class="alert" style="border-color:{colg}"><b>Reliability check:</b> {gc["grounded"]}/{gc["checked"]} '
                            f'numbers in the memo trace back to the computed fact sheet ({gc["pct"]:.0f}%).'
                            + (f' Not found: {", ".join(gc["unsupported"][:10])} – verify these (often policy thresholds such as covenant levels).'
                               if gc["unsupported"] else "") + '</div>', unsafe_allow_html=True)
                st.download_button("Download memo (.md)", memo, f"{symbol}_credit_memo.md")
            with st.expander("Fact sheet sent to the AI (audit trail)"):
                st.json(facts)

    # ---- Peer view
    with tabs[7]:
        scr = screen_df()
        if scr is None:
            st.info("No screened universe yet. Open **Portfolio screener** in the sidebar and screen a sector (or run "
                    "`python batch_screen.py`) to enable peer comparison and ML anomaly detection.")
        else:
            peers = scr[(scr["industry"] == industry) & (scr["symbol"] != symbol)]
            st.markdown(f"**{industry}** – {len(peers)} screened peers")
            if len(peers) < 3:
                st.info("Fewer than 3 screened peers in this sector. Screen the sector in Portfolio screener.")
            else:
                pdf = peer_position(m.loc[y], peers)
                pdf["Company"] = [fmt(v, k_) for v, k_ in zip(pdf.company, pdf.kind)]
                pdf["Sector median"] = [fmt(v, k_) for v, k_ in zip(pdf.sector_median, pdf.kind)]
                fig = go.Figure(go.Bar(y=pdf["metric"], x=pdf["robust_z"].clip(-5, 5), orientation="h",
                                       marker=dict(color=[GOOD if dr == "better" else CRIT for dr in pdf["direction"]], cornerradius=4),
                                       customdata=np.stack([pdf["Company"], pdf["Sector median"], pdf["direction"]], axis=1),
                                       hovertemplate="%{y}<br>Company %{customdata[0]} vs median %{customdata[1]}<br>%{customdata[2]} than peers<extra></extra>"))
                fig.add_vline(x=2, line=dict(dash="dot", color="#bbb")); fig.add_vline(x=-2, line=dict(dash="dot", color="#bbb"))
                fig.update_layout(height=380, margin=dict(l=5, r=5, t=40, b=5), plot_bgcolor="#fff",
                                  title=dict(text="Distance from sector median (robust z; green = better, red = worse; beyond ±2 = unusual)",
                                             font=dict(size=13, color=INK)), xaxis=dict(gridcolor=GRID, range=[-5.5, 5.5]),
                                  yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, width="stretch")
                st.dataframe(pdf[["metric", "Company", "Sector median", "direction", "unusual"]], hide_index=True, width="stretch")
                row = scr[scr["symbol"] == symbol]
                if len(row) and "anomaly_score" in scr and pd.notna(row["anomaly_score"].iloc[0]):
                    pct = (scr["anomaly_score"] < row["anomaly_score"].iloc[0]).mean() * 100
                    st.markdown(f"**ML anomaly (Isolation Forest across {len(scr)} screened companies):** more unusual than "
                                f"{pct:.0f}% of the universe. {'⚠️ In the top 10% – review why.' if pct >= 90 else ''}")

    # ---- Data & export
    with tabs[8]:
        st.markdown("**Standardised statements (₹ crore)**")
        show = ["revenue", "cogs", "ebitda", "ebit", "interest", "net_income", "dep", "cfo", "cfi", "capex", "fcf",
                "total_assets", "current_assets", "current_liabilities", "cash_sti", "receivables", "inventory", "payables",
                "total_debt", "current_debt", "equity", "retained_earnings", "lt_debt_payments", "lt_debt_issuance"]
        st.dataframe((d[show] / 1e7).T.round(0), width="stretch")
        st.markdown("**Computed metrics**")
        mk = [k_ for k_ in METRIC_INFO if k_ in m]
        st.dataframe(m[mk].T.rename(index=lambda k_: METRIC_INFO[k_][0]).replace([np.inf], np.nan).round(3), width="stretch")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            pd.DataFrame({"Item": ["Company", "Symbol", "Sector", "Latest FY", "Score", "Decision", "Data source", "DSCR principal basis"],
                          "Value": [name, symbol, industry, y, round(sc["score"], 1), text, fin["source"], PRINCIPAL_BASES[principal_basis]]}
                         ).to_excel(xw, sheet_name="Summary", index=False)
            (d / 1e7).T.to_excel(xw, sheet_name="Statements (INR cr)")
            m.T.to_excel(xw, sheet_name="Metrics")
            sc["table"].T.to_excel(xw, sheet_name="Score build-up")
            pd.DataFrame([{"Metric": v[0], "Group": v[1], "Formula": v[2], "Interpretation": v[3]} for v in METRIC_INFO.values()]
                         ).to_excel(xw, sheet_name="Formulas", index=False)
            pd.DataFrame([{"Metric": k_, "Pillar": v[0], "Score 0 at": v[1], "Score 100 at": v[2]} for k_, v in SCALES.items()]
                         ).to_excel(xw, sheet_name="Score scales", index=False)
            pd.DataFrame(al).to_excel(xw, sheet_name="Alerts", index=False)
            pd.DataFrame(sig).to_excel(xw, sheet_name="AI signals", index=False)
        st.download_button("⬇ Download calculation workbook (.xlsx)", buf.getvalue(), f"{symbol}_credit_calculations.xlsx", type="primary")

# ================================================================= SCREENER
elif mode == "Portfolio screener":
    st.markdown("### Portfolio screener – rank borrowers by credit early-warning score")
    n5 = nifty500()
    n5 = n5[n5["industry"] != "Financial Services"]
    with st.expander("Screen new companies (live)", expanded=screen_df() is None):
        c = st.columns([2, 1, 1])
        secs = c[0].multiselect("Sectors (Nifty 500, excl. financials)", sorted(n5["industry"].unique()),
                                default=["Metals & Mining"])
        extra = c[1].text_input("Extra NSE symbols (comma-separated)", "")
        c[2].write(""); go_ = c[2].button("Run screen", type="primary")
        todo = n5[n5["industry"].isin(secs)][["symbol", "name", "industry"]].values.tolist()
        for s_ in [x.strip().upper() for x in extra.split(",") if x.strip()]:
            nm, ind = company_meta(s_)
            todo.append([s_, nm, ind])
        st.caption(f"{len(todo)} companies selected. Allow ~2 seconds per company (Yahoo rate limits). "
                   "For the full Nifty 500 run `python batch_screen.py` once from the terminal.")
        if go_ and todo:
            from batch_screen import save, screen
            bar = st.progress(0.0)
            df = screen([tuple(t) for t in todo], principal_basis,
                        progress=lambda i, n, s_: bar.progress(i / n, text=f"{s_} ({i}/{n})"))
            save(df)
            if df.attrs.get("failed"):
                st.warning("Could not fetch: " + ", ".join(f[0] for f in df.attrs["failed"]))
            st.rerun()
    scr = screen_df()
    if scr is None:
        st.stop()
    c = st.columns([2, 2, 1])
    fs = c[0].multiselect("Filter sector", sorted(scr["industry"].unique()))
    fd = c[1].multiselect("Filter decision", ["LEND", "LEND+COVENANTS", "WATCH", "DECLINE"])
    v = scr.copy()
    if fs: v = v[v["industry"].isin(fs)]
    if fd: v = v[v["decision"].isin(fd)]
    k = st.columns(5)
    with k[0]: tile("Borrowers screened", f"{len(v)}")
    for c_, dcn in zip(k[1:], ["LEND", "LEND+COVENANTS", "WATCH", "DECLINE"]):
        with c_: tile(dcn, f"{(v['decision'] == dcn).sum()}", band_for({"LEND": 80, "LEND+COVENANTS": 60, "WATCH": 45, "DECLINE": 10}[dcn])[1])
    c = st.columns([1.3, 1])
    with c[0]:
        vv = v.sort_values("score")
        cmap = {"LEND": GOOD, "LEND+COVENANTS": WARN, "WATCH": SERIOUS, "DECLINE": CRIT}
        fig = go.Figure(go.Bar(x=vv["score"], y=vv["symbol"], orientation="h", marker=dict(color=[cmap[x] for x in vv["decision"]], cornerradius=4),
                               text=[f"{x:.0f}" for x in vv["score"]], textposition="outside", textfont=dict(color=INK, size=10),
                               customdata=np.stack([vv["name"], vv["decision"], vv["high_alerts"]], axis=1),
                               hovertemplate="%{customdata[0]}<br>Score %{x:.0f} · %{customdata[1]}<br>High alerts: %{customdata[2]}<extra></extra>"))
        fig.update_layout(height=max(300, 22 * len(vv)), margin=dict(l=5, r=5, t=40, b=5), plot_bgcolor="#fff",
                          title=dict(text="Credit Early-Warning Score (colour = decision band)", font=dict(size=13, color=INK)),
                          xaxis=dict(range=[0, 108], gridcolor=GRID), bargap=0.3)
        st.plotly_chart(fig, width="stretch")
    with c[1]:
        vs = v.replace([np.inf, -np.inf], np.nan)
        fig = go.Figure()
        for dcn in ["LEND", "LEND+COVENANTS", "WATCH", "DECLINE"]:
            g_ = vs[vs["decision"] == dcn]
            fig.add_trace(go.Scatter(x=g_["altman_z_em"].clip(-5, 15), y=g_["dscr"].clip(-2, 6), mode="markers", name=dcn,
                                     marker=dict(size=10, color=cmap[dcn], line=dict(width=2, color="#fff")),
                                     customdata=np.stack([g_["symbol"], g_["altman_z_em"], g_["dscr"]], axis=1) if len(g_) else None,
                                     hovertemplate="<b>%{customdata[0]}</b><br>Altman Z'' %{customdata[1]:.2f}<br>DSCR %{customdata[2]:.2f}x<extra></extra>"))
        fig.add_vline(x=4.15, line=dict(dash="dot", color=CRIT), annotation_text="Z'' distress 4.15", annotation_font_color=INK2)
        fig.add_hline(y=1.25, line=dict(dash="dot", color=CRIT), annotation_text="DSCR 1.25x", annotation_font_color=INK2)
        fig.update_layout(height=460, margin=dict(l=5, r=5, t=40, b=5), plot_bgcolor="#fff", hovermode="closest",
                          legend=dict(orientation="h", y=-0.2),
                          title=dict(text="Risk map: distress vs repayment (bottom-left = danger; hover for names)", font=dict(size=13, color=INK)),
                          xaxis=dict(title="Altman Z'' (EM), clipped −5 to 15", gridcolor=GRID),
                          yaxis=dict(title="DSCR (x), clipped −2 to 6", gridcolor=GRID))
        st.plotly_chart(fig, width="stretch")
    cols = ["symbol", "name", "industry", "fy", "score", "score_change", "decision", "high_alerts", "risk_signals", "dscr",
            "quick_ratio", "altman_z_em", "ohlson_prob", "beneish_m", "sloan_ratio", "wc_days", "roce", "piotroski_f"]
    if "anomaly_score" in v: cols.append("anomaly_score")
    st.dataframe(v[cols].sort_values("score").replace([np.inf], np.nan).round(2), hide_index=True, width="stretch",
                 column_config={"score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f")})
    st.download_button("⬇ Download screen (.csv)", v.to_csv(index=False), "credit_screen.csv")

# ================================================================= COMPARE
elif mode == "Compare borrowers":
    st.markdown("### Compare borrowers side by side")
    picks = st.multiselect("Choose 2–4 NSE companies", labels, default=[l for l in labels if l.split(" – ")[0] in ("TATASTEEL", "JSWSTEEL", "SAIL")][:3],
                           max_selections=4)
    out, tables = {}, {}
    for p_ in picks:
        s_ = p_.split(" – ")[0]
        try:
            r = run(get_fin(s_)["data"], principal_basis)
            out[s_] = r
        except Exception as e:
            st.warning(f"{s_}: {e}")
    if out:
        rows = []
        for s_, r in out.items():
            y = r["score"]["latest"]
            row = {"Metric": "Score / Decision", s_: f"{r['score']['score']:.0f} · {r['score']['band'][0]}"}
            rows.append(row)
        comp = pd.DataFrame({"Metric": ["Credit Early-Warning Score", "Decision", "Latest FY"] + [METRIC_INFO[k_][0] for k_ in METRIC_INFO]})
        for s_, r in out.items():
            y = r["score"]["latest"]
            comp[s_] = [f"{r['score']['score']:.0f}", r["score"]["band"][0], str(y)] + \
                       [fmt(r["m"].at[y, k_], METRIC_INFO[k_][5]) for k_ in METRIC_INFO]
        cols4 = [S1, S2, S3, S4]
        fig = go.Figure()
        for i, (s_, r) in enumerate(out.items()):
            pv = r["score"]["pillars"]
            fig.add_trace(go.Bar(x=list(PILLARS), y=[pv[p] for p in PILLARS], name=s_, marker=dict(color=cols4[i], cornerradius=4)))
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(base_layout(fig, "Pillar scores (0–100, higher = safer)", 340), width="stretch")
        st.dataframe(comp, hide_index=True, width="stretch", height=900)

# ================================================================= METHODOLOGY
else:
    st.markdown("### Methodology – Credit Early-Warning Score (CEWS)")
    st.markdown("""
**User:** credit analyst at a bank / NBFC. **Problem:** hundreds of listed borrowers, limited time; warning signs hide in cash flows,
working capital and accounting choices rather than in reported profit. **Decision supported:** lend on standard terms, lend with
tighter covenants, watch-list, or decline/escalate.

**How the score works**
1. Each metric is converted to 0–100 on a linear scale between a *bad* and a *good* anchor (table below).
2. Metrics are averaged within six pillars; pillars are weighted (repayment capacity carries most weight).
3. **Knock-out rules** cap the score when one red flag should override averages: DSCR < 1.0x, both distress models in the
   distress zone, Beneish > −1.78 *with* high accruals, cash runway < 12 months, negative net worth, distorted data.
4. Bands: ≥70 Lend · 55–70 Lend with covenants · 40–55 Watch-list · <40 Decline.

**AI components:** (a) signal linker that combines metrics into credit-risk patterns, (b) Isolation-Forest anomaly detection and
robust sector z-scores across the screened universe, (c) LLM credit memo written only from the computed fact sheet, followed by an
automatic grounding check that traces every number in the memo back to the data.
""")
    st.markdown("**Pillar weights**")
    st.dataframe(pd.DataFrame({"Pillar": list(PILLARS), "Weight": [f"{w*100:.0f}%" for w in PILLARS.values()]}), hide_index=True)
    st.markdown("**Score scales**")
    st.dataframe(pd.DataFrame([{"Metric": METRIC_INFO.get(k_, (k_,))[0] if k_ in METRIC_INFO else k_, "Pillar": v[0],
                                "Score = 0 at": v[1], "Score = 100 at": v[2]} for k_, v in SCALES.items()]), hide_index=True, width="stretch")
    st.markdown("**Formulas**")
    st.dataframe(pd.DataFrame([{"Metric": v[0], "Group": v[1], "Formula": v[2], "Interpretation": v[3]} for v in METRIC_INFO.values()]),
                 hide_index=True, width="stretch")
    st.markdown("""
**Data limitations:** Yahoo Finance gives ~4 annual years for most NSE companies; quarterly/half-year data is not used. Principal repayment
is taken from cash-flow statements (sensitivity toggle provided). Ohlson's size term uses an INR→USD conversion and US GNP deflator
as an adaptation for Indian firms. Metrics are not designed for banks, NBFCs or insurers.
""")
