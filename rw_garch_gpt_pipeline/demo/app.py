"""Demo page. Section 1: a day forecast of GARCH(1,1) and the 3.36M GPT, computed live.
Section 2: final test results of all nine models (main's final_results.ipynb).
Run from P4v4/:  streamlit run demo/app.py"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live  # noqa: E402
import results  # noqa: E402

# notebook label -> name on the page
NAME = {"random walk": "Random walk", "GARCH(1,1) rolling": "GARCH(1,1)-t, rolling (benchmark)",
        "GARCH(p,q) rolling": "GARCH(p,q)-t, rolling", "zero-shot Chronos mini": "Chronos-T5 mini, zero-shot",
        "zero-shot Chronos tiny": "Chronos-T5 tiny, zero-shot", "fine-tuned Chronos": "Chronos-T5 mini, fine-tuned",
        "GPT 99K": "GPT 99K", "GPT 3.36M (main)": "GPT 3.36M (main)", "GPT 10.9M": "GPT 10.9M"}
# page colours; model colours in the order of NAME (GARCH orange, Chronos teal, GPT navy, random walk black)
P = dict(bg="#ffffff", text="#111111", note="#333333", bar="#c9c9c9")      # theme itself: demo/.streamlit/config.toml
COLOUR = dict(zip(NAME, ["#111111", "#c55a11", "#e69138", "#4db6ac", "#80cbc4", "#00796b",
                         "#8aa2e0", "#1b2a6b", "#3f63c8"]))
FONT = "Georgia, 'Times New Roman', serif"

st.set_page_config(page_title="GPT against GARCH", layout="wide")
st.markdown(f"""<style>
html, body, [class*="css"], h1, h2, h3, p, label, td, th, caption {{font-family: {FONT} !important;
     color: {P['text']} !important;}}
.block-container {{max-width: 1020px !important; padding-top: 2rem !important;}}
h1 {{font-size: 1.85rem !important; font-weight: 600 !important;}}
h2 {{font-size: 1.3rem !important; font-weight: 600 !important; border-bottom: 1px solid {P['text']};
     padding-bottom: 0.2rem; margin-top: 1.6rem !important;}}
h3 {{font-size: 1.05rem !important; font-weight: 600 !important;}}
table.bt {{border-collapse: collapse; width: 100%; font-size: 0.9rem; margin: 0.4rem 0 0.2rem;}}
table.bt th, table.bt td {{padding: 4px 7px; text-align: right; border: none; background: transparent !important;}}
table.bt th:first-child, table.bt td:first-child {{text-align: left;}}
table.bt thead tr {{border-top: 2px solid {P['text']}; border-bottom: 1px solid {P['text']};}}
table.bt tbody tr {{background: transparent !important;}}
table.bt tbody tr:last-child {{border-bottom: 2px solid {P['text']};}}
table.bt caption {{caption-side: top; text-align: left; font-weight: 600; padding-bottom: 4px;}}
div.note, div.note p {{font-size: 0.82rem !important; color: {P['note']} !important; line-height: 1.35;}}
</style>""", unsafe_allow_html=True)


def booktabs(df, caption):
    """Plain academic table: top, middle and bottom rules only."""
    head = "".join(f"<th>{c}</th>" for c in [""] + list(df.columns))
    body = "".join("<tr>" + f"<td>{i}</td>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for i, r in df.iterrows())
    st.markdown(f"<table class='bt'><caption>{caption}</caption><thead><tr>{head}</tr></thead>"
                f"<tbody>{body}</tbody></table>", unsafe_allow_html=True)


def note(text):
    st.markdown(f"<div class='note'>{text}</div>", unsafe_allow_html=True)


def figure(fig, title, height):
    fig.update_layout(template="simple_white", font=dict(family=FONT, size=13, color=P["text"]), height=height,
                      paper_bgcolor=P["bg"], plot_bgcolor=P["bg"],
                      title=dict(text=title, x=0, font=dict(family=FONT, size=14)), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.25, x=0))
    fig.update_xaxes(linecolor=P["text"], tickcolor=P["text"])
    fig.update_yaxes(linecolor=P["text"], tickcolor=P["text"])
    st.plotly_chart(fig, use_container_width=True, theme=None)


@st.cache_data(show_spinner="Forecasting…")
def day_forecast(_m, industry, day):
    return live.one_day(_m, industry, day)


@st.cache_data(show_spinner="Forecasting the window…")
def day_window(_m, industry, day):
    return live.window(_m, industry, day)


def fmt(df, spec):
    return df.apply(lambda c: c.map(lambda v: "–" if pd.isna(v) else spec[c.name].format(v)))


st.title("GPT against GARCH: one-day-ahead return forecasts")
note("49 Kenneth French industry portfolios, daily. Training ≤ 2010, validation 2011–2015, "
     "test 2016-01-04 to 2026-09-30 (scored once).")

# ---- 1. one day, computed live -------------------------------------------------------------------------------
st.header("1. Forecast for one day")
try:
    m = st.cache_resource(show_spinner="Loading data and the 3.36M GPT…")(live.load)()
except OSError as e:                                   # checkpoint missing or the data download failed
    m = None
    note(f"Day forecasts are not available: {e}.")
if m is not None:
    df = m["df"]
    c1, c2 = st.columns(2)
    industry = c1.selectbox("Industry", list(df.columns), index=list(df.columns).index("Banks"))
    pick = c2.date_input("Day", pd.Timestamp("2020-03-16").date(),
                         min_value=pd.Timestamp("1937-01-01").date(), max_value=df.index[-1].date())
    day = live.snap(m, industry, pick)
    t, actual = day_forecast(m, industry, day)
    w = day_window(m, industry, day)

    st.subheader(f"{industry}, {day:%d %B %Y}: actual return {actual:+.2f}%")
    inside = (t["q0.05"] <= actual) & (actual <= t["q0.95"])
    tab = pd.DataFrame({"Mean (%)": t["mean"].map("{:+.2f}".format), "σ (%)": t["sigma"].map("{:.2f}".format),
                        "90% interval (%)": [f"{a:+.2f} to {b:+.2f}" for a, b in zip(t["q0.05"], t["q0.95"])],
                        "Actual inside": inside.map({True: "yes", False: "no"})})
    booktabs(tab.rename(index=NAME), "Table 1. Forecasts for the day")

    fig = go.Figure()
    for k, r in t.iterrows():
        c, y = COLOUR[k], [NAME[k]] * 2
        fig.add_scatter(x=[r["q0.05"], r["q0.95"]], y=y, mode="lines", line=dict(color=c, width=2), showlegend=False)
        fig.add_scatter(x=[r["q0.25"], r["q0.75"]], y=y, mode="lines", line=dict(color=c, width=10), showlegend=False)
        fig.add_scatter(x=[r["q0.5"]], y=y[:1], mode="markers", showlegend=False,
                        marker=dict(color=P["bg"], size=10, line=dict(color=c, width=2)))
    fig.add_vline(x=actual, line=dict(color=P["text"], width=1.5, dash="dash"))
    lo, hi = min(t["q0.05"].min(), actual), max(t["q0.95"].max(), actual)
    fig.update_xaxes(title="return (%)", range=[lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)])
    figure(fig, "Figure 1. Forecast distributions: 5–95% (thin), 25–75% (thick), median (circle); dashed = actual", 230)

    fig = go.Figure()
    fig.add_bar(x=w.index, y=w["|r| x sqrt(pi/2)"], name="|r| × √(π/2)", marker_color=P["bar"])
    for k in t.index:
        fig.add_scatter(x=w.index, y=w[k], name=f"{NAME[k]} σ", mode="lines", line=dict(color=COLOUR[k], width=2.2))
    fig.add_shape(type="line", x0=day, x1=day, y0=0, y1=1, yref="paper", line=dict(color=P["text"], dash="dash"))
    fig.update_yaxes(title="% per day")
    figure(fig, f"Figure 2. Predicted σ against realised |r|, {len(w)} trading days around the day", 330)
    note("GARCH(1,1)-t is refit on the 2,520 returns before the month; the GPT reads the 512 days before the day. "
         "Fine-tuned Chronos is not shown here: its daily forecasts and checkpoint are not in the repository; "
         "its results are in section 2. Days before 2016 are in the training or validation period.")

# ---- 2. final results of all models ---------------------------------------------------------------------------
st.header("2. Final test results, all models (132,349 forecasts)")
R = st.cache_data(results.load)()
order = [k for k in NAME if k in R["scores"].index]
chosen = st.multiselect("Models", order, default=results.MAIN3, format_func=NAME.get)
chosen = [k for k in order if k in chosen] or results.MAIN3

booktabs(fmt(R["scores"].loc[chosen], {"CRPS (bp)": "{:.2f}", "QLIKE": "{:.3f}", "Cov90": "{:.3f}", "Cov95": "{:.3f}",
                                       "90% width": "{:.2f}", "leftover clustering": "{:.0%}"})
         .rename(index=NAME, columns={"Cov90": "90% cov.", "Cov95": "95% cov.", "90% width": "90% width (%)",
                                      "leftover clustering": "Leftover clustering"}),
         "Table 2. Scores over the test period")
rows = [k for k in chosen if k != results.REF] or results.MAIN3[1:]                     # GARCH(1,1) is the reference
booktabs(fmt(R["vs"].loc[rows], {"DM CRPS": "{:+.2f}", "p CRPS": "{:.3f}", "DM QLIKE": "{:+.2f}", "p QLIKE": "{:.3f}",
                                   "better (of 49)": "{:.0f}", "sig. better": "{:.0f}", "sig. worse": "{:.0f}",
                                   "best of 9": "{:.0f}"}).rename(index=NAME),
         "Table 3. Against GARCH(1,1): Diebold–Mariano tests and industries (CRPS)")
note("Lower CRPS and QLIKE are better. DM &lt; 0: better than GARCH(1,1) (Newey–West, pooled over industries). "
     "Industries: CRPS lower than GARCH(1,1); significantly better or worse by a per-industry DM test at 5%; "
     "lowest CRPS of all nine models. Leftover clustering: share of industries where Ljung–Box on squared "
     "standardized residuals rejects at 5%.")

view = st.selectbox("Figure 3", ["Whole period", "By year", "By volatility regime"])
fig = go.Figure()
if view == "Whole period":
    s = R["scores"].loc[chosen]
    for k in chosen:
        fig.add_scatter(x=[s.loc[k, "CRPS (bp)"]], y=[s.loc[k, "QLIKE"]], mode="markers", name=NAME[k],
                        marker=dict(color=COLOUR[k], size=12, line=dict(color=P["bg"], width=1)))
    fig.update_xaxes(title="CRPS (bp), lower is better")
    fig.update_yaxes(title="QLIKE, lower is better")
    title = "Figure 3. Distribution (CRPS) against volatility (QLIKE) accuracy"
else:
    tab = R["year"] if view == "By year" else R["regime"]
    gap = tab.loc[chosen] - tab.loc[results.REF]                                   # CRPS minus GARCH(1,1)
    for k in chosen:
        if view == "By year":
            fig.add_scatter(x=gap.columns, y=gap.loc[k], name=NAME[k], mode="lines+markers",
                            line=dict(color=COLOUR[k], width=2.2, dash="dot" if k == "random walk" else "solid"))
        else:
            fig.add_bar(x=gap.columns, y=gap.loc[k], name=NAME[k], marker_color=COLOUR[k])
    fig.add_hline(y=0, line=dict(color=P["text"], width=1))
    fig.update_yaxes(title="CRPS minus GARCH(1,1) (bp)")
    title = (f"Figure 3. CRPS against GARCH(1,1), {'by year' if view == 'By year' else 'calm / normal / turbulent days'}"
             " (below 0 = better)")
figure(fig, title, 380)
note("Source: final_results.ipynb on the main branch (alexgoferman/gpt-against-garch). Volatility regimes: terciles of "
     "the 49-industry mean |r| over the previous 21 days.")
