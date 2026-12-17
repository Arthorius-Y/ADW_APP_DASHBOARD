"""Dashboard Pemodelan dan Peramalan Volume Resi Harian — Agen Pengiriman Multi-Ekspedisi Solo.

Disusun sesuai Laporan Akhir Analisis Runtun Waktu (SDT 5, 2026) dengan tata letak
dan tema editorial hangat bergaya template Streamlit Forecasting Demo (Cairn Lab):
- Target tunggal: Volume Resi Harian (`total_resi`) dan rincian 5 mitra ekspedisi
  (WAHANA, Lion, JNE, JNT, TIKI) selama 92 hari Q3 2026 (1 Juli–30 September 2026).
- Model final: SARIMA(0,0,0)(0,1,1)7 murni (tanpa variabel eksogen), lengkap dengan
  perbandingan 3 kandidat teratas grid search, uji stasioneritas ADF & KPSS,
  korelogram ACF/PACF, diagnostik residual (Ljung-Box, ARCH-LM, McLeod-Li, Jarque-Bera),
  validasi 3-fold rolling CV (21 hari uji vs Seasonal Naive), ramalan 14 hari ke depan
  (CI 95%), dan 3 rekomendasi operasional.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

# ── Konfigurasi Halaman ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Peramalan Volume Resi Harian — Multi-Ekspedisi Solo",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Palet Editorial Hangat (Template Forecasting Demo) ─────────────────────────
PRIMARY = "#C2410C"
PRIMARY_DARK = "#9A3412"
TEAL = "#008A7B"
INDIGO = "#5B5BD6"
AMBER = "#B7791F"
BLUE = "#0369A1"

INK = "#1F1A14"
MUTED = "#7A7268"
BG_MAIN = "#FBF9F4"
BG_CARD = "#FFFFFF"
BG_SIDEBAR = "#F4EFE6"
BG_SURFACE = "#F2EDE3"
BORDER = "#E5DDCF"
BORDER_SIDEBAR = "#E0D7C7"
GRID_COLOR = "#EFEAE0"

GREEN_BG, GREEN_TXT = "#E9F3E4", "#3F7D20"
ORANGE_BG, ORANGE_TXT = "#FBEEE4", "#C2410C"
TEAL_BG, TEAL_TXT = "#E3F5F2", "#008A7B"
AMBER_BG, AMBER_TXT = "#FBF3E2", "#B7791F"
ROSE_BG, ROSE_TXT = "#FDECEC", "#B91C1C"
NEUTRAL_BG, NEUTRAL_TXT = "#F2EDE3", "#5E554A"

# ── Gaya CSS Editorial (Fraunces + Instrument Sans + JetBrains Mono) ───────────
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Instrument+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Instrument Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: {INK};
        background-color: {BG_MAIN};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {BG_SIDEBAR};
        border-right: 1px solid {BORDER_SIDEBAR};
    }}
    header[data-testid="stHeader"],
    .stAppHeader {{
        background: transparent !important;
        background-color: rgba(0, 0, 0, 0) !important;
    }}
    .block-container,
    .stMainBlockContainer {{
        padding-top: 2.2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1320px;
    }}

    /* Tipografi Editorial */
    h1, h2, .editorial-title {{
        font-family: 'Fraunces', Georgia, serif !important;
        color: {INK} !important;
        letter-spacing: -0.02em;
    }}
    .editorial-title {{
        font-size: 2.1rem;
        font-weight: 600;
        line-height: 1.15;
        margin: 0.1rem 0 0.2rem 0;
    }}
    .editorial-sub {{
        font-size: 0.9rem;
        color: {MUTED};
        margin-bottom: 0.75rem;
    }}
    .card-title {{
        font-size: 1.02rem;
        font-weight: 600;
        color: {INK};
        margin: 0 0 0.1rem 0;
    }}
    .card-sub {{
        font-size: 0.82rem;
        color: {MUTED};
        margin-bottom: 0.55rem;
    }}

    /* Tab Navigasi Atas -> Pill lembut */
    div[data-baseweb="tab-list"] {{
        gap: 0.35rem;
        border-bottom: 1px solid {BORDER};
        padding-bottom: 0.5rem;
        margin-bottom: 0.85rem;
    }}
    button[data-baseweb="tab"] {{
        font-family: 'Instrument Sans', sans-serif !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        color: {MUTED} !important;
        border-radius: 999px !important;
        padding: 0.42rem 0.95rem !important;
        background-color: transparent !important;
        border: none !important;
    }}
    button[data-baseweb="tab"] p {{
        color: {MUTED} !important;
        font-weight: 500 !important;
    }}
    button[data-baseweb="tab"]:hover {{
        background-color: {BG_SURFACE} !important;
        color: {INK} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: {BG_SURFACE} !important;
        color: {INK} !important;
        font-weight: 600 !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {INK} !important;
        font-weight: 600 !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        display: none !important;
    }}
    div[data-baseweb="tab-border"] {{
        background-color: {BORDER} !important;
    }}

    /* Segmented Control -> Pill Terracotta */
    div[data-testid="stButtonGroup"],
    div[data-baseweb="button-group"] {{
        display: inline-flex !important;
        flex-wrap: nowrap !important;
        gap: 0.15rem !important;
        background: {BG_CARD} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 999px !important;
        padding: 0.18rem !important;
        margin-bottom: 0.5rem !important;
    }}
    div[data-testid="stButtonGroup"] button,
    div[data-baseweb="button-group"] button {{
        border: 1px solid transparent !important;
        border-radius: 999px !important;
        background: transparent !important;
        color: {MUTED} !important;
        font-family: 'Instrument Sans', sans-serif !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        padding: 0.28rem 0.9rem !important;
        min-height: 1.95rem !important;
        white-space: nowrap !important;
        box-shadow: none !important;
    }}
    div[data-testid="stButtonGroup"] button:hover,
    div[data-baseweb="button-group"] button:hover {{
        background: {BG_SURFACE} !important;
        color: {INK} !important;
    }}
    div[data-testid="stButtonGroup"] button[aria-checked="true"],
    div[data-testid="stButtonGroup"] button[aria-pressed="true"],
    button[data-testid="stBaseButton-segmented_controlActive"],
    button[kind="segmented_controlActive"] {{
        background: {ORANGE_BG} !important;
        border: 1.5px solid {PRIMARY} !important;
        color: {PRIMARY} !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stButtonGroup"] button[aria-checked="true"] p,
    div[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
    button[data-testid="stBaseButton-segmented_controlActive"] p,
    button[kind="segmented_controlActive"] p {{
        color: {PRIMARY} !important;
        font-weight: 600 !important;
    }}

    /* Tombol Pill */
    div.stButton > button,
    div.stDownloadButton > button {{
        border-radius: 999px !important;
        font-weight: 500 !important;
        border: 1px solid {BORDER} !important;
        background-color: {BG_CARD} !important;
        color: {INK} !important;
    }}
    div.stButton > button:hover,
    div.stDownloadButton > button:hover {{
        border-color: {PRIMARY} !important;
        color: {PRIMARY} !important;
    }}

    /* Kartu Kontainer & Metrik */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stMetric"] {{
        background-color: {BG_CARD} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 14px !important;
    }}
    div[data-testid="stMetricValue"] {{
        font-family: 'Instrument Sans', sans-serif !important;
        font-size: 1.85rem !important;
        font-weight: 600 !important;
        color: {INK} !important;
    }}
    div[data-testid="stMetricLabel"] {{
        color: {MUTED} !important;
        font-weight: 500 !important;
    }}
    div[data-testid="stSlider"] div[role="slider"] {{
        background-color: {PRIMARY} !important;
        border-color: {PRIMARY} !important;
    }}

    /* Brand Sidebar */
    .brand-row {{
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin-bottom: 1.15rem;
        padding-bottom: 0.85rem;
        border-bottom: 1px solid {BORDER_SIDEBAR};
    }}
    .brand-icon {{
        width: 34px;
        height: 34px;
        border-radius: 9px;
        background: {PRIMARY};
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.05rem;
        font-weight: 700;
        flex-shrink: 0;
    }}
    .brand-name {{
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.18rem;
        font-weight: 700;
        color: {INK};
        line-height: 1.05;
    }}
    .brand-lab {{
        font-family: 'Instrument Sans', sans-serif;
        font-size: 0.66rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        color: {MUTED};
        margin-left: 0.25rem;
        text-transform: uppercase;
    }}
    .brand-sub {{
        font-size: 0.72rem;
        color: {MUTED};
        margin-top: 0.12rem;
    }}

    /* Kartu Kustom */
    .cairn-card {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        height: 100%;
    }}
    .cairn-label {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {MUTED};
        margin-bottom: 0.3rem;
    }}
    .cairn-value {{
        font-size: 1.55rem;
        font-weight: 600;
        color: {INK};
        line-height: 1.18;
        margin-bottom: 0.45rem;
    }}
    .cairn-caption {{
        font-size: 0.81rem;
        color: {MUTED};
        line-height: 1.48;
    }}
    .pill {{
        display: inline-block;
        padding: 0.18rem 0.62rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
    }}
    .brief-tag {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {PRIMARY};
        margin-top: 0.35rem;
    }}
    .info-banner {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-left: 4px solid {PRIMARY};
        border-radius: 12px;
        padding: 0.8rem 1.1rem;
        font-size: 0.88rem;
        color: {INK};
        margin-top: 0.7rem;
    }}
    .action-note {{
        border-radius: 10px;
        padding: 0.55rem 0.78rem;
        font-size: 0.8rem;
        font-weight: 500;
        margin-top: 0.7rem;
    }}
    .dataset-pill {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 0.48rem 0.68rem;
        font-size: 0.78rem;
        color: {INK};
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 0.35rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Konstanta Domain Sesuai Laporan Akhir ──────────────────────────────────────
HARI_ID = {
    0: "Senin", 1: "Selasa", 2: "Rabu", 3: "Kamis",
    4: "Jumat", 5: "Sabtu", 6: "Minggu",
}
HARI_SHORT = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
BULAN_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
    7: "Jul", 8: "Agt", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}
BULAN_FULL = {
    7: "Juli", 8: "Agustus", 9: "September",
}
EKSPEDISI_LIST = ["WAHANA", "Lion", "JNE", "JNT", "TIKI"]
EKSPEDISI_OPTIONS = ["Semua Ekspedisi"] + EKSPEDISI_LIST

SARIMA_CANDIDATES = {
    "SARIMA(0,0,0)(0,1,1)7": ((0, 0, 0), (0, 1, 1, 7), "Model Final"),
    "SARIMA(0,0,0)(1,1,0)7": ((0, 0, 0), (1, 1, 0, 7), "Pembanding AR"),
    "SARIMA(2,1,0)(0,1,1)7": ((2, 1, 0), (0, 1, 1, 7), "Kandidat 3"),
}

_METRIC_PARAMS = set(inspect.signature(st.metric).parameters.keys())
HAS_METRIC_SPARKLINE = "chart_data" in _METRIC_PARAMS
HAS_METRIC_BORDER = "border" in _METRIC_PARAMS
HAS_METRIC_DELTA_DESC = "delta_description" in _METRIC_PARAMS


# ── Helper Format & UI ─────────────────────────────────────────────────────────
def fmt_id(value: float, decimals: int = 2) -> str:
    s = f"{value:,.{decimals}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def tgl_id(dt: pd.Timestamp) -> str:
    return f"{dt.day} {BULAN_ID[dt.month]} {dt.year}"


def tgl_short(dt: pd.Timestamp) -> str:
    return f"{dt.day} {BULAN_ID[dt.month]}"


def build_tick_subset(dt_series: pd.Series, max_ticks: int = 10):
    n = len(dt_series)
    if n == 0:
        return [], []
    step = max(1, int(np.ceil(n / max_ticks)))
    idxs = list(range(0, n, step))
    if (n - 1) not in idxs:
        if len(idxs) >= 2 and (n - 1 - idxs[-1]) < step:
            idxs[-1] = n - 1
        else:
            idxs.append(n - 1)
    return [dt_series.iloc[i] for i in idxs], [tgl_short(dt_series.iloc[i]) for i in idxs]


def segmented_or_radio(label: str, options: list[str], default: str, key: str) -> str:
    if hasattr(st, "segmented_control"):
        sel = st.segmented_control(
            label,
            options,
            default=default,
            label_visibility="collapsed",
            key=key,
        )
        return sel if sel in options else default
    idx = options.index(default) if default in options else 0
    return st.radio(
        label,
        options,
        index=idx,
        horizontal=True,
        label_visibility="collapsed",
        key=key,
    )


def render_kpi_metric(
    label: str,
    value: str,
    delta: str | None = None,
    *,
    delta_color: str = "normal",
    delta_description: str | None = None,
    chart_data=None,
    chart_type: str = "area",
    help_text: str | None = None,
) -> None:
    kwargs: dict = {
        "label": label,
        "value": value,
        "delta": delta,
        "delta_color": delta_color,
        "help": help_text,
    }
    if HAS_METRIC_BORDER:
        kwargs["border"] = True
    if HAS_METRIC_DELTA_DESC and delta_description is not None:
        kwargs["delta_description"] = delta_description
    if HAS_METRIC_SPARKLINE and chart_data is not None:
        kwargs["chart_data"] = list(chart_data)
        kwargs["chart_type"] = chart_type
    st.metric(**kwargs)


def cairn_card_html(label: str, value: str, badge_text: str, bg: str = ORANGE_BG, txt: str = ORANGE_TXT, caption: str = "") -> str:
    cap_html = f'<div class="cairn-caption" style="margin-top:0.45rem;">{caption}</div>' if caption else ""
    return (
        f'<div class="cairn-card">'
        f'  <div class="cairn-label">{label}</div>'
        f'  <div class="cairn-value">{value}</div>'
        f'  <span class="pill" style="background:{bg};color:{txt};">{badge_text}</span>'
        f'  {cap_html}'
        f'</div>'
    )


def apply_editorial_layout(fig: go.Figure, height: int = 340, y_title: str = "", x_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=16, t=34, b=14),
        separators=",.",
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        font=dict(family="Instrument Sans, sans-serif", color=INK, size=11.5),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=11.5, color=MUTED)) if x_title else None,
            tickfont=dict(size=11, color=MUTED),
            showline=True,
            linecolor=BORDER,
            showgrid=False,
            ticks="outside",
            tickcolor=BORDER,
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=11.5, color=MUTED)) if y_title else None,
            tickfont=dict(size=11, color=MUTED),
            gridcolor=GRID_COLOR,
            showline=False,
            zeroline=True,
            zerolinecolor=BORDER,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, font=dict(size=11)),
        hovermode="x unified",
    )
    return fig


def reset_controls() -> None:
    st.session_state["ekspedisi"] = "Semua Ekspedisi"
    st.session_state["model_name"] = "SARIMA(0,0,0)(0,1,1)7"
    st.session_state["horizon"] = 14
    st.session_state["ci_level"] = "95%"


# ── Load Dataset ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file_source) -> pd.DataFrame:
    df = pd.read_csv(file_source)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").reset_index(drop=True)
    df["nama_hari_id"] = df["tanggal"].dt.dayofweek.map(HARI_ID)
    df["hari_singkat"] = df["tanggal"].dt.dayofweek.map(dict(enumerate(HARI_SHORT)))
    if "nama_bulan" not in df.columns:
        df["nama_bulan"] = df["tanggal"].dt.month.map(lambda m: BULAN_FULL.get(m, BULAN_ID[m]))
    return df


# ── Pemodelan SARIMA Murni, Diagnostik & 3-Fold Rolling CV ─────────────────────
def compute_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    wape = float(np.sum(np.abs(err)) / np.sum(actual) * 100.0) if np.sum(actual) > 0 else np.nan
    return {"WAPE": wape, "MAE": mae, "RMSE": rmse}


@st.cache_data(show_spinner=False)
def fit_sarima_and_forecast(
    y_values: tuple[float, ...],
    dates_iso: tuple[str, ...],
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    horizon: int,
    alpha: float,
) -> dict:
    y = pd.Series(y_values, dtype=float)
    dates = pd.to_datetime(list(dates_iso))

    res = SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False)

    fc = res.get_forecast(steps=horizon)
    mean = np.maximum(0.0, fc.predicted_mean.to_numpy(dtype=float))
    ci_main = fc.conf_int(alpha=alpha)
    ci_low = np.maximum(0.0, ci_main.iloc[:, 0].to_numpy(dtype=float))
    ci_high = np.maximum(0.0, ci_main.iloc[:, 1].to_numpy(dtype=float))

    # Pita dalam 50% untuk visualisasi fan chart ala template
    ci50 = fc.conf_int(alpha=0.50)
    ci50_low = np.maximum(0.0, ci50.iloc[:, 0].to_numpy(dtype=float))
    ci50_high = np.maximum(0.0, ci50.iloc[:, 1].to_numpy(dtype=float))

    future_dates = pd.date_range(start=dates.max() + pd.Timedelta(days=1), periods=horizon, freq="D")

    # Residual pasca-burn-in (n = 85 untuk s = 7)
    resid = pd.Series(res.resid).iloc[7:].reset_index(drop=True)
    resid_dates = dates.iloc[7:].reset_index(drop=True)

    lb = acorr_ljungbox(resid, lags=[7, 14], return_df=True)
    _, arch1_p, _, _ = het_arch(resid, nlags=1)
    arch1_stat = float(het_arch(resid, nlags=1)[0])
    arch7_stat, arch7_p, _, _ = het_arch(resid, nlags=7)
    ml = acorr_ljungbox(resid ** 2, lags=[7, 14], return_df=True)
    jb_stat, jb_p = stats.jarque_bera(resid)
    skew_val = float(stats.skew(resid))
    kurt_val = float(stats.kurtosis(resid, fisher=False))

    coef_rows = []
    for p_name in res.params.index:
        coef_rows.append(
            {
                "Parameter": p_name,
                "Koefisien": float(res.params[p_name]),
                "Std. Error": float(res.bse[p_name]),
                "z-stat": float(res.zvalues[p_name]),
                "p-value": float(res.pvalues[p_name]),
            }
        )

    return {
        "aic": float(res.aic),
        "bic": float(res.bic),
        "future_dates": future_dates,
        "mean": mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci50_low": ci50_low,
        "ci50_high": ci50_high,
        "resid": resid,
        "resid_dates": resid_dates,
        "coef_df": pd.DataFrame(coef_rows),
        "diag": {
            "lb7_stat": float(lb.loc[7, "lb_stat"]),
            "lb7_p": float(lb.loc[7, "lb_pvalue"]),
            "lb14_stat": float(lb.loc[14, "lb_stat"]),
            "lb14_p": float(lb.loc[14, "lb_pvalue"]),
            "arch1_stat": arch1_stat,
            "arch1_p": float(arch1_p),
            "arch7_stat": float(arch7_stat),
            "arch7_p": float(arch7_p),
            "ml7_stat": float(ml.loc[7, "lb_stat"]),
            "ml7_p": float(ml.loc[7, "lb_pvalue"]),
            "ml14_stat": float(ml.loc[14, "lb_stat"]),
            "ml14_p": float(ml.loc[14, "lb_pvalue"]),
            "jb_stat": float(jb_stat),
            "jb_p": float(jb_p),
            "skew": skew_val,
            "kurt": kurt_val,
        },
    }


@st.cache_data(show_spinner=False)
def run_3fold_rolling_cv(
    y_values: tuple[float, ...],
    dates_iso: tuple[str, ...],
    test_len: int = 7,
    n_folds: int = 3,
) -> dict:
    """Validasi out-of-sample leak-free 3-fold rolling CV (21 hari uji: 10–30 Sep 2026)."""
    y = pd.Series(y_values, dtype=float)
    dates = pd.to_datetime(list(dates_iso))
    total_n = len(y)

    preds_map: dict[str, list[float]] = {name: [] for name in SARIMA_CANDIDATES}
    preds_map["Seasonal Naive (Lag 7)"] = []
    actual_all: list[float] = []
    oos_dates: list[pd.Timestamp] = []

    for k in range(n_folds, 0, -1):
        split_end = total_n - k * test_len
        y_tr = y.iloc[:split_end]
        y_te = y.iloc[split_end:split_end + test_len]

        actual_all.extend(y_te.to_numpy(dtype=float).tolist())
        oos_dates.extend(dates.iloc[split_end:split_end + test_len].tolist())

        # Seasonal Naive (Lag 7)
        naive_pred = y.iloc[split_end - 7:split_end - 7 + test_len].to_numpy(dtype=float)
        preds_map["Seasonal Naive (Lag 7)"].extend(naive_pred.tolist())

        for name, (order, sorder, _) in SARIMA_CANDIDATES.items():
            m = SARIMAX(
                y_tr,
                order=order,
                seasonal_order=sorder,
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit(disp=False)
            p = np.maximum(0.0, m.get_forecast(steps=test_len).predicted_mean.to_numpy(dtype=float))
            preds_map[name].extend(p.tolist())

    actual_arr = np.array(actual_all, dtype=float)
    cv_rows = []
    for name, p_list in preds_map.items():
        m_dict = compute_metrics(actual_arr, np.array(p_list, dtype=float))
        cv_rows.append(
            {
                "Model": name,
                "CV WAPE (%)": round(m_dict["WAPE"], 2),
                "CV MAE": round(m_dict["MAE"], 2),
                "CV RMSE": round(m_dict["RMSE"], 2),
            }
        )

    return {
        "cv_table": pd.DataFrame(cv_rows),
        "oos_dates": pd.to_datetime(oos_dates),
        "oos_actual": actual_arr,
        "oos_preds": {k: np.array(v, dtype=float) for k, v in preds_map.items()},
    }


@st.cache_data(show_spinner=False)
def build_candidate_table(y_values: tuple[float, ...], dates_iso: tuple[str, ...]) -> pd.DataFrame:
    cv_res = run_3fold_rolling_cv(y_values, dates_iso)
    cv_lookup = cv_res["cv_table"].set_index("Model")["CV WAPE (%)"].to_dict()

    rows = []
    for name, (order, sorder, status) in SARIMA_CANDIDATES.items():
        fit = fit_sarima_and_forecast(y_values, dates_iso, order, sorder, horizon=14, alpha=0.05)
        rows.append(
            {
                "Model": name,
                "AIC": round(fit["aic"], 2),
                "BIC": round(fit["bic"], 2),
                "p-val LB(7)": round(fit["diag"]["lb7_p"], 4),
                "p-val LB(14)": round(fit["diag"]["lb14_p"], 4),
                "CV WAPE (%)": cv_lookup.get(name, np.nan),
                "Status": status,
            }
        )
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


# ── Builder Grafik Plotly ──────────────────────────────────────────────────────
def build_forecast_fan_chart(
    df: pd.DataFrame,
    y_series: pd.Series,
    fit_res: dict,
    cv_res: dict,
    model_name: str,
    ci_label: str,
) -> go.Figure:
    max_dt = df["tanggal"].max()
    fut_dates = fit_res["future_dates"]
    all_dates = pd.concat([df["tanggal"], pd.Series(fut_dates)], ignore_index=True)
    tv, tt = build_tick_subset(all_dates, max_ticks=11)

    fig = go.Figure()

    # Aktual 92 hari
    fig.add_trace(
        go.Scatter(
            x=df["tanggal"],
            y=y_series,
            mode="lines",
            name="Aktual (92 Hari)",
            line=dict(color=INK, width=2.0),
        )
    )

    # Prediksi OOS 3-Fold CV (21 hari uji: 10–30 Sep)
    if model_name in cv_res["oos_preds"]:
        fig.add_trace(
            go.Scatter(
                x=cv_res["oos_dates"],
                y=cv_res["oos_preds"][model_name],
                mode="lines",
                name="Validasi OOS 3-Fold CV (21 Hari)",
                line=dict(color=TEAL, width=2.0, dash="dash"),
            )
        )

    # Pita CI utama (95% atau 80%)
    fig.add_trace(
        go.Scatter(
            x=list(fut_dates) + list(fut_dates[::-1]),
            y=list(fit_res["ci_high"]) + list(fit_res["ci_low"][::-1]),
            fill="toself",
            fillcolor="rgba(194,65,12,0.13)",
            line=dict(color="rgba(255,255,255,0)"),
            name=f"Interval Kepercayaan {ci_label}",
            hoverinfo="skip",
        )
    )

    # Pita dalam 50% (estetika fan chart)
    fig.add_trace(
        go.Scatter(
            x=list(fut_dates) + list(fut_dates[::-1]),
            y=list(fit_res["ci50_high"]) + list(fit_res["ci50_low"][::-1]),
            fill="toself",
            fillcolor="rgba(194,65,12,0.23)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Rentang 50%",
            hoverinfo="skip",
        )
    )

    # Garis ramalan titik
    fig.add_trace(
        go.Scatter(
            x=fut_dates,
            y=fit_res["mean"],
            mode="lines+markers",
            name=f"Ramalan ({len(fut_dates)} Hari)",
            line=dict(color=PRIMARY, width=2.5),
            marker=dict(size=5, color="#FFFFFF", line=dict(color=PRIMARY, width=1.8)),
        )
    )

    # Garis batas akhir data historis
    fig.add_shape(
        type="line",
        x0=max_dt,
        x1=max_dt,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(dash="dash", color=MUTED, width=1.2),
    )
    fig.add_annotation(
        x=max_dt,
        y=1.02,
        yref="paper",
        text=f"Akhir data ({tgl_short(max_dt)})",
        showarrow=False,
        font=dict(size=10.5, color=MUTED),
    )

    apply_editorial_layout(fig, height=385, y_title="Volume Resi / Hari")
    fig.update_xaxes(tickvals=tv, ticktext=tt)
    return fig


def build_correlogram_fig(series: pd.Series, nlags: int, kind: str, title_y: str) -> go.Figure:
    vals = acf(series, nlags=nlags) if kind == "acf" else pacf(series, nlags=nlags, method="ywm")
    lags = list(range(1, nlags + 1))
    y_vals = vals[1:]
    ci_bound = 1.96 / np.sqrt(len(series))

    fig = go.Figure()
    for lg, val in zip(lags, y_vals):
        is_s7 = (lg % 7 == 0)
        c = PRIMARY if is_s7 else INK
        fig.add_trace(
            go.Scatter(
                x=[lg, lg],
                y=[0, val],
                mode="lines",
                line=dict(color=c, width=2.0 if is_s7 else 1.4),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=lags,
            y=y_vals,
            mode="markers",
            marker=dict(
                size=6.5,
                color=[PRIMARY if lg % 7 == 0 else INK for lg in lags],
            ),
            hovertemplate="Lag %{x}: %{y:.4f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_hrect(
        y0=-ci_bound,
        y1=ci_bound,
        fillcolor="rgba(0,138,123,0.10)",
        line_width=0,
    )
    fig.add_hline(y=ci_bound, line_dash="dash", line_color=TEAL, line_width=1.2)
    fig.add_hline(y=-ci_bound, line_dash="dash", line_color=TEAL, line_width=1.2)
    fig.add_hline(y=0, line_color=BORDER, line_width=1.0)

    apply_editorial_layout(fig, height=245, y_title=title_y, x_title="Lag (Hari)")
    fig.update_xaxes(dtick=1 if nlags <= 14 else 2)
    fig.update_layout(hovermode="closest")
    return fig


# ── Inisialisasi State & Sidebar ───────────────────────────────────────────────
for _k, _v in {
    "ekspedisi": "Semua Ekspedisi",
    "model_name": "SARIMA(0,0,0)(0,1,1)7",
    "horizon": 14,
    "ci_level": "95%",
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

DATA_CANDIDATES = [
    Path("dataset_final_harian_92hari.csv"),
    Path("ADW/data/dataset_final_harian_92hari.csv"),
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), None)

with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-icon">S</div>
          <div>
            <div><span class="brand-name">sarima</span><span class="brand-lab">SOLO</span></div>
            <div class="brand-sub">Multi-Ekspedisi · Volume Resi Harian</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Pengaturan Peramalan**")
    horizon = st.slider(
        "Horizon ramalan (hari)",
        min_value=7,
        max_value=30,
        step=1,
        format="%d hari",
        key="horizon",
        help="Default laporan adalah 14 hari ke depan (1–14 Oktober 2026).",
    )
    model_name = st.selectbox(
        "Model SARIMA murni (s = 7)",
        list(SARIMA_CANDIDATES.keys()),
        key="model_name",
        help="Tiga kandidat teratas grid search dari Tabel 3.3 laporan.",
    )
    st.markdown("<div style='font-size:0.84rem;margin-top:0.5rem;margin-bottom:0.25rem;'>Interval kepercayaan (CI)</div>", unsafe_allow_html=True)
    ci_level = segmented_or_radio("Interval kepercayaan", ["95%", "80%"], default=st.session_state["ci_level"], key="ci_level")
    alpha = 0.05 if ci_level == "95%" else 0.20

    with st.expander("Dataset Aktif", expanded=False):
        if DATA_PATH is not None:
            df_source = DATA_PATH
            st.markdown(
                f'<div class="dataset-pill"><span>{DATA_PATH.name}</span>'
                '<span style="color:#3F7D20;font-weight:600;font-size:0.74rem;">Aktif</span></div>',
                unsafe_allow_html=True,
            )
        else:
            uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"], label_visibility="collapsed")
            if uploaded is None:
                st.warning("Letakkan `dataset_final_harian_92hari.csv` di folder yang sama dengan `app.py`, atau unggah di sini.")
                st.stop()
            df_source = uploaded

    st.caption("Pemodelan SARIMA murni variabel tunggal (`total_resi`) tanpa variabel eksogen.")
    st.markdown(
        f"<div style='font-size:0.74rem;color:{MUTED};margin-top:0.9rem;'>"
        "Prodi Sains Data — FST UIN Raden Mas Said Surakarta (SDT 5, 2026)</div>",
        unsafe_allow_html=True,
    )


# ── Muat Data & Jalankan Model ─────────────────────────────────────────────────
df = load_data(df_source)
n_days = len(df)
min_dt, max_dt = df["tanggal"].min(), df["tanggal"].max()
periode_str = f"{tgl_id(min_dt)} – {tgl_id(max_dt)}"
dates_iso = tuple(df["tanggal"].dt.strftime("%Y-%m-%d").tolist())

ekspedisi = st.session_state["ekspedisi"]
order_sel, sorder_sel, status_sel = SARIMA_CANDIDATES[model_name]

y_active = df["total_resi"].astype(float) if ekspedisi == "Semua Ekspedisi" else df[f"resi_{ekspedisi}"].astype(float)
y_tuple = tuple(y_active.tolist())
y_total_tuple = tuple(df["total_resi"].astype(float).tolist())

fit_res = fit_sarima_and_forecast(y_tuple, dates_iso, order_sel, sorder_sel, horizon=horizon, alpha=alpha)
cv_res = run_3fold_rolling_cv(y_tuple, dates_iso, test_len=7, n_folds=3)
cv_lookup = cv_res["cv_table"].set_index("Model")

wape_model = float(cv_lookup.loc[model_name, "CV WAPE (%)"])
wape_naive = float(cv_lookup.loc["Seasonal Naive (Lag 7)", "CV WAPE (%)"])
wape_diff = wape_model - wape_naive

# Ringkasan 5 ekspedisi (Tabel 3.1)
tot_resi_all = int(df["total_resi"].sum())
eksp_rows = []
for rank_i, k in enumerate(EKSPEDISI_LIST, 1):
    tot_k = int(df[f"resi_{k}"].sum())
    eksp_rows.append(
        {
            "Mitra Ekspedisi": k,
            "Total Resi": tot_k,
            "Pangsa (%)": round(tot_k / tot_resi_all * 100.0, 2),
            "Rata-rata/Hari": round(tot_k / n_days, 2),
            "Peringkat": rank_i,
        }
    )
eksp_summary = pd.DataFrame(eksp_rows)
top2_share = float(eksp_summary.loc[eksp_summary["Mitra Ekspedisi"].isin(["WAHANA", "Lion"]), "Pangsa (%)"].sum())

# ── Header Utama & Filter Ekspedisi ────────────────────────────────────────────
hdr_l, hdr_r = st.columns([6.8, 1.5], vertical_alignment="center")
with hdr_l:
    st.markdown('<div class="editorial-title">Peramalan Volume Resi Harian</div>', unsafe_allow_html=True)
    fut_start = tgl_id(fit_res["future_dates"][0])
    fut_end = tgl_id(fit_res["future_dates"][-1])
    st.markdown(
        f'<div class="editorial-sub">Agen Pengiriman Multi-Ekspedisi Solo · {ekspedisi} · '
        f'{model_name} · {horizon} hari ({fut_start} – {fut_end})</div>',
        unsafe_allow_html=True,
    )
with hdr_r:
    st.button("Reset default", on_click=reset_controls, use_container_width=True)

segmented_or_radio("Mitra Ekspedisi", EKSPEDISI_OPTIONS, default=st.session_state["ekspedisi"], key="ekspedisi")

# ── Navigasi 4 Tab Sesuai Struktur Laporan ─────────────────────────────────────
tab_fc, tab_desc, tab_diag, tab_rek = st.tabs(
    [
        "Peramalan",
        "Deskripsi & Musiman",
        "Stasioneritas & Diagnostik",
        "Rekomendasi Operasional",
    ]
)


# ==============================================================================
# TAB 1: PERAMALAN (TATA LETAK FORECAST DEMO + BAGIAN 3.4 LAPORAN)
# ==============================================================================
with tab_fc:
    pred_vals = fit_res["mean"]
    ci_hi = fit_res["ci_high"]
    ci_lo = fit_res["ci_low"]
    fut_dates = fit_res["future_dates"]

    tot_pred = float(pred_vals.sum())
    avg_pred = float(pred_vals.mean())
    hist_avg = float(y_active.mean())
    delta_avg_pct = ((avg_pred - hist_avg) / hist_avg * 100.0) if hist_avg > 0 else 0.0

    idx_peak = int(np.argmax(pred_vals))
    idx_low = int(np.argmin(pred_vals))
    peak_day = HARI_ID[fut_dates[idx_peak].dayofweek]
    low_day = HARI_ID[fut_dates[idx_low].dayofweek]
    max_ci_hi = float(np.max(ci_hi))
    max_ci_day = HARI_ID[fut_dates[int(np.argmax(ci_hi))].dayofweek]

    # 4 Kartu KPI dengan Sparkline
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_metric(
            f"Proyeksi Total ({horizon} Hr)",
            f"{fmt_id(tot_pred, 1)} resi",
            f"Rata-rata {fmt_id(avg_pred, 1)}/hr",
            delta_color="off",
            chart_data=np.round(pred_vals, 1),
            chart_type="bar",
            help_text=f"Total proyeksi volume resi selama {horizon} hari ({fut_start} – {fut_end}).",
        )
    with k2:
        render_kpi_metric(
            "Puncak / Terendah Harian",
            f"{fmt_id(float(pred_vals[idx_peak]), 1)} resi",
            f"{peak_day} · Min {low_day} {fmt_id(float(pred_vals[idx_low]), 1)}",
            delta_color="off",
            chart_data=np.round(pred_vals, 1),
            chart_type="area",
            help_text="Hari dengan beban loket tertinggi dan terendah pada horizon ramalan.",
        )
    with k3:
        render_kpi_metric(
            f"Batas Atas CI {ci_level}",
            f"{fmt_id(max_ci_hi, 1)} resi",
            f"Patokan siaga ({max_ci_day})",
            delta_color="off",
            chart_data=np.round(ci_hi, 1),
            chart_type="area",
            help_text=f"Batas atas interval kepercayaan {ci_level} sebagai patokan kapasitas siaga stok kemasan.",
        )
    with k4:
        render_kpi_metric(
            "3-Fold CV WAPE",
            f"{fmt_id(wape_model, 2)}%",
            f"{wape_diff:+.2f} pp vs Naive",
            delta_color="inverse",
            chart_data=cv_res["oos_preds"][model_name],
            chart_type="area",
            help_text=f"Validasi out-of-sample 21 hari uji dibanding Seasonal Naive Lag 7 ({fmt_id(wape_naive, 2)}%).",
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Baris 2: Fan Chart (3 kolom) + Ringkasan Peramalan (2 kolom)
    col_fan, col_brief = st.columns([3, 2])
    with col_fan:
        with st.container(border=True):
            st.markdown('<div class="card-title">Aktual 92 Hari, Validasi OOS 21 Hari, dan Ramalan</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="card-sub">{model_name} · Interval kepercayaan {ci_level} dan rentang 50% ({fut_start} – {fut_end})</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_forecast_fan_chart(df, y_active, fit_res, cv_res, model_name, ci_level),
                use_container_width=True,
                key="chart_main_forecast",
            )

    with col_brief:
        with st.container(border=True):
            st.markdown('<div class="card-title">Ringkasan Peramalan</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-sub">Intisari keluaran model SARIMA murni sesuai horizon aktif</div>',
                unsafe_allow_html=True,
            )

            brief_items = [
                (
                    "Proyeksi",
                    f"Total volume **{horizon} hari** ({fut_start} – {fut_end}) diproyeksikan "
                    f"**{fmt_id(tot_pred, 1)} resi** (~{fmt_id(avg_pred, 1)} resi/hari, "
                    f"{delta_avg_pct:+.1f}% vs rata-rata historis {fmt_id(hist_avg, 2)}/hari).",
                ),
                (
                    "Pola Mingguan",
                    f"Beban loket tertinggi jatuh pada **{peak_day} ({fmt_id(float(pred_vals[idx_peak]), 1)} resi)** "
                    f"dan merosot tajam pada **{low_day} ({fmt_id(float(pred_vals[idx_low]), 1)} resi)**.",
                ),
                (
                    "Validasi CV",
                    f"Pada 3-fold rolling CV (21 hari uji: 10–30 Sep), **{model_name}** mencatat "
                    f"WAPE **{fmt_id(wape_model, 2)}%** (MAE {fmt_id(float(cv_lookup.loc[model_name, 'CV MAE']), 2)}, "
                    f"RMSE {fmt_id(float(cv_lookup.loc[model_name, 'CV RMSE']), 2)}), "
                    f"unggul **{abs(wape_diff):.2f} pp** dibanding Seasonal Naive ({fmt_id(wape_naive, 2)}%).",
                ),
                (
                    "Kapasitas Siaga",
                    f"Batas atas CI {ci_level} mencapai **{fmt_id(max_ci_hi, 1)} resi** pada hari **{max_ci_day}**, "
                    f"dapat dijadikan acuan stok kemasan dan kesiapan loket saat lonjakan.",
                ),
            ]
            for tag, txt in brief_items:
                st.markdown(f'<div class="brief-tag">{tag}</div>', unsafe_allow_html=True)
                st.markdown(txt)

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    # Tabel Proyeksi Harian (Tabel 3.5)
    with st.container(border=True):
        th_l, th_r = st.columns([3.2, 1], vertical_alignment="center")
        with th_l:
            st.markdown('<div class="card-title">Tabel Proyeksi Volume Resi Harian</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-sub">Ramalan titik dan interval kepercayaan {ci_level} ({fut_start} – {fut_end})</div>', unsafe_allow_html=True)
        fc_tbl = pd.DataFrame(
            {
                "Tanggal": [d.strftime("%Y-%m-%d") for d in fut_dates],
                "Hari": [HARI_ID[d.dayofweek] for d in fut_dates],
                "Prediksi (Resi)": np.round(pred_vals, 1),
                f"Batas Bawah CI {ci_level}": np.round(ci_lo, 1),
                f"Batas Atas CI {ci_level}": np.round(ci_hi, 1),
            }
        )
        with th_r:
            st.download_button(
                "Unduh CSV",
                fc_tbl.to_csv(index=False).encode("utf-8"),
                file_name=f"proyeksi_sarima_{ekspedisi.lower().replace(' ', '_')}_{horizon}hari.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.dataframe(fc_tbl, use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 2: DESKRIPSI DATA, KONTRIBUSI 5 EKSPEDISI & POLA MUSIMAN (BAB 3.1)
# ==============================================================================
with tab_desc:
    mean_v = float(y_active.mean())
    med_v = float(y_active.median())
    sd_v = float(y_active.std(ddof=1))
    cv_pct = (sd_v / mean_v * 100.0) if mean_v > 0 else 0.0
    min_idx = int(y_active.idxmin())
    max_idx = int(y_active.idxmax())

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        render_kpi_metric(
            f"Total Resi ({n_days} Hr)",
            fmt_id(float(y_active.sum()), 0),
            "91 hari aktif · 1 tutup",
            delta_color="off",
            chart_data=y_active.tail(30),
            chart_type="bar",
        )
    with d2:
        render_kpi_metric(
            "Rata-rata / Median",
            f"{fmt_id(mean_v, 2)}/hr",
            f"Median {fmt_id(med_v, 2)}",
            delta_color="off",
            chart_data=y_active.tail(30),
            chart_type="area",
        )
    with d3:
        render_kpi_metric(
            "Simpangan Baku (SD)",
            fmt_id(sd_v, 2),
            f"CV {fmt_id(cv_pct, 2)}%",
            delta_color="off",
        )
    with d4:
        render_kpi_metric(
            "Minimum / Maksimum",
            f"{fmt_id(float(y_active.iloc[min_idx]), 0)} – {fmt_id(float(y_active.iloc[max_idx]), 0)}",
            f"Maks {tgl_short(df['tanggal'].iloc[max_idx])}",
            delta_color="off",
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Ringkasan Tren Bulanan & Tabel 3.1 Kontribusi 5 Mitra Ekspedisi
    m_l, m_r = st.columns([2.1, 2.9])
    with m_l:
        with st.container(border=True):
            st.markdown('<div class="card-title">Tren Bulanan (Q3 2026)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Agregasi total volume resi per bulan (Juli–September 2026)</div>', unsafe_allow_html=True)
            monthly = (
                df.assign(val=y_active, bulan_num=df["tanggal"].dt.month)
                .groupby(["bulan_num", "nama_bulan"], as_index=False)
                .agg(Hari=("val", "count"), Total_Resi=("val", "sum"), Rata_Hari=("val", "mean"))
                .sort_values("bulan_num")
            )
            monthly["MoM (%)"] = monthly["Total_Resi"].pct_change() * 100.0
            monthly_disp = pd.DataFrame(
                {
                    "Bulan": monthly["nama_bulan"],
                    "Hari": monthly["Hari"],
                    "Total Resi": monthly["Total_Resi"].round(0).astype(int),
                    "Rata-rata/Hari": monthly["Rata_Hari"].round(2),
                    "MoM (%)": monthly["MoM (%)"].map(lambda v: "-" if pd.isna(v) else f"{v:+.2f}%"),
                }
            )
            st.dataframe(monthly_disp, use_container_width=True, hide_index=True)

    with m_r:
        with st.container(border=True):
            st.markdown('<div class="card-title">Kontribusi Volume Resi 5 Mitra Ekspedisi</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="card-sub">Periode {periode_str} · Konsentrasi {fmt_id(top2_share, 2)}% pada WAHANA dan Lion</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(eksp_summary, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    # Gambar 3.1: (a) Kontribusi 5 Ekspedisi, (b) Boxplot Senin–Minggu, (c) Komponen Musiman s=7
    g1, g2, g3 = st.columns(3)
    with g1:
        with st.container(border=True):
            st.markdown('<div class="card-title">(a) Kontribusi 5 Ekspedisi</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Total volume resi Q3 2026</div>', unsafe_allow_html=True)
            eksp_plot = eksp_summary.iloc[::-1]
            fig_ek = go.Figure(
                go.Bar(
                    x=eksp_plot["Total Resi"],
                    y=eksp_plot["Mitra Ekspedisi"],
                    orientation="h",
                    marker_color=[PRIMARY if m in ("WAHANA", "Lion") else TEAL for m in eksp_plot["Mitra Ekspedisi"]],
                    text=[f"{fmt_id(v, 0)} ({fmt_id(p, 1)}%)" for v, p in zip(eksp_plot["Total Resi"], eksp_plot["Pangsa (%)"])],
                    textposition="outside",
                    textfont=dict(size=10, color=INK),
                )
            )
            apply_editorial_layout(fig_ek, height=295, x_title="Total Resi")
            fig_ek.update_xaxes(range=[0, float(eksp_summary["Total Resi"].max()) * 1.38])
            fig_ek.update_layout(showlegend=False, hovermode="y")
            st.plotly_chart(fig_ek, use_container_width=True, key="chart_g31_a")

    with g2:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">(b) Distribusi Senin–Minggu</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-sub">Volume resi harian ({ekspedisi})</div>', unsafe_allow_html=True)
            fig_box = go.Figure()
            day_means = []
            for day in HARI_SHORT:
                vals = y_active[df["hari_singkat"] == day]
                day_means.append(float(vals.mean()))
                fig_box.add_trace(
                    go.Box(
                        y=vals,
                        name=day,
                        marker_color=PRIMARY if day == "Min" else TEAL,
                        line=dict(color=INK, width=1.2),
                        showlegend=False,
                    )
                )
            fig_box.add_trace(
                go.Scatter(
                    x=HARI_SHORT,
                    y=day_means,
                    mode="lines+markers",
                    name="Rata-rata",
                    line=dict(color=PRIMARY, width=1.8),
                    marker=dict(size=5.5, color=PRIMARY),
                )
            )
            apply_editorial_layout(fig_box, height=295, y_title="Resi / Hari")
            st.plotly_chart(fig_box, use_container_width=True, key="chart_g31_b")

    with g3:
        with st.container(border=True):
            st.markdown('<div class="card-title">(c) Komponen Musiman (s = 7)</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-sub">Efek musiman aditif ({ekspedisi})</div>', unsafe_allow_html=True)
            decomp = seasonal_decompose(y_active, model="additive", period=7)
            s_df = pd.DataFrame({"hari": df["hari_singkat"], "seasonal": decomp.seasonal.values})
            s_by_day = [float(s_df.loc[s_df["hari"] == d, "seasonal"].mean()) for d in HARI_SHORT]
            fig_seas = go.Figure(
                go.Bar(
                    x=HARI_SHORT,
                    y=s_by_day,
                    marker_color=[PRIMARY if v < 0 else TEAL for v in s_by_day],
                    text=[f"{v:+.1f}" for v in s_by_day],
                    textposition="outside",
                    textfont=dict(size=10, color=INK),
                    showlegend=False,
                )
            )
            fig_seas.add_hline(y=0, line_color=INK, line_width=1.0)
            apply_editorial_layout(fig_seas, height=295, y_title="Efek Musiman (Resi)")
            y_pad = max(abs(min(s_by_day)), abs(max(s_by_day)), 5.0) * 1.25
            fig_seas.update_yaxes(range=[min(s_by_day) * 1.25 if min(s_by_day) < 0 else -5, max(s_by_day) * 1.35 + 4])
            st.plotly_chart(fig_seas, use_container_width=True, key="chart_g31_c")


# ==============================================================================
# TAB 3: UJI STASIONERITAS, SELEKSI MODEL, DIAGNOSTIK & 3-FOLD CV (BAB 3.2–3.3)
# ==============================================================================
with tab_diag:
    y_diff7 = y_active.diff(7).dropna()

    adf_lvl = adfuller(y_active)
    kpss_lvl = kpss(y_active, regression="c", nlags="auto")
    adf_d7 = adfuller(y_diff7)
    kpss_d7 = kpss(y_diff7, regression="c", nlags="auto")

    # Tabel 3.2: Uji Stasioneritas ADF & KPSS
    st.markdown('<div class="card-title">Uji Stasioneritas ADF dan KPSS (Tabel 3.2)</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="card-sub">Evaluasi seri level (n = {len(y_active)}) dan pembedaan musiman lag 7 (n = {len(y_diff7)}) pada {ekspedisi}</div>', unsafe_allow_html=True)

    a1, a2 = st.columns(2)
    with a1:
        ok_lvl = adf_lvl[1] < 0.05 and kpss_lvl[1] >= 0.05
        st.markdown(
            cairn_card_html(
                f"Seri Level (n = {len(y_active)})",
                f"ADF {fmt_id(adf_lvl[0], 4)} · KPSS {fmt_id(kpss_lvl[0], 4)}",
                "Stasioner Non-Musiman (d = 0)" if ok_lvl else "Perlu Differencing",
                bg=GREEN_BG if ok_lvl else AMBER_BG,
                txt=GREEN_TXT if ok_lvl else AMBER_TXT,
                caption=f"p-val ADF = {fmt_id(adf_lvl[1], 4)} · p-val KPSS = {fmt_id(kpss_lvl[1], 4)}. Lonjakan ACF tetap muncul di kelipatan lag 7.",
            ),
            unsafe_allow_html=True,
        )
    with a2:
        ok_d7 = adf_d7[1] < 0.05 and kpss_d7[1] >= 0.05
        p_adf7_str = "< 0,0001" if adf_d7[1] < 0.0001 else fmt_id(adf_d7[1], 4)
        st.markdown(
            cairn_card_html(
                f"Diff Musiman Lag 7 (D = 1, s = 7, n = {len(y_diff7)})",
                f"ADF {fmt_id(adf_d7[0], 4)} · KPSS {fmt_id(kpss_d7[0], 4)}",
                "Sangat Stasioner (D = 1, s = 7)" if ok_d7 else "Perlu Pemeriksaan",
                bg=GREEN_BG if ok_d7 else AMBER_BG,
                txt=GREEN_TXT if ok_d7 else AMBER_TXT,
                caption=f"p-val ADF {p_adf7_str} · p-val KPSS = {fmt_id(kpss_d7[1], 4)}. Struktur SMA(1) teridentifikasi di lag 7.",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Gambar 3.2: Korelogram ACF & PACF (Level & Diff Musiman Lag 7)
    ac1, ac2 = st.columns(2)
    with ac1:
        with st.container(border=True):
            st.markdown('<div class="card-title">(a) ACF Level (Lag 1–21)</div>', unsafe_allow_html=True)
            st.plotly_chart(build_correlogram_fig(y_active, nlags=21, kind="acf", title_y="ACF"), use_container_width=True, key="chart_acf_lvl")
    with ac2:
        with st.container(border=True):
            st.markdown('<div class="card-title">(b) PACF Level (Lag 1–21)</div>', unsafe_allow_html=True)
            st.plotly_chart(build_correlogram_fig(y_active, nlags=21, kind="pacf", title_y="PACF"), use_container_width=True, key="chart_pacf_lvl")

    ac3, ac4 = st.columns(2)
    with ac3:
        with st.container(border=True):
            st.markdown('<div class="card-title">(c) ACF Diff Musiman Lag 7 (Lag 1–14)</div>', unsafe_allow_html=True)
            st.plotly_chart(build_correlogram_fig(y_diff7, nlags=14, kind="acf", title_y="ACF"), use_container_width=True, key="chart_acf_d7")
    with ac4:
        with st.container(border=True):
            st.markdown('<div class="card-title">(d) PACF Diff Musiman Lag 7 (Lag 1–14)</div>', unsafe_allow_html=True)
            st.plotly_chart(build_correlogram_fig(y_diff7, nlags=14, kind="pacf", title_y="PACF"), use_container_width=True, key="chart_pacf_d7")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Tabel 3.3: Kandidat Grid Search & Coeftest Model Aktif
    cand_df = build_candidate_table(y_tuple, dates_iso)
    t_l, t_r = st.columns([3.1, 1.9])
    with t_l:
        with st.container(border=True):
            st.markdown('<div class="card-title">Kandidat Teratas Grid Search SARIMA Murni (Tabel 3.3)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Diurutkan berdasarkan AIC terendah (tanpa variabel eksogen)</div>', unsafe_allow_html=True)

            def hl_model(row):
                if row["Model"] == model_name:
                    return [f"background-color: {ORANGE_BG}; font-weight: 600; color: {INK};"] * len(row)
                return [""] * len(row)

            st.dataframe(
                cand_df.style.apply(hl_model, axis=1).format(
                    {
                        "AIC": lambda v: fmt_id(v, 2),
                        "BIC": lambda v: fmt_id(v, 2),
                        "p-val LB(7)": lambda v: fmt_id(v, 4),
                        "p-val LB(14)": lambda v: fmt_id(v, 4),
                        "CV WAPE (%)": lambda v: fmt_id(v, 2),
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    with t_r:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">Estimasi Parameter ({model_name})</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-sub">AIC {fmt_id(fit_res["aic"], 2)} · BIC {fmt_id(fit_res["bic"], 2)}</div>', unsafe_allow_html=True)
            st.dataframe(
                fit_res["coef_df"].style.format(
                    {
                        "Koefisien": lambda v: fmt_id(v, 4),
                        "Std. Error": lambda v: fmt_id(v, 4),
                        "z-stat": lambda v: fmt_id(v, 3),
                        "p-value": lambda v: "< 0,0001" if v < 0.0001 else fmt_id(v, 4),
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Tabel 3.4: Uji Diagnostik Residual (n = 85 pasca-burn-in)
    dg = fit_res["diag"]
    diag_tbl = pd.DataFrame(
        [
            {
                "Evaluasi": "White Noise",
                "Pengujian": "Ljung-Box Lag 7 / Lag 14",
                "Statistik": f"{fmt_id(dg['lb7_stat'], 2)} / {fmt_id(dg['lb14_stat'], 2)}",
                "p-value": f"{fmt_id(dg['lb7_p'], 4)} / {fmt_id(dg['lb14_p'], 4)}",
                "Keputusan": "Lulus White Noise" if (dg["lb7_p"] > 0.05 and dg["lb14_p"] > 0.05) else "Ada Autokorelasi",
            },
            {
                "Evaluasi": "Homoskedastis",
                "Pengujian": "Engle ARCH-LM Lag 1 / Lag 7",
                "Statistik": f"{fmt_id(dg['arch1_stat'], 2)} / {fmt_id(dg['arch7_stat'], 2)}",
                "p-value": f"{fmt_id(dg['arch1_p'], 4)} / {fmt_id(dg['arch7_p'], 4)}",
                "Keputusan": "Bebas ARCH (Tanpa GARCH)" if (dg["arch1_p"] > 0.05 and dg["arch7_p"] > 0.05) else "Efek ARCH Terdeteksi",
            },
            {
                "Evaluasi": "Homoskedastis",
                "Pengujian": "McLeod-Li Lag 7 / Lag 14",
                "Statistik": f"{fmt_id(dg['ml7_stat'], 2)} / {fmt_id(dg['ml14_stat'], 2)}",
                "p-value": f"{fmt_id(dg['ml7_p'], 4)} / {fmt_id(dg['ml14_p'], 4)}",
                "Keputusan": "Varians Stabil" if (dg["ml7_p"] > 0.05 and dg["ml14_p"] > 0.05) else "Varians Tidak Stabil",
            },
            {
                "Evaluasi": "Normalitas",
                "Pengujian": f"Jarque-Bera (Skew {fmt_id(dg['skew'], 2)}; Kurt {fmt_id(dg['kurt'], 2)})",
                "Statistik": fmt_id(dg["jb_stat"], 2),
                "p-value": fmt_id(dg["jb_p"], 4),
                "Keputusan": "Normal" if dg["jb_p"] > 0.05 else "Ekor Kanan (QMLE Konsisten)",
            },
        ]
    )

    dg_l, dg_r = st.columns([2.9, 2.1])
    with dg_l:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">Uji Diagnostik Residual (n = {len(fit_res["resid"])}, Tabel 3.4)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Residual pasca-burn-in 7 hari awal</div>', unsafe_allow_html=True)
            st.dataframe(diag_tbl, use_container_width=True, hide_index=True)

    with dg_r:
        with st.container(border=True):
            st.markdown('<div class="card-title">Validasi 3-Fold Rolling CV (21 Hari Uji)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Periode uji out-of-sample: 10–30 September 2026</div>', unsafe_allow_html=True)
            st.dataframe(
                cv_res["cv_table"].style.format(
                    {
                        "CV WAPE (%)": lambda v: f"{fmt_id(v, 2)}%",
                        "CV MAE": lambda v: fmt_id(v, 2),
                        "CV RMSE": lambda v: fmt_id(v, 2),
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    # Gambar 3.3(a) & 3.3(b): Plot Residual & ACF Residual
    rs1, rs2 = st.columns(2)
    with rs1:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">Residual {model_name} (n = {len(fit_res["resid"])})</div>', unsafe_allow_html=True)
            fig_res = go.Figure(
                go.Scatter(
                    x=fit_res["resid_dates"],
                    y=fit_res["resid"],
                    mode="lines+markers",
                    line=dict(color=INK, width=1.5),
                    marker=dict(size=4, color=PRIMARY),
                    showlegend=False,
                )
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color=MUTED, line_width=1.2)
            apply_editorial_layout(fig_res, height=245, y_title="Residual (Resi)")
            st.plotly_chart(fig_res, use_container_width=True, key="chart_resid_series")

    with rs2:
        with st.container(border=True):
            st.markdown(
                f'<div class="card-title">ACF Residual (LB p = {fmt_id(dg["lb7_p"], 3)}; ARCH p = {fmt_id(dg["arch7_p"], 3)})</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_correlogram_fig(fit_res["resid"], nlags=14, kind="acf", title_y="ACF Residual"), use_container_width=True, key="chart_resid_acf")


# ==============================================================================
# TAB 4: REKOMENDASI OPERASIONAL (BAB 4.2 — PERSIS 3 REKOMENDASI LAPORAN)
# ==============================================================================
with tab_rek:
    # Hitung angka acuan global dari model final SARIMA(0,0,0)(0,1,1)7 pada total_resi (14 hari)
    fit_final_14 = fit_sarima_and_forecast(y_total_tuple, dates_iso, (0, 0, 0), (0, 1, 1, 7), horizon=14, alpha=0.05)
    cv_final_all = run_3fold_rolling_cv(y_total_tuple, dates_iso, test_len=7, n_folds=3)["cv_table"].set_index("Model")
    wape_final = float(cv_final_all.loc["SARIMA(0,0,0)(0,1,1)7", "CV WAPE (%)"])
    wape_naive_all = float(cv_final_all.loc["Seasonal Naive (Lag 7)", "CV WAPE (%)"])

    f14_dates = fit_final_14["future_dates"]
    f14_mean = fit_final_14["mean"]
    f14_hi = fit_final_14["ci_high"]

    sel_jum_mask = [d.dayofweek in (1, 2, 3, 4) for d in f14_dates]
    sel_jum_min = float(np.min(f14_mean[sel_jum_mask]))
    sel_jum_max = float(np.max(f14_mean[sel_jum_mask]))
    min_mask = [d.dayofweek == 6 for d in f14_dates]
    minggu_pred = float(np.mean(f14_mean[min_mask]))
    jum_mask = [d.dayofweek == 4 for d in f14_dates]
    jumat_ci_hi = float(np.max(f14_hi[jum_mask]))

    wahana_row = eksp_summary.loc[eksp_summary["Mitra Ekspedisi"] == "WAHANA"].iloc[0]
    lion_row = eksp_summary.loc[eksp_summary["Mitra Ekspedisi"] == "Lion"].iloc[0]

    st.markdown('<div class="card-title" style="font-size:1.15rem;">Rekomendasi Operasional (Bab 4.2)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="card-sub">Tiga langkah operasional berbasis temuan SARIMA(0,0,0)(0,1,1)7 pada Agen Pengiriman Multi-Ekspedisi Solo</div>',
        unsafe_allow_html=True,
    )

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(
            f'<div class="cairn-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
            f'    <span style="font-family:JetBrains Mono,monospace;font-size:0.78rem;color:{MUTED};">01</span>'
            f'    <span class="pill" style="background:{ORANGE_BG};color:{ORANGE_TXT};">Siklus 7 Hari</span>'
            f'  </div>'
            f'  <div class="cairn-label">Penjadwalan Shift Berbasis Siklus 7 Hari</div>'
            f'  <div class="cairn-value">{fmt_id(sel_jum_min, 1)}–{fmt_id(sel_jum_max, 1)} resi/hr</div>'
            f'  <div class="cairn-caption">• Beban tinggi Selasa–Jumat (puncak Jumat {fmt_id(sel_jum_max, 1)} resi)<br>'
            f'  • Beban Minggu merosot ke ~{fmt_id(minggu_pred, 1)} resi/hari</div>'
            f'  <div class="action-note" style="background:{ORANGE_BG};color:{ORANGE_TXT};">'
            f'    Terapkan kapasitas penuh petugas loket pada Selasa–Jumat dan pangkas menjadi satu petugas jaga pada Minggu.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            f'<div class="cairn-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
            f'    <span style="font-family:JetBrains Mono,monospace;font-size:0.78rem;color:{MUTED};">02</span>'
            f'    <span class="pill" style="background:{TEAL_BG};color:{TEAL_TXT};">Jalur Sortir</span>'
            f'  </div>'
            f'  <div class="cairn-label">Pemisahan Jalur Sortir WAHANA dan Lion</div>'
            f'  <div class="cairn-value">{fmt_id(top2_share, 2)}% beban</div>'
            f'  <div class="cairn-caption">• WAHANA: {fmt_id(int(wahana_row["Total Resi"]), 0)} resi ({fmt_id(float(wahana_row["Pangsa (%)"]), 2)}%)<br>'
            f'  • Lion: {fmt_id(int(lion_row["Total Resi"]), 0)} resi ({fmt_id(float(lion_row["Pangsa (%)"]), 2)}%)</div>'
            f'  <div class="action-note" style="background:{TEAL_BG};color:{TEAL_TXT};">'
            f'    Sediakan cetak resi massal (batch printing) dan rak sortir terpisah bagi WAHANA dan Lion agar antrean tidak menghambat JNE, JNT, dan TIKI.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r3:
        st.markdown(
            f'<div class="cairn-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
            f'    <span style="font-family:JetBrains Mono,monospace;font-size:0.78rem;color:{MUTED};">03</span>'
            f'    <span class="pill" style="background:{AMBER_BG};color:{AMBER_TXT};">Kapasitas Siaga</span>'
            f'  </div>'
            f'  <div class="cairn-label">Kapasitas Siaga dan Kalibrasi Bulanan</div>'
            f'  <div class="cairn-value">~{fmt_id(jumat_ci_hi, 1)} resi</div>'
            f'  <div class="cairn-caption">• Batas atas CI 95% tertinggi pada hari Jumat<br>'
            f'  • Evaluasi ulang parameter musiman setiap akhir bulan</div>'
            f'  <div class="action-note" style="background:{AMBER_BG};color:{AMBER_TXT};">'
            f'    Gunakan batas atas CI 95% (~{fmt_id(jumat_ci_hi, 1)} resi pada Jumat) sebagai patokan stok kemasan serta kalibrasi ulang SARIMA setiap akhir bulan.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="info-banner" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.6rem;margin-top:0.9rem;">'
        f'  <strong>Ringkasan Model Final (1–14 Oktober 2026)</strong>'
        f'  <div style="display:flex;flex-wrap:wrap;gap:0.45rem;">'
        f'    <span class="pill" style="background:{ORANGE_BG};color:{ORANGE_TXT};">Proyeksi 14 Hr: {fmt_id(float(f14_mean.sum()), 1)} resi</span>'
        f'    <span class="pill" style="background:{TEAL_BG};color:{TEAL_TXT};">CV WAPE: {fmt_id(wape_final, 2)}% (vs Naive {fmt_id(wape_naive_all, 2)}%)</span>'
        f'    <span class="pill" style="background:{NEUTRAL_BG};color:{NEUTRAL_TXT};">SARIMA(0,0,0)(0,1,1)7 · AIC {fmt_id(fit_final_14["aic"], 2)}</span>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )
