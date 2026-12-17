"""Delivo Forecast Lab — Dashboard Analisis & Peramalan Multi-Kurir Solo.

Diadaptasi dari `adw_app.py` (ADW_APP_DASHBOARD) dengan arsitektur, tema editorial
hangat, dan pola interaksi ala template Streamlit Forecasting Demo (Cairn Lab):
- Sidebar Tuas Skenario (Scenario Levers) dengan Reset & Simpan Skenario
- Navigasi atas 4 halaman: Peramalan, Deskripsi & Kurir, Uji Model & CV, Skenario & Rekomendasi
- Kartu KPI dengan sparkline & delta terhadap rencana dasar (baseline SARIMAX)
- Fan chart probabilistik (interval 50% & 80% + garis kapasitas harian) & Ringkasan Peramalan
- Distribusi proyeksi omzet (Monte Carlo berbasis SE SARIMAX) & Tornado sensitivitas tuas
- Pengujian statistik penuh: ADF, seleksi kandidat SARIMA (MoS1–MoS6), diagnostik residual
  (Shapiro-Wilk, Ljung-Box, ARCH-LM), 3-fold Rolling CV, Welch t-test, dan rekomendasi Delivo.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

# ── Konfigurasi Halaman ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Delivo Forecast Lab — Peramalan Multi-Kurir Solo",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Palet Editorial Hangat (Cairn Lab Forecasting Template) ────────────────────
PRIMARY = "#C2410C"       # Terracotta utama (garis prediksi & aksen aktif)
PRIMARY_DARK = "#9A3412"
TEAL = "#008A7B"          # Hijau-teal (garis kapasitas / target)
INDIGO = "#5B5BD6"
AMBER = "#B7791F"
BERRY = "#BE185D"
BLUE = "#0369A1"

INK = "#1F1A14"           # Teks utama & garis aktual historis
MUTED = "#7A7268"         # Teks sekunder & garis baseline
BG_MAIN = "#FBF9F4"       # Kertas hangat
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

CATEGORICAL_COLORS = [PRIMARY, TEAL, INDIGO, AMBER, BERRY, BLUE]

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

    /* Sidebar hangat ala Cairn Lab */
    section[data-testid="stSidebar"] {{
        background-color: {BG_SIDEBAR};
        border-right: 1px solid {BORDER_SIDEBAR};
    }}
    section[data-testid="stSidebar"] .stSlider label p,
    section[data-testid="stSidebar"] .stMarkdown p {{
        color: {INK};
    }}

    /* Header transparan & padding utama */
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

    /* Tipografi Serif Editorial untuk Judul */
    h1, h2, .editorial-title {{
        font-family: 'Fraunces', Georgia, serif !important;
        color: {INK} !important;
        letter-spacing: -0.02em;
    }}
    .editorial-title {{
        font-size: 2.15rem;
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

    /* Navigasi Tab Atas -> Pill lembut ala Cairn Lab */
    div[data-baseweb="tab-list"] {{
        gap: 0.35rem;
        border-bottom: 1px solid {BORDER};
        padding-bottom: 0.5rem;
        margin-bottom: 0.8rem;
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
        transition: all 0.15s ease;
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
    div.stButton > button[kind="primary"] {{
        background-color: {PRIMARY} !important;
        border-color: {PRIMARY} !important;
        color: #FFFFFF !important;
    }}
    div.stButton > button[kind="primary"]:hover {{
        background-color: {PRIMARY_DARK} !important;
        border-color: {PRIMARY_DARK} !important;
        color: #FFFFFF !important;
    }}

    /* Kartu Kontainer Streamlit */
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

    /* Slider accent warna Terracotta */
    div[data-testid="stSlider"] div[role="slider"] {{
        background-color: {PRIMARY} !important;
        border-color: {PRIMARY} !important;
    }}

    /* Brand Wordmark Sidebar */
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
        font-size: 1.1rem;
        font-weight: 700;
        flex-shrink: 0;
    }}
    .brand-name {{
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: {INK};
        line-height: 1.05;
    }}
    .brand-lab {{
        font-family: 'Instrument Sans', sans-serif;
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        color: {MUTED};
        margin-left: 0.25rem;
        text-transform: uppercase;
    }}
    .brand-sub {{
        font-size: 0.72rem;
        color: {MUTED};
        margin-top: 0.1rem;
    }}

    /* Kartu Kustom (Brief, Diagnostik, Rekomendasi) */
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
        font-size: 1.65rem;
        font-weight: 600;
        color: {INK};
        line-height: 1.18;
        margin-bottom: 0.45rem;
    }}
    .cairn-caption {{
        font-size: 0.8rem;
        color: {MUTED};
        line-height: 1.45;
    }}
    .pill {{
        display: inline-block;
        padding: 0.18rem 0.62rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
    }}
    .brief-item {{
        display: flex;
        gap: 0.65rem;
        align-items: flex-start;
        padding: 0.48rem 0;
        border-bottom: 1px solid {GRID_COLOR};
        font-size: 0.88rem;
        line-height: 1.48;
        color: {INK};
    }}
    .brief-item:last-child {{
        border-bottom: none;
    }}
    .brief-dot {{
        color: {PRIMARY};
        font-size: 1rem;
        line-height: 1.35;
        flex-shrink: 0;
    }}
    .info-banner {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-left: 4px solid {PRIMARY};
        border-radius: 12px;
        padding: 0.8rem 1.1rem;
        font-size: 0.88rem;
        color: {INK};
        margin-top: 0.65rem;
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
    .chart-meta {{
        font-size: 0.78rem;
        color: {MUTED};
        margin: -0.15rem 0 0.35rem 0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Konstanta Domain Delivo Solo ───────────────────────────────────────────────
HARI_ID = {
    0: "Senin", 1: "Selasa", 2: "Rabu", 3: "Kamis",
    4: "Jumat", 5: "Sabtu", 6: "Minggu",
}
HARI_SHORT = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
BULAN_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
    7: "Jul", 8: "Agt", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}
KURIR_LIST = ["Lion", "WAHANA", "JNE", "JNT", "TIKI"]
KURIR_OPTIONS = ["Semua Kurir"] + KURIR_LIST
PAYDAY_DAYS = {25, 26, 27, 28, 29, 30, 31, 1, 2}

UNCERTAINTY_SCALE = {"Rendah": 0.75, "Normal": 1.0, "Tinggi": 1.35}
SIMULATION_COUNTS = {"1k": 1000, "2.5k": 2500, "5k": 5000}

# Elastisitas tarif terhadap volume resi per segmen kurir (untuk simulasi what-if)
COURIER_ELASTICITY = {
    "Semua Kurir": -0.65,
    "Lion": -0.55,
    "WAHANA": -0.85,
    "JNE": -0.60,
    "JNT": -0.75,
    "TIKI": -0.60,
}

# Cek fitur Streamlit yang tersedia (kompatibel lintas versi)
_METRIC_PARAMS = set(inspect.signature(st.metric).parameters.keys())
HAS_METRIC_SPARKLINE = "chart_data" in _METRIC_PARAMS
HAS_METRIC_BORDER = "border" in _METRIC_PARAMS
HAS_METRIC_DELTA_DESC = "delta_description" in _METRIC_PARAMS
HAS_DIALOG = hasattr(st, "dialog")


# ── Struktur Data Skenario (Levers) ────────────────────────────────────────────
@dataclass(frozen=True)
class Levers:
    kurir: str = "Semua Kurir"
    horizon: int = 14
    tarif_pct: int = 0            # Penyesuaian tarif / nilai per resi (-20% s.d. +20%)
    promo_payday: int = 0         # Diskon promo masa payday Tgl 25–2 (0% s.d. 30%)
    akuisisi_pct: int = 0         # Dorongan pemasaran / akuisisi UMKM (-20% s.d. +40%)
    kapasitas_pct: int = 100      # Kapasitas operasional harian (% dari puncak normal)
    uncertainty: str = "Normal"
    simulations: int = 2500

    def describe(self) -> str:
        parts = []
        parts.append("Tarif normal" if self.tarif_pct == 0 else f"Tarif {self.tarif_pct:+d}%")
        if self.promo_payday > 0:
            parts.append(f"Promo Payday {self.promo_payday}%")
        if self.akuisisi_pct != 0:
            parts.append(f"Akuisisi {self.akuisisi_pct:+d}%")
        if self.kapasitas_pct != 100:
            parts.append(f"Kapasitas {self.kapasitas_pct}%")
        return " · ".join(parts)


def plan_levers(kurir: str, horizon: int, uncertainty: str, simulations: int) -> Levers:
    return Levers(
        kurir=kurir,
        horizon=horizon,
        tarif_pct=0,
        promo_payday=0,
        akuisisi_pct=0,
        kapasitas_pct=100,
        uncertainty=uncertainty,
        simulations=simulations,
    )


def init_lever_state() -> None:
    defaults = {
        "kurir": "Semua Kurir",
        "horizon": 14,
        "tarif_pct": 0,
        "promo_payday": 0,
        "akuisisi_pct": 0,
        "kapasitas_pct": 100,
        "uncertainty": "Normal",
        "sim_label": "2.5k",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_levers_callback() -> None:
    st.session_state["tarif_pct"] = 0
    st.session_state["promo_payday"] = 0
    st.session_state["akuisisi_pct"] = 0
    st.session_state["kapasitas_pct"] = 100


def apply_levers_callback(lv: Levers) -> None:
    st.session_state["kurir"] = lv.kurir
    st.session_state["horizon"] = lv.horizon
    st.session_state["tarif_pct"] = lv.tarif_pct
    st.session_state["promo_payday"] = lv.promo_payday
    st.session_state["akuisisi_pct"] = lv.akuisisi_pct
    st.session_state["kapasitas_pct"] = lv.kapasitas_pct


def current_levers() -> Levers:
    return Levers(
        kurir=st.session_state.get("kurir", "Semua Kurir"),
        horizon=int(st.session_state.get("horizon", 14)),
        tarif_pct=int(st.session_state.get("tarif_pct", 0)),
        promo_payday=int(st.session_state.get("promo_payday", 0)),
        akuisisi_pct=int(st.session_state.get("akuisisi_pct", 0)),
        kapasitas_pct=int(st.session_state.get("kapasitas_pct", 100)),
        uncertainty=st.session_state.get("uncertainty", "Normal"),
        simulations=SIMULATION_COUNTS[st.session_state.get("sim_label", "2.5k")],
    )


# ── Helper Format Indonesia ────────────────────────────────────────────────────
def fmt_id(value: float, decimals: int = 2) -> str:
    s = f"{value:,.{decimals}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_rp_jt(value: float, decimals: int = 2) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}Rp {fmt_id(abs(value), decimals)} Jt"


def fmt_signed_rp_jt(value: float, decimals: int = 2) -> str:
    prefix = "+" if value >= 0 else "-"
    return f"{prefix}Rp {fmt_id(abs(value), decimals)} Jt"


def pct_change(new: float, old: float) -> float:
    return ((new - old) / abs(old) * 100.0) if old else 0.0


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
    tickvals = [dt_series.iloc[i] for i in idxs]
    ticktext = [tgl_short(dt_series.iloc[i]) for i in idxs]
    return tickvals, ticktext


def segmented_or_radio(label: str, options: list[str], default: str, key: str, on_change=None) -> str:
    if hasattr(st, "segmented_control"):
        kwargs = {
            "label": label,
            "options": options,
            "default": default,
            "label_visibility": "collapsed",
            "key": key,
        }
        if on_change is not None:
            kwargs["on_change"] = on_change
        sel = st.segmented_control(**kwargs)
        return sel if sel in options else default
    idx = options.index(default) if default in options else 0
    return st.radio(
        label,
        options,
        index=idx,
        horizontal=True,
        label_visibility="collapsed",
        key=key,
        on_change=on_change,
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


# ── Load Dataset ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file_source) -> pd.DataFrame:
    df = pd.read_csv(file_source)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").reset_index(drop=True)
    if "is_holiday" not in df.columns:
        df["is_holiday"] = 0
    if "is_payday" not in df.columns:
        df["is_payday"] = df["tanggal"].dt.day.isin(PAYDAY_DAYS).astype(int)
    df["nama_hari_id"] = df["tanggal"].dt.dayofweek.map(HARI_ID)
    df["hari_singkat"] = df["tanggal"].dt.dayofweek.map(dict(enumerate(HARI_SHORT)))
    df["kategori_tgl"] = np.where(
        df["is_holiday"] == 1,
        "Libur Nasional",
        np.where(df["is_payday"] == 1, "Payday (Tgl 25–2)", "Normal (Tgl 3–24)"),
    )
    return df


# ── Pemodelan SARIMAX, Seleksi Model & Rolling CV (Di-cache) ───────────────────
@st.cache_data(show_spinner=False)
def fit_baseline_forecast(df: pd.DataFrame, kurir: str, horizon: int) -> dict:
    """Fit SARIMAX resi & SARIMA omzet untuk kurir tertentu dan hasilkan baseline + SE."""
    if kurir == "Semua Kurir":
        y_resi = df["total_resi"].astype(float)
        y_omz = df["omzet_juta"].astype(float)
    else:
        y_resi = df[f"resi_{kurir}"].astype(float)
        y_omz = df[f"omzet_{kurir}"].astype(float) / 1e6

    X_full = df[["is_holiday", "is_payday"]].astype(float)
    max_dt = df["tanggal"].max()
    future_dates = pd.date_range(start=max_dt + pd.Timedelta(days=1), periods=horizon, freq="D")
    is_payday_fut = future_dates.day.isin(PAYDAY_DAYS).astype(float)
    X_fut = pd.DataFrame({"is_holiday": np.zeros(horizon), "is_payday": is_payday_fut})

    m_resi = SARIMAX(y_resi, exog=X_full, order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    m_omz = SARIMAX(y_omz, order=(0, 0, 0), seasonal_order=(1, 1, 1, 7)).fit(disp=False)

    fc_r = m_resi.get_forecast(steps=horizon, exog=X_fut)
    fc_o = m_omz.get_forecast(steps=horizon)

    r_mean = np.maximum(0.0, fc_r.predicted_mean.to_numpy(dtype=float))
    r_se = np.maximum(0.5, fc_r.se_mean.to_numpy(dtype=float))
    r_ci95 = fc_r.conf_int(alpha=0.05)

    o_mean = np.maximum(0.0, fc_o.predicted_mean.to_numpy(dtype=float))
    o_se = np.maximum(0.02, fc_o.se_mean.to_numpy(dtype=float))
    o_ci95 = fc_o.conf_int(alpha=0.05)

    # Kapasitas operasional normal = persentil ke-85 hari kerja historis (senin–sabtu)
    kerja_mask = (df["nama_hari_id"] != "Minggu") & (df["is_holiday"] == 0)
    cap_base = float(np.percentile(y_resi[kerja_mask], 85)) if kerja_mask.any() else float(np.percentile(y_resi, 85))
    cap_base = max(cap_base, 10.0)

    # Rata-rata omzet per resi historis (Rp Juta per resi)
    avg_omz_per_resi = float(y_omz.sum() / y_resi.sum()) if y_resi.sum() > 0 else 0.045

    return {
        "future_dates": future_dates,
        "is_payday_fut": is_payday_fut,
        "r_mean": r_mean,
        "r_se": r_se,
        "r_ci95_low": np.maximum(0.0, r_ci95.iloc[:, 0].to_numpy(dtype=float)),
        "r_ci95_high": np.maximum(0.0, r_ci95.iloc[:, 1].to_numpy(dtype=float)),
        "o_mean": o_mean,
        "o_se": o_se,
        "o_ci95_low": np.maximum(0.0, o_ci95.iloc[:, 0].to_numpy(dtype=float)),
        "o_ci95_high": np.maximum(0.0, o_ci95.iloc[:, 1].to_numpy(dtype=float)),
        "cap_base": cap_base,
        "avg_omz_per_resi": avg_omz_per_resi,
        "p_hol": float(m_resi.params.get("is_holiday", 0.0)),
        "pv_hol": float(m_resi.pvalues.get("is_holiday", 1.0)),
        "p_pay": float(m_resi.params.get("is_payday", 0.0)),
        "pv_pay": float(m_resi.pvalues.get("is_payday", 1.0)),
    }


@st.cache_data(show_spinner=False)
def simulate_scenario(df: pd.DataFrame, lv: Levers) -> dict:
    """Monte Carlo what-if berbasis prediksi & SE SARIMAX dengan Common Random Numbers."""
    base = fit_baseline_forecast(df, lv.kurir, lv.horizon)
    horizon = lv.horizon
    n_sims = lv.simulations
    elast = COURIER_ELASTICITY.get(lv.kurir, -0.65)
    unc_mult = UNCERTAINTY_SCALE.get(lv.uncertainty, 1.0)

    # Efek tuas terhadap volume resi harian
    tarif_mult = 1.0 + lv.tarif_pct / 100.0
    vol_from_tarif = max(0.35, tarif_mult ** elast)
    vol_from_akuisisi = max(0.4, 1.0 + lv.akuisisi_pct / 100.0)

    # Promo Payday hanya bekerja pada tanggal Payday (Tgl 25–2)
    is_pay = base["is_payday_fut"]
    payday_vol_boost = 1.0 + is_pay * (lv.promo_payday / 100.0) * 1.45
    payday_price_net = 1.0 - is_pay * (lv.promo_payday / 100.0)

    adj_r_mean = base["r_mean"] * vol_from_tarif * vol_from_akuisisi * payday_vol_boost
    adj_o_mean = base["o_mean"] * vol_from_tarif * vol_from_akuisisi * payday_vol_boost * tarif_mult * payday_price_net

    cap_daily = base["cap_base"] * (lv.kapasitas_pct / 100.0)

    # Common Random Numbers per (kurir, horizon, uncertainty, simulations)
    seed = abs(hash((lv.kurir, horizon, lv.uncertainty, n_sims))) % (2**31 - 1)
    rng = np.random.default_rng(seed)

    # Gangguan terkolerasi ringan antar hari (AR(1) rho=0.25) agar lintasan realistis
    eps_r = rng.standard_normal((n_sims, horizon))
    eps_o = 0.72 * eps_r + np.sqrt(1.0 - 0.72**2) * rng.standard_normal((n_sims, horizon))

    sim_demand_resi = np.maximum(0.0, adj_r_mean[None, :] + eps_r * (base["r_se"] * unc_mult)[None, :])
    sim_served_resi = np.minimum(sim_demand_resi, cap_daily)
    overload_matrix = sim_demand_resi > cap_daily

    # Omzet terserap mengikuti rasio resi terlayani vs permintaan
    serve_ratio = np.where(sim_demand_resi > 1e-6, sim_served_resi / sim_demand_resi, 1.0)
    sim_raw_omz = np.maximum(0.0, adj_o_mean[None, :] + eps_o * (base["o_se"] * unc_mult)[None, :])
    sim_omz = sim_raw_omz * serve_ratio

    daily = pd.DataFrame(
        {
            "tanggal": base["future_dates"],
            "hari": [HARI_ID[d.dayofweek] for d in base["future_dates"]],
            "is_payday": is_pay.astype(int),
            "resi_p10": np.percentile(sim_served_resi, 10, axis=0),
            "resi_p25": np.percentile(sim_served_resi, 25, axis=0),
            "resi_p50": np.percentile(sim_served_resi, 50, axis=0),
            "resi_p75": np.percentile(sim_served_resi, 75, axis=0),
            "resi_p90": np.percentile(sim_served_resi, 90, axis=0),
            "resi_base": base["r_mean"],
            "omz_p10": np.percentile(sim_omz, 10, axis=0),
            "omz_p25": np.percentile(sim_omz, 25, axis=0),
            "omz_p50": np.percentile(sim_omz, 50, axis=0),
            "omz_p75": np.percentile(sim_omz, 75, axis=0),
            "omz_p90": np.percentile(sim_omz, 90, axis=0),
            "omz_base": base["o_mean"],
            "overload_prob": overload_matrix.mean(axis=0),
            "cap_daily": np.full(horizon, cap_daily),
        }
    )

    tot_resi_sims = sim_served_resi.sum(axis=1)
    tot_omz_sims = sim_omz.sum(axis=1)
    lost_resi_sims = np.maximum(0.0, sim_demand_resi - sim_served_resi).sum(axis=1)
    overload_any = float(overload_matrix.any(axis=1).mean())
    overload_days = [
        tgl_short(base["future_dates"][i])
        for i in range(horizon)
        if daily["overload_prob"].iloc[i] >= 0.35
    ]

    return {
        "daily": daily,
        "base": base,
        "cap_daily": cap_daily,
        "tot_resi_sims": tot_resi_sims,
        "tot_omz_sims": tot_omz_sims,
        "summary": {
            "resi_p50": float(np.median(tot_resi_sims)),
            "resi_p10": float(np.percentile(tot_resi_sims, 10)),
            "resi_p90": float(np.percentile(tot_resi_sims, 90)),
            "omz_p50": float(np.median(tot_omz_sims)),
            "omz_p10": float(np.percentile(tot_omz_sims, 10)),
            "omz_p90": float(np.percentile(tot_omz_sims, 90)),
            "overload_risk": overload_any,
            "lost_resi_p50": float(np.median(lost_resi_sims)),
            "overload_days": overload_days,
        },
    }


@st.cache_data(show_spinner=False)
def compute_sensitivity(df: pd.DataFrame, lv: Levers) -> pd.DataFrame:
    """Analisis sensitivitas tornado: perubahan median omzet saat tiap tuas digeser turun/naik."""
    curr_omz = simulate_scenario(df, lv)["summary"]["omz_p50"]
    probes = [
        ("Tarif / Nilai Resi", "tarif_pct", max(-20, lv.tarif_pct - 6), min(20, lv.tarif_pct + 6), lambda v: f"{v:+d}%"),
        ("Akuisisi UMKM", "akuisisi_pct", max(-20, lv.akuisisi_pct - 10), min(40, lv.akuisisi_pct + 10), lambda v: f"{v:+d}%"),
        ("Promo Payday", "promo_payday", max(0, lv.promo_payday - 10), min(30, lv.promo_payday + 10), lambda v: f"{v}%"),
        ("Kapasitas Harian", "kapasitas_pct", max(70, lv.kapasitas_pct - 15), min(150, lv.kapasitas_pct + 15), lambda v: f"{v}%"),
    ]
    rows = []
    for label, field, lo_val, hi_val, fmt_fn in probes:
        omz_lo = simulate_scenario(df, replace(lv, **{field: lo_val}))["summary"]["omz_p50"]
        omz_hi = simulate_scenario(df, replace(lv, **{field: hi_val}))["summary"]["omz_p50"]
        rows.append(
            {
                "lever": label,
                "low_delta": omz_lo - curr_omz,
                "high_delta": omz_hi - curr_omz,
                "low_label": fmt_fn(lo_val),
                "high_label": fmt_fn(hi_val),
                "span": abs(omz_hi - omz_lo),
            }
        )
    return pd.DataFrame(rows).sort_values("span", ascending=True).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def run_model_selection(y_train_values: tuple):
    y_train = pd.Series(y_train_values, dtype=float)
    candidates = [
        ("MoS1: SARIMA(0,0,0)(0,1,1)7", (0, 0, 0), (0, 1, 1, 7)),
        ("MoS2: SARIMA(0,0,0)(1,1,0)7", (0, 0, 0), (1, 1, 0, 7)),
        ("MoS3: SARIMA(0,0,0)(1,1,1)7", (0, 0, 0), (1, 1, 1, 7)),
        ("MoS4: SARIMA(1,0,0)(0,1,1)7", (1, 0, 0), (0, 1, 1, 7)),
        ("MoS5: SARIMA(0,0,1)(0,1,1)7", (0, 0, 1), (0, 1, 1, 7)),
        ("MoS6: SARIMA(0,1,1)(0,1,1)7", (0, 1, 1), (0, 1, 1, 7)),
    ]
    rows = []
    fitted_map = {}
    for name, order, sorder in candidates:
        res = SARIMAX(
            y_train,
            order=order,
            seasonal_order=sorder,
            enforce_stationarity=True,
            enforce_invertibility=True,
        ).fit(disp=False)
        sig_flags = []
        for param_name, pval in res.pvalues.items():
            if param_name == "sigma2":
                continue
            status = "sig." if pval < 0.05 else "tdk sig."
            sig_flags.append(f"{param_name} {status}")
        rows.append(
            {
                "Model": name,
                "AIC": round(float(res.aic), 2),
                "BIC": round(float(res.bic), 2),
                "Keterangan": ", ".join(sig_flags),
            }
        )
        fitted_map[name] = res
    table = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    best_name = table.loc[0, "Model"]
    return table, best_name, fitted_map[best_name]


@st.cache_data(show_spinner=False)
def run_rolling_cv(df_raw: pd.DataFrame, target_col: str = "total_resi", test_len: int = 7, n_folds: int = 3) -> pd.DataFrame:
    y = df_raw[target_col].astype(float).reset_index(drop=True)
    X = df_raw[["is_holiday", "is_payday"]].astype(float).reset_index(drop=True)
    total_n = len(y)
    results = {"SARIMA(0,0,0)(0,1,1)7": ([], []), "SARIMAX + is_holiday + is_payday": ([], [])}

    for k in range(n_folds, 0, -1):
        split_end = total_n - k * test_len
        y_tr, y_te = y.iloc[:split_end], y.iloc[split_end:split_end + test_len]
        X_tr, X_te = X.iloc[:split_end], X.iloc[split_end:split_end + test_len]

        m_base = SARIMAX(y_tr, order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        p_base = np.maximum(0, m_base.get_forecast(steps=test_len).predicted_mean.values)
        results["SARIMA(0,0,0)(0,1,1)7"][0].extend(y_te.values)
        results["SARIMA(0,0,0)(0,1,1)7"][1].extend(p_base)

        m_exog = SARIMAX(y_tr, exog=X_tr, order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        p_exog = np.maximum(0, m_exog.get_forecast(steps=test_len, exog=X_te).predicted_mean.values)
        results["SARIMAX + is_holiday + is_payday"][0].extend(y_te.values)
        results["SARIMAX + is_holiday + is_payday"][1].extend(p_exog)

    full_base = SARIMAX(y, order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    full_exog = SARIMAX(y, exog=X, order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    aics = {
        "SARIMA(0,0,0)(0,1,1)7": float(full_base.aic),
        "SARIMAX + is_holiday + is_payday": float(full_exog.aic),
    }

    summary = []
    for label, (actual, pred) in results.items():
        actual_arr = np.array(actual, dtype=float)
        pred_arr = np.array(pred, dtype=float)
        err = actual_arr - pred_arr
        mae = np.mean(np.abs(err))
        rmse = np.sqrt(np.mean(err ** 2))
        wape = (np.sum(np.abs(err)) / np.sum(actual_arr) * 100) if np.sum(actual_arr) > 0 else np.nan
        summary.append(
            {
                "Model": label,
                "AIC": round(aics[label], 2),
                "CV WAPE (%)": round(float(wape), 2),
                "CV MAE": round(float(mae), 2),
                "CV RMSE": round(float(rmse), 2),
            }
        )
    return pd.DataFrame(summary)


# ── Skenario Tersimpan (Per Kurir) ─────────────────────────────────────────────
def default_scenarios(lv: Levers) -> list[tuple[str, Levers]]:
    base = plan_levers(lv.kurir, lv.horizon, lv.uncertainty, lv.simulations)
    return [
        ("Rencana Dasar (SARIMAX)", base),
        ("Promo Payday UMKM", replace(base, promo_payday=15, akuisisi_pct=10, kapasitas_pct=110)),
        ("Tarif Premium & Efisiensi", replace(base, tarif_pct=8, akuisisi_pct=5, kapasitas_pct=100)),
    ]


def saved_scenarios_for(lv: Levers) -> list[tuple[str, Levers]]:
    store = st.session_state.setdefault("saved_scenarios", {})
    if lv.kurir not in store:
        store[lv.kurir] = default_scenarios(lv)
    return store[lv.kurir]


def open_save_dialog(df: pd.DataFrame, lv: Levers) -> None:
    if HAS_DIALOG:
        @st.dialog("Simpan Skenario")
        def _dlg():
            sim = simulate_scenario(df, lv)["summary"]
            st.caption(f"{lv.kurir} · {lv.describe()} · {lv.horizon} hari")
            st.markdown(
                f"Proyeksi median **{fmt_id(sim['resi_p50'], 0)} resi** dan omzet "
                f"**{fmt_rp_jt(sim['omz_p50'], 2)}**, risiko overload **{sim['overload_risk']:.0%}**."
            )
            with st.form("save_scen_form", border=False):
                nama = st.text_input("Nama skenario", placeholder="Contoh: Promo Gajian Oktober", max_chars=40)
                ok = st.form_submit_button("Simpan", type="primary")
            if ok and nama.strip():
                saved_scenarios_for(lv).append((nama.strip(), lv))
                st.toast(f"Skenario **{nama.strip()}** tersimpan.")
                st.rerun()
        _dlg()
    else:
        st.session_state["show_inline_save"] = True


# ── Builder Grafik Plotly (Estetika Cairn Lab) ─────────────────────────────────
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


def build_fan_chart(df: pd.DataFrame, sim: dict, lv: Levers, mode: str = "Resi") -> go.Figure:
    daily = sim["daily"]
    hist_window = df.tail(min(45, len(df))).reset_index(drop=True)
    max_dt = df["tanggal"].max()

    if mode == "Resi":
        hist_y = hist_window["total_resi"] if lv.kurir == "Semua Kurir" else hist_window[f"resi_{lv.kurir}"]
        p10, p25, p50, p75, p90 = daily["resi_p10"], daily["resi_p25"], daily["resi_p50"], daily["resi_p75"], daily["resi_p90"]
        base_line = daily["resi_base"]
        y_title = "Resi / Hari"
        cap_val = sim["cap_daily"]
        unit_fmt = lambda v: f"{fmt_id(v, 1)} resi"
    else:
        hist_y = hist_window["omzet_juta"] if lv.kurir == "Semua Kurir" else hist_window[f"omzet_{lv.kurir}"] / 1e6
        p10, p25, p50, p75, p90 = daily["omz_p10"], daily["omz_p25"], daily["omz_p50"], daily["omz_p75"], daily["omz_p90"]
        base_line = daily["omz_base"]
        y_title = "Omzet (Rp Juta)"
        cap_val = None
        unit_fmt = lambda v: fmt_rp_jt(v, 2)

    all_dates = pd.concat([hist_window["tanggal"], daily["tanggal"]], ignore_index=True)
    tv, tt = build_tick_subset(all_dates, max_ticks=10)

    fig = go.Figure()

    # Sorotan area Payday jika promo Payday aktif
    if lv.promo_payday > 0:
        pay_dates = daily.loc[daily["is_payday"] == 1, "tanggal"]
        if not pay_dates.empty:
            fig.add_vrect(
                x0=pay_dates.min() - pd.Timedelta(hours=10),
                x1=pay_dates.max() + pd.Timedelta(hours=10),
                fillcolor="rgba(194,65,12,0.06)",
                line_width=0,
                annotation_text=f"Promo Payday {lv.promo_payday}%",
                annotation_position="top left",
                annotation_font=dict(size=10, color=PRIMARY),
            )

    # Aktual historis (hitam tinta)
    fig.add_trace(
        go.Scatter(
            x=hist_window["tanggal"],
            y=hist_y,
            mode="lines",
            name="Aktual",
            line=dict(color=INK, width=2.1),
            hovertemplate="%{x|%d %b}: <b>" + ("%{y:,.0f} resi" if mode == "Resi" else "Rp %{y:,.2f} Jt") + "</b><extra>Aktual</extra>",
        )
    )

    # Pita 80% (P10–P90)
    fig.add_trace(
        go.Scatter(
            x=list(daily["tanggal"]) + list(daily["tanggal"][::-1]),
            y=list(p90) + list(p10[::-1]),
            fill="toself",
            fillcolor="rgba(194,65,12,0.13)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Rentang 80% (P10–P90)",
            hoverinfo="skip",
        )
    )

    # Pita 50% (P25–P75)
    fig.add_trace(
        go.Scatter(
            x=list(daily["tanggal"]) + list(daily["tanggal"][::-1]),
            y=list(p75) + list(p25[::-1]),
            fill="toself",
            fillcolor="rgba(194,65,12,0.24)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Rentang 50% (P25–P75)",
            hoverinfo="skip",
        )
    )

    # Garis baseline SARIMAX putus-putus jika ada lever yang berubah
    if lv.tarif_pct != 0 or lv.promo_payday != 0 or lv.akuisisi_pct != 0 or lv.kapasitas_pct != 100:
        fig.add_trace(
            go.Scatter(
                x=daily["tanggal"],
                y=base_line,
                mode="lines",
                name="Rencana Dasar",
                line=dict(color=MUTED, width=1.6, dash="dash"),
            )
        )

    # Garis median prediksi (terracotta)
    fig.add_trace(
        go.Scatter(
            x=daily["tanggal"],
            y=p50,
            mode="lines+markers",
            name="Median Prediksi",
            line=dict(color=PRIMARY, width=2.6),
            marker=dict(size=5, color="#FFFFFF", line=dict(color=PRIMARY, width=1.8)),
        )
    )

    # Garis kapasitas harian (teal dotted, persis seperti Supply di Cairn Lab)
    if cap_val is not None:
        fig.add_trace(
            go.Scatter(
                x=daily["tanggal"],
                y=[cap_val] * len(daily),
                mode="lines",
                name=f"Kapasitas ({fmt_id(cap_val, 0)}/hr)",
                line=dict(color=TEAL, width=2.0, dash="dot"),
            )
        )

    # Garis batas akhir data aktual ("Hari Ini / Akhir Historis")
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
        text=f"Batas data ({tgl_short(max_dt)})",
        showarrow=False,
        font=dict(size=10.5, color=MUTED),
    )

    apply_editorial_layout(fig, height=375, y_title=y_title)
    fig.update_xaxes(tickvals=tv, ticktext=tt)
    return fig


def build_outcome_histogram(omz_sims: np.ndarray, target_omz: float) -> go.Figure:
    counts, edges = np.histogram(omz_sims, bins=24)
    mids = 0.5 * (edges[:-1] + edges[1:])
    colors = [TEAL if m >= target_omz else "#D8CFC2" for m in mids]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=mids,
            y=counts,
            marker_color=colors,
            marker_line_width=0,
            hovertemplate="Omzet: Rp %{x:,.2f} Jt<br>Frekuensi: %{y} simulasi<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_vline(
        x=target_omz,
        line_dash="dash",
        line_color=PRIMARY,
        line_width=1.8,
        annotation_text=f"Target {fmt_rp_jt(target_omz, 2)}",
        annotation_position="top right",
        annotation_font=dict(size=10.5, color=PRIMARY),
    )
    apply_editorial_layout(fig, height=270, y_title="Simulasi", x_title="Total Omzet Horizon (Rp Juta)")
    fig.update_layout(bargap=0.08, hovermode="x")
    return fig


def build_tornado_chart(sens_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=sens_df["lever"],
            x=sens_df["low_delta"],
            orientation="h",
            name="Turun",
            marker_color="#B91C1C",
            text=[f"{fmt_signed_rp_jt(v, 2)} ({lbl})" for v, lbl in zip(sens_df["low_delta"], sens_df["low_label"])],
            textposition="auto",
            textfont=dict(size=10),
            hovertemplate="%{y} (%{text})<extra>Skenario Turun</extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=sens_df["lever"],
            x=sens_df["high_delta"],
            orientation="h",
            name="Naik",
            marker_color=TEAL,
            text=[f"{fmt_signed_rp_jt(v, 2)} ({lbl})" for v, lbl in zip(sens_df["high_delta"], sens_df["high_label"])],
            textposition="auto",
            textfont=dict(size=10),
            hovertemplate="%{y} (%{text})<extra>Skenario Naik</extra>",
        )
    )
    fig.add_vline(x=0, line_color=INK, line_width=1.1)
    apply_editorial_layout(fig, height=270, x_title="Perubahan Median Omzet (Rp Juta)")
    fig.update_layout(barmode="relative", hovermode="y unified")
    return fig


def build_trend_figure(
    df_plot: pd.DataFrame,
    y_series: pd.Series,
    y_title: str,
    unit_fmt_fn,
    avg_fmt_fn=None,
    kind: str = "area",
    color: str = PRIMARY,
    decimals: int = 1,
    height: int = 285,
    max_ticks: int = 10,
) -> tuple[go.Figure, str]:
    df_p = df_plot.reset_index(drop=True)
    y_clean = pd.to_numeric(y_series, errors="coerce").reset_index(drop=True)
    valid = y_clean.notna()
    n_pts = len(df_p)
    show_markers = n_pts <= 31
    show_bar_labels = n_pts <= 20

    tickvals, ticktext = build_tick_subset(df_p["tanggal"], max_ticks=max_ticks)
    tgl_labels = [f"{r.nama_hari_id}, {tgl_id(r.tanggal)}" for r in df_p.itertuples()]
    val_labels = ["-" if pd.isna(v) else unit_fmt_fn(float(v)) for v in y_clean]
    custom = list(zip(tgl_labels, val_labels))

    fig = go.Figure()
    if kind == "bar":
        is_sunday = df_p["nama_hari_id"].values == "Minggu"
        bar_colors = [PRIMARY if sun else INK for sun in is_sunday]
        fig.add_trace(
            go.Bar(
                x=df_p["tanggal"],
                y=y_clean,
                marker_color=bar_colors,
                marker_line_width=0,
                text=["" if (not show_bar_labels or pd.isna(v)) else fmt_id(float(v), 0) for v in y_clean],
                textposition="outside",
                textfont=dict(size=10, color=INK),
                customdata=custom,
                hovertemplate="<b>%{customdata[0]}</b><br>" + y_title + ": %{customdata[1]}<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=INK, name="Sen–Sab"))
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=PRIMARY, name="Minggu"))
    else:
        fill_color = "rgba(194,65,12,0.12)" if color == PRIMARY else "rgba(0,138,123,0.12)"
        fig.add_trace(
            go.Scatter(
                x=df_p["tanggal"],
                y=y_clean,
                mode="lines+markers" if show_markers else "lines",
                line=dict(color=color, width=2.2),
                marker=dict(size=5.5, color="#FFFFFF", line=dict(color=color, width=1.8)),
                fill="tozeroy",
                fillcolor=fill_color,
                connectgaps=False,
                customdata=custom,
                hovertemplate="<b>%{customdata[0]}</b><br>" + y_title + ": %{customdata[1]}<extra></extra>",
                showlegend=False,
            )
        )

    if valid.any():
        avg_val = float(y_clean[valid].mean())
        idx_max = int(y_clean[valid].idxmax())
        idx_min = int(y_clean[valid].idxmin())
        val_max = float(y_clean.iloc[idx_max])
        val_min = float(y_clean.iloc[idx_min])
        dt_max = tgl_short(df_p["tanggal"].iloc[idx_max])
        dt_min = tgl_short(df_p["tanggal"].iloc[idx_min])

        avg_fmt = avg_fmt_fn if avg_fmt_fn is not None else unit_fmt_fn
        stats_line = (
            f"Rata-rata: {avg_fmt(avg_val)} · "
            f"Maks: {unit_fmt_fn(val_max)} ({dt_max}) · "
            f"Min: {unit_fmt_fn(val_min)} ({dt_min})"
        )
        fig.add_hline(
            y=avg_val,
            line_dash="dash",
            line_color=TEAL if kind == "bar" else AMBER,
            line_width=1.4,
            annotation_text=f"Rata-rata: {fmt_id(avg_val, decimals)}",
            annotation_position="top right",
            annotation_font=dict(size=10, color=MUTED),
            annotation_bgcolor="rgba(255,255,255,0.9)",
        )
        y_top = val_max * (1.28 if show_bar_labels else 1.22)
    else:
        stats_line = "Data tidak tersedia untuk rentang ini."
        y_top = 1.0

    apply_editorial_layout(fig, height=height, y_title=y_title, x_title="Tanggal")
    fig.update_xaxes(tickvals=tickvals, ticktext=ticktext)
    fig.update_yaxes(range=[0, max(y_top, 1.0)])
    return fig, stats_line


def generate_forecast_brief(df: pd.DataFrame, lv: Levers, sim: dict, plan_sim: dict, target_omz: float, sens_df: pd.DataFrame) -> list[tuple[str, str]]:
    """Ringkasan bahasa alami dinamis (setara Forecast Brief di Cairn Lab)."""
    cur = sim["summary"]
    pln = plan_sim["summary"]
    lines: list[tuple[str, str]] = []

    omz_chg = pct_change(cur["omz_p50"], pln["omz_p50"])
    if abs(omz_chg) < 0.5:
        headline = f"Proyeksi omzet sesuai rencana dasar di **{fmt_rp_jt(cur['omz_p50'], 2)}**"
    else:
        arah = "naik" if omz_chg > 0 else "turun"
        warna = "green" if omz_chg > 0 else "red"
        headline = f"Proyeksi omzet :{warna}[**{arah} {abs(omz_chg):.1f}%**] vs rencana dasar di **{fmt_rp_jt(cur['omz_p50'], 2)}**"

    lines.append(
        (
            "✦",
            f"{headline}. Median volume mencapai **{fmt_id(cur['resi_p50'], 0)} resi** "
            f"(rentang 80%: {fmt_id(cur['resi_p10'], 0)}–{fmt_id(cur['resi_p90'], 0)} resi).",
        )
    )

    if lv.promo_payday > 0:
        no_promo = simulate_scenario(df, replace(lv, promo_payday=0))["summary"]
        promo_diff = cur["omz_p50"] - no_promo["omz_p50"]
        verdict = "menambah omzet bersih pada periode gajian" if promo_diff > 0 else "menekan margin lebih besar daripada tambahan volumenya"
        lines.append(
            (
                "🏷",
                f"Promo Payday **{lv.promo_payday}%** (Tgl 25–2) mengubah omzet sebesar "
                f"**{fmt_signed_rp_jt(promo_diff, 2)}** — {verdict}.",
            )
        )
    else:
        p_pay = sim["base"]["p_pay"]
        lines.append(
            (
                "🏷",
                f"Belum ada promo Payday aktif. Efek historis Tgl 25–2 sebesar **{fmt_id(p_pay, 1)} resi/hr** "
                f"menjadi ruang strategis untuk uji diskon bundling UMKM.",
            )
        )

    if cur["overload_days"]:
        days_str = ", ".join(cur["overload_days"][:4])
        lines.append(
            (
                "📦",
                f"Permintaan berisiko melampaui kapasitas ({fmt_id(sim['cap_daily'], 0)} resi/hr) "
                f"pada **{days_str}**, dengan potensi antrean **{fmt_id(cur['lost_resi_p50'], 0)} resi**.",
            )
        )
    elif cur["overload_risk"] >= 0.25:
        lines.append(
            (
                "📦",
                f"Terdapat peluang **{cur['overload_risk']:.0%}** kapasitas harian ({fmt_id(sim['cap_daily'], 0)} resi/hr) "
                f"terlampaui minimal satu hari dalam {lv.horizon} hari ke depan.",
            )
        )
    else:
        lines.append(
            (
                "📦",
                f"Kapasitas harian (**{fmt_id(sim['cap_daily'], 0)} resi/hr**) mencukupi permintaan di hampir seluruh simulasi.",
            )
        )

    beat_prob = float((sim["tot_omz_sims"] >= target_omz).mean())
    lines.append(
        (
            "⚑",
            f"Peluang **{beat_prob:.0%}** total omzet {lv.horizon} hari melampaui target **{fmt_rp_jt(target_omz, 2)}** (+4% di atas dasar).",
        )
    )

    if not sens_df.empty:
        best_row = sens_df.iloc[-1]
        if best_row["high_delta"] >= best_row["low_delta"]:
            best_gain, best_lbl = best_row["high_delta"], best_row["high_label"]
        else:
            best_gain, best_lbl = best_row["low_delta"], best_row["low_label"]
        if best_gain > 0.05:
            lines.append(
                (
                    "💡",
                    f"Potensi kenaikan terbesar: geser **{best_row['lever']}** ke **{best_lbl}** "
                    f"untuk tambahan **{fmt_signed_rp_jt(best_gain, 2)}** median omzet.",
                )
            )
    return lines


# ── Inisialisasi State & Sidebar (Tuas Skenario) ───────────────────────────────
init_lever_state()
DATA_PATH = Path("dataset_final_harian_92hari.csv")

with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-icon">D</div>
          <div>
            <div><span class="brand-name">delivo</span><span class="brand-lab">LAB</span></div>
            <div class="brand-sub">Multi-Kurir Solo · Forecast Lab</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Tuas Skenario (What-If)**")
    st.slider(
        "Horizon peramalan",
        min_value=7,
        max_value=30,
        step=1,
        format="%d hari",
        key="horizon",
        help="Jumlah hari ke depan yang diramalkan oleh model SARIMAX.",
    )
    st.slider(
        "Tarif / nilai per resi",
        min_value=-20,
        max_value=20,
        step=2,
        format="%+d%%",
        key="tarif_pct",
        help="Simulasi penyesuaian tarif atau bauran layanan bernilai tinggi (dengan elastisitas volume).",
    )
    st.slider(
        "Promo masa Payday (Tgl 25–2)",
        min_value=0,
        max_value=30,
        step=5,
        format="%d%% diskon",
        key="promo_payday",
        help="Diskon promo khusus periode gajian (Tgl 25–2) untuk mendorong volume resi UMKM.",
    )
    st.slider(
        "Dorongan akuisisi UMKM",
        min_value=-20,
        max_value=40,
        step=5,
        format="%+d%%",
        key="akuisisi_pct",
        help="Asumsi pertumbuhan volume harian dari kampanye pemasaran / kemitraan baru.",
    )
    st.slider(
        "Kapasitas operasional harian",
        min_value=70,
        max_value=150,
        step=5,
        format="%d%% kapasitas",
        key="kapasitas_pct",
        help="100% setara persentil ke-85 volume hari kerja historis. Mengatur batas risiko overload.",
    )

    with st.expander("Pengaturan Model & Dataset", expanded=False):
        segmented_or_radio("Ketidakpastian", list(UNCERTAINTY_SCALE.keys()), default=st.session_state["uncertainty"], key="uncertainty")
        segmented_or_radio("Simulasi Monte Carlo", list(SIMULATION_COUNTS.keys()), default=st.session_state["sim_label"], key="sim_label")

        if DATA_PATH.exists():
            df_source = DATA_PATH
            st.markdown(
                '<div class="dataset-pill"><span>📄 dataset_final_harian_92hari.csv</span>'
                '<span style="color:#3F7D20;font-weight:700;">✓</span></div>',
                unsafe_allow_html=True,
            )
        else:
            uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"], label_visibility="collapsed")
            if uploaded is None:
                st.warning("Letakkan `dataset_final_harian_92hari.csv` di folder yang sama dengan `app.py`, atau unggah di sini.")
                st.stop()
            df_source = uploaded

    st.caption("Setiap perubahan tuas memperbarui simulasi SARIMAX & Monte Carlo secara langsung.")
    st.markdown(
        f"<div style='font-size:0.74rem;color:{MUTED};margin-top:0.8rem;'>"
        "Kelompok ADW — Sains Data SDT 5 (2026)</div>",
        unsafe_allow_html=True,
    )


# ── Muat Data & Metrik Global ──────────────────────────────────────────────────
df = load_data(df_source)
n_days = len(df)
min_dt, max_dt = df["tanggal"].min(), df["tanggal"].max()
periode_str = f"{tgl_id(min_dt)} – {tgl_id(max_dt)}"

lv = current_levers()
pl = plan_levers(lv.kurir, lv.horizon, lv.uncertainty, lv.simulations)

kurir_summary = pd.DataFrame(
    {
        "Kurir": KURIR_LIST,
        "Resi": [int(df[f"resi_{k}"].sum()) for k in KURIR_LIST],
        "Omzet_Jt": [round(float(df[f"omzet_{k}"].sum()) / 1e6, 2) for k in KURIR_LIST],
    }
)
tot_resi_all = int(df["total_resi"].sum())
tot_omz_all = float(df["omzet_juta"].sum())
lion_share = float(kurir_summary.loc[kurir_summary["Kurir"] == "Lion", "Omzet_Jt"].iloc[0] / tot_omz_all * 100)
wahana_share = float(kurir_summary.loc[kurir_summary["Kurir"] == "WAHANA", "Resi"].iloc[0] / tot_resi_all * 100)

# Welch t-test Normal vs Payday (hari kerja tanpa Minggu & libur)
kerja = df[(df["nama_hari_id"] != "Minggu") & (df["is_holiday"] == 0)]
g_normal = kerja[kerja["is_payday"] == 0]["total_resi"]
g_payday = kerja[kerja["is_payday"] == 1]["total_resi"]
t_stat, t_pval = stats.ttest_ind(g_normal, g_payday, equal_var=False)

# Dekomposisi musiman mingguan
decomp = seasonal_decompose(df["total_resi"].astype(float), model="additive", period=7)
sunday_idx = float(pd.Series(decomp.seasonal.values)[df["nama_hari_id"] == "Minggu"].mean())

# Simulasi aktif & rencana dasar
sim_active = simulate_scenario(df, lv)
sim_plan = simulate_scenario(df, pl)
target_omz = sim_plan["summary"]["omz_p50"] * 1.04
sens_df = compute_sensitivity(df, lv)

target_col_cv = "total_resi" if lv.kurir == "Semua Kurir" else f"resi_{lv.kurir}"
cv_active = run_rolling_cv(df, target_col=target_col_cv, test_len=7, n_folds=3)
wape_active = float(cv_active.loc[cv_active["Model"].str.contains("SARIMAX"), "CV WAPE (%)"].iloc[0])


# ── Header Utama & Toolbar Kurir (Dibagikan Lintas Halaman) ────────────────────
hdr_l, hdr_r1, hdr_r2 = st.columns([6.2, 1.6, 1.3], vertical_alignment="center")
with hdr_l:
    st.markdown('<div class="editorial-title">Peramalan Delivo</div>', unsafe_allow_html=True)
    fut_start = tgl_id(sim_active["daily"]["tanggal"].iloc[0])
    st.markdown(
        f'<div class="editorial-sub">{lv.kurir} · {lv.describe()} · '
        f'{lv.horizon} hari mulai {fut_start} · Basis data {n_days} hari ({periode_str})</div>',
        unsafe_allow_html=True,
    )
with hdr_r1:
    if st.button("Simpan skenario", use_container_width=True):
        open_save_dialog(df, lv)
with hdr_r2:
    st.button("Reset tuas", on_click=reset_levers_callback, use_container_width=True)

if st.session_state.get("show_inline_save", False) and not HAS_DIALOG:
    with st.container(border=True):
        with st.form("inline_save_form", border=False):
            nm = st.text_input("Nama skenario", placeholder="Contoh: Promo Gajian Oktober")
            c_ok, c_can = st.columns([1, 5])
            if c_ok.form_submit_button("Simpan", type="primary") and nm.strip():
                saved_scenarios_for(lv).append((nm.strip(), lv))
                st.session_state["show_inline_save"] = False
                st.rerun()

# Pemilih Kurir bergaya pill ala Cairn Lab
segmented_or_radio("Segmen Kurir", KURIR_OPTIONS, default=st.session_state["kurir"], key="kurir")

# ── Navigasi 4 Halaman Utama ───────────────────────────────────────────────────
tab_fc, tab_desc, tab_diag, tab_scen = st.tabs(
    [
        "✦ Peramalan",
        "📊 Deskripsi & Kurir",
        "🧪 Uji Model & CV",
        "🧭 Skenario & Rekomendasi",
    ]
)


# ==============================================================================
# TAB 1: PERAMALAN (LAYOUT IDENTIK FORECAST DEMO CAIRN LAB)
# ==============================================================================
with tab_fc:
    cur_s = sim_active["summary"]
    pln_s = sim_plan["summary"]
    daily_df = sim_active["daily"]

    resi_chg = pct_change(cur_s["resi_p50"], pln_s["resi_p50"])
    omz_chg = pct_change(cur_s["omz_p50"], pln_s["omz_p50"])
    ov_pts = (cur_s["overload_risk"] - pln_s["overload_risk"]) * 100.0

    # Baris 1: 4 Kartu KPI dengan Sparkline & Delta vs Rencana Dasar
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        on_plan_r = abs(resi_chg) < 0.05
        render_kpi_metric(
            f"Proyeksi Resi ({lv.horizon} Hr)",
            fmt_id(cur_s["resi_p50"], 0),
            "Sesuai rencana" if on_plan_r else f"{resi_chg:+.1f}%",
            delta_color="off" if on_plan_r else "normal",
            delta_description=None if on_plan_r else "vs rencana dasar",
            chart_data=daily_df["resi_p50"].round(1),
            chart_type="bar",
            help_text=f"Median (P50) total resi terlayani selama {lv.horizon} hari dari {lv.simulations:,} simulasi.",
        )
    with k2:
        on_plan_o = abs(omz_chg) < 0.05
        render_kpi_metric(
            f"Proyeksi Omzet ({lv.horizon} Hr)",
            fmt_rp_jt(cur_s["omz_p50"], 2),
            "Sesuai rencana" if on_plan_o else f"{omz_chg:+.1f}%",
            delta_color="off" if on_plan_o else "normal",
            delta_description=None if on_plan_o else "vs rencana dasar",
            chart_data=daily_df["omz_p50"].round(2),
            chart_type="area",
            help_text="Median (P50) total omzet proyeksi setelah diskon promo & batasan kapasitas.",
        )
    with k3:
        avg_daily_resi = cur_s["resi_p50"] / lv.horizon
        render_kpi_metric(
            "Rata-rata Resi / Hari",
            f"{fmt_id(avg_daily_resi, 1)} resi",
            f"CV WAPE {fmt_id(wape_active, 2)}%",
            delta_color="off",
            chart_data=daily_df["resi_p50"].round(1),
            chart_type="area",
            help_text="Rata-rata proyeksi harian dengan tingkat galat validasi 3-fold Rolling CV SARIMAX.",
        )
    with k4:
        on_plan_ov = abs(ov_pts) < 0.5
        render_kpi_metric(
            "Risiko Overload",
            f"{cur_s['overload_risk']:.0%}",
            "Sesuai rencana" if on_plan_ov else f"{ov_pts:+.0f} pts",
            delta_color="off" if on_plan_ov else "inverse",
            delta_description=None if on_plan_ov else "vs rencana dasar",
            chart_data=(daily_df["overload_prob"] * 100).round(1),
            chart_type="bar",
            help_text=f"Peluang permintaan melampaui kapasitas harian ({fmt_id(sim_active['cap_daily'], 0)} resi/hr) minimal satu hari.",
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Baris 2: Fan Chart (3 kolom) + Forecast Brief (2 kolom)
    col_fan, col_brief = st.columns([3, 2])
    with col_fan:
        with st.container(border=True):
            fh_l, fh_r = st.columns([2.4, 1.1], vertical_alignment="center")
            with fh_l:
                st.markdown('<div class="card-title">Ramalan Harian</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="card-sub">Median serta pita 50% & 80% dari {lv.simulations:,} simulasi berbasis SARIMAX</div>',
                    unsafe_allow_html=True,
                )
            with fh_r:
                fan_mode = segmented_or_radio("Metrik Fan", ["Resi", "Omzet"], default="Resi", key="fan_metric_mode")

            fig_fan = build_fan_chart(df, sim_active, lv, mode=fan_mode)
            st.plotly_chart(fig_fan, use_container_width=True, key="chart_fan_main")

    with col_brief:
        with st.container(border=True):
            st.markdown('<div class="card-title">Ringkasan Peramalan</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-sub">Pembacaan otomatis dari hasil SARIMAX & simulasi skenario aktif</div>',
                unsafe_allow_html=True,
            )
            brief_lines = generate_forecast_brief(df, lv, sim_active, sim_plan, target_omz, sens_df)
            for icon, txt in brief_lines:
                c_ic, c_tx = st.columns([0.1, 0.9])
                with c_ic:
                    st.markdown(f"<span style='color:{PRIMARY};font-size:1rem;'>{icon}</span>", unsafe_allow_html=True)
                with c_tx:
                    st.markdown(txt)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Baris 3: Distribusi Omzet (kiri) + Tornado Sensitivitas (kanan)
    col_hist, col_torn = st.columns(2)
    with col_hist:
        with st.container(border=True):
            beat_pct = float((sim_active["tot_omz_sims"] >= target_omz).mean())
            st.markdown('<div class="card-title">Distribusi Proyeksi Omzet</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="card-sub">{beat_pct:.0%} simulasi mencapai target {fmt_rp_jt(target_omz, 2)} (+4% di atas dasar)</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_outcome_histogram(sim_active["tot_omz_sims"], target_omz),
                use_container_width=True,
                key="chart_outcome_hist",
            )
    with col_torn:
        with st.container(border=True):
            st.markdown('<div class="card-title">Penggerak Omzet (Sensitivitas Tuas)</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-sub">Perubahan median omzet saat setiap tuas digeser turun atau naik</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_tornado_chart(sens_df),
                use_container_width=True,
                key="chart_tornado",
            )

    # Tabel Prediksi Harian & Unduh CSV
    with st.expander(f"📅 Tabel Prediksi Harian ({tgl_id(daily_df['tanggal'].iloc[0])} – {tgl_id(daily_df['tanggal'].iloc[-1])})"):
        fc_tbl = pd.DataFrame(
            {
                "Tanggal": [tgl_id(d) for d in daily_df["tanggal"]],
                "Hari": daily_df["hari"],
                "Payday": np.where(daily_df["is_payday"] == 1, "Ya", "Tidak"),
                "Prediksi Resi (P50)": daily_df["resi_p50"].round(1),
                "Resi P10–P90": [f"{fmt_id(lo, 1)} – {fmt_id(hi, 1)}" for lo, hi in zip(daily_df["resi_p10"], daily_df["resi_p90"])],
                "Prediksi Omzet (Rp Jt)": daily_df["omz_p50"].round(2),
                "Risiko Overload (%)": (daily_df["overload_prob"] * 100).round(1),
            }
        )
        st.dataframe(fc_tbl, use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh Prediksi CSV",
            fc_tbl.to_csv(index=False).encode("utf-8"),
            file_name=f"delivo_forecast_{lv.kurir.lower().replace(' ', '_')}_{lv.horizon}hari.csv",
            mime="text/csv",
        )


# ==============================================================================
# TAB 2: DESKRIPSI DATA & ANALISIS KURIR
# ==============================================================================
with tab_desc:
    kurir_aktif = lv.kurir
    if kurir_aktif == "Semua Kurir":
        s_resi = df["total_resi"].astype(float)
        s_omz = df["omzet_juta"].astype(float)
        val_resi = fmt_id(s_resi.sum(), 0)
        badge_resi = f"Rata-rata {fmt_id(s_resi.mean(), 1)}/hr"
        val_omz = fmt_rp_jt(s_omz.sum(), 2)
        badge_omz = f"Lion {fmt_id(lion_share, 1)}%"
        if "total_berat_kg" in df.columns:
            s_m3 = df["total_berat_kg"].astype(float)
            val_m3 = f"{fmt_id(s_m3.mean(), 1)} kg/hr"
            badge_m3 = f"Median {fmt_id(s_m3.median(), 1)} kg/hr"
        else:
            s_m3 = pd.Series(np.nan, index=df.index)
            val_m3, badge_m3 = "-", "Tidak tersedia"
        lbl3, chart3_title, chart3_y = "Rata-rata Berat", "Tren Harian Berat Kiriman", "Berat (kg)"
        chart3_fmt = lambda v: f"{fmt_id(v, 1)} kg"
    else:
        s_resi = df[f"resi_{kurir_aktif}"].astype(float)
        s_omz = df[f"omzet_{kurir_aktif}"].astype(float) / 1e6
        val_resi = fmt_id(s_resi.sum(), 0)
        badge_resi = f"Porsi {fmt_id(s_resi.sum() / tot_resi_all * 100, 1)}%"
        val_omz = fmt_rp_jt(s_omz.sum(), 2)
        badge_omz = f"Porsi {fmt_id(s_omz.sum() / tot_omz_all * 100, 1)}%"
        avg_per_resi = (s_omz.sum() * 1e6 / s_resi.sum()) if s_resi.sum() > 0 else 0.0
        val_m3 = f"Rp {fmt_id(avg_per_resi / 1000, 1)} Rb"
        badge_m3 = "Rata-rata omzet/resi"
        s_m3 = pd.Series(
            np.divide(
                s_omz.to_numpy() * 1e6,
                s_resi.to_numpy(),
                out=np.full(len(s_resi), np.nan, dtype=float),
                where=s_resi.to_numpy() > 0,
            ) / 1000.0,
            index=df.index,
        )
        lbl3, chart3_title, chart3_y = "Nilai per Resi", f"Tren Harian Nilai per Resi ({kurir_aktif})", "Omzet / Resi (Rp Rb)"
        chart3_fmt = lambda v: f"Rp {fmt_id(v, 1)} Rb"

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_metric(f"Total Resi ({n_days} Hr)", val_resi, badge_resi, delta_color="off", chart_data=s_resi.tail(30), chart_type="bar")
    with c2:
        render_kpi_metric(f"Total Omzet ({n_days} Hr)", val_omz, badge_omz, delta_color="off", chart_data=s_omz.tail(30), chart_type="area")
    with c3:
        render_kpi_metric(lbl3, val_m3, badge_m3, delta_color="off", chart_data=s_m3.fillna(0).tail(30), chart_type="area")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    tl, tr = st.columns([2.3, 1.2], vertical_alignment="center")
    with tl:
        st.markdown(f'<div class="card-title">Tren Harian Historis ({kurir_aktif})</div>', unsafe_allow_html=True)
    with tr:
        lbl_all = f"Semua ({n_days} Hr)"
        rng_choice = segmented_or_radio("Rentang", ["20 Hari", "30 Hari", lbl_all], default="30 Hari", key="desc_rng")
        win_n = min(20, n_days) if rng_choice == "20 Hari" else min(30, n_days) if rng_choice == "30 Hari" else n_days

    df_win = df.tail(win_n)
    with st.container(border=True):
        st.markdown(f'<div class="card-title">Jumlah Resi Harian ({kurir_aktif})</div>', unsafe_allow_html=True)
        fig_r, stat_r = build_trend_figure(
            df_win,
            s_resi.tail(win_n),
            y_title="Jumlah Resi",
            unit_fmt_fn=lambda v: f"{fmt_id(v, 0)} resi",
            avg_fmt_fn=lambda v: f"{fmt_id(v, 1)} resi",
            kind="bar",
            color=INK,
            decimals=1,
            height=295,
            max_ticks=12 if win_n <= 30 else 10,
        )
        st.markdown(f'<div class="chart-meta">{stat_r}</div>', unsafe_allow_html=True)
        st.plotly_chart(fig_r, use_container_width=True, key="chart_desc_resi")

    col_o, col_m = st.columns(2)
    with col_o:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">Tren Omzet Harian ({kurir_aktif})</div>', unsafe_allow_html=True)
            fig_o, stat_o = build_trend_figure(
                df_win,
                s_omz.tail(win_n),
                y_title="Omzet (Rp Juta)",
                unit_fmt_fn=lambda v: fmt_rp_jt(v, 2),
                kind="area",
                color=PRIMARY,
                decimals=2,
                height=275,
                max_ticks=6,
            )
            st.markdown(f'<div class="chart-meta">{stat_o}</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_o, use_container_width=True, key="chart_desc_omz")
    with col_m:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">{chart3_title}</div>', unsafe_allow_html=True)
            fig_m3, stat_m3 = build_trend_figure(
                df_win,
                s_m3.tail(win_n),
                y_title=chart3_y,
                unit_fmt_fn=chart3_fmt,
                kind="area",
                color=TEAL,
                decimals=1,
                height=275,
                max_ticks=6,
            )
            st.markdown(f'<div class="chart-meta">{stat_m3}</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_m3, use_container_width=True, key="chart_desc_m3")

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.markdown('<div class="card-title">Volume Resi vs Omzet per Kurir</div>', unsafe_allow_html=True)
            fig_bar = go.Figure()
            fig_bar.add_trace(
                go.Bar(
                    x=kurir_summary["Kurir"],
                    y=kurir_summary["Resi"],
                    name="Resi",
                    marker_color=INK,
                    text=[fmt_id(v, 0) for v in kurir_summary["Resi"]],
                    textposition="outside",
                    yaxis="y1",
                    offsetgroup=0,
                )
            )
            fig_bar.add_trace(
                go.Bar(
                    x=kurir_summary["Kurir"],
                    y=kurir_summary["Omzet_Jt"],
                    name="Omzet (Rp Jt)",
                    marker_color=PRIMARY,
                    text=[fmt_id(v, 2) for v in kurir_summary["Omzet_Jt"]],
                    textposition="outside",
                    yaxis="y2",
                    offsetgroup=1,
                )
            )
            apply_editorial_layout(fig_bar, height=320, y_title="Resi", x_title="Kurir")
            fig_bar.update_layout(
                barmode="group",
                yaxis2=dict(
                    title=dict(text="Omzet (Rp Jt)", font=dict(color=PRIMARY)),
                    overlaying="y",
                    side="right",
                    showgrid=False,
                    tickfont=dict(size=11, color=PRIMARY),
                ),
            )
            st.plotly_chart(fig_bar, use_container_width=True, key="chart_kurir_bar")

    with col_r:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">Pola Mingguan Volume Resi ({kurir_aktif})</div>', unsafe_allow_html=True)
            fig_box = go.Figure()
            for day in HARI_SHORT:
                vals = df.loc[df["hari_singkat"] == day, "total_resi" if kurir_aktif == "Semua Kurir" else f"resi_{kurir_aktif}"]
                c_day = PRIMARY if day == "Min" else TEAL
                fig_box.add_trace(
                    go.Box(
                        y=vals,
                        name=day,
                        marker_color=c_day,
                        line=dict(color=INK, width=1.3),
                        fillcolor=c_day,
                    )
                )
            apply_editorial_layout(fig_box, height=320, y_title="Resi / Hari", x_title="Hari")
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True, key="chart_weekly_box")

    sig_txt = "Signifikan" if t_pval < 0.05 else "Tidak Signifikan"
    st.markdown(
        f'<div class="info-banner">'
        f'<strong>Welch t-test (Normal vs Payday):</strong> '
        f'Normal {fmt_id(g_normal.mean(), 2)} resi/hr vs Payday {fmt_id(g_payday.mean(), 2)} resi/hr '
        f'· p = {fmt_id(t_pval, 3)} ({sig_txt})'
        f'</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# TAB 3: UJI STASIONER, MODEL & VALIDASI CV
# ==============================================================================
with tab_diag:
    train_n = int(np.floor(0.8 * n_days))
    y_train = df["total_resi"].astype(float).iloc[:train_n]

    st.markdown(
        f'<div class="editorial-sub">Data Latih {train_n} Hari (80%) · Uji ADF, Seleksi SARIMA (MoS1–MoS6), '
        f'Asumsi Residual & 3-Fold Rolling Cross-Validation</div>',
        unsafe_allow_html=True,
    )

    adf_lvl = adfuller(y_train, maxlag=4, autolag=None)
    y_diff7 = y_train.diff(7).dropna()
    adf_s7 = adfuller(y_diff7, maxlag=4, autolag=None)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        ok1 = adf_lvl[1] < 0.05
        st.markdown(
            cairn_card_html(
                "Uji ADF — Data Level",
                f"p = {fmt_id(adf_lvl[1], 4)}",
                "Stasioner" if ok1 else "Non-Stasioner",
                bg=GREEN_BG if ok1 else ROSE_BG,
                txt=GREEN_TXT if ok1 else ROSE_TXT,
                caption=f"Statistik ADF = {fmt_id(adf_lvl[0], 3)} · Pola musiman tetap diperiksa pada lag 7, 14, 21.",
            ),
            unsafe_allow_html=True,
        )
    with col_a2:
        ok2 = adf_s7[1] < 0.05
        st.markdown(
            cairn_card_html(
                "Uji ADF — Diff Musiman (D=1, s=7)",
                f"p = {fmt_id(adf_s7[1], 4)}",
                "Stasioner" if ok2 else "Non-Stasioner",
                bg=GREEN_BG if ok2 else ROSE_BG,
                txt=GREEN_TXT if ok2 else ROSE_TXT,
                caption=f"Statistik ADF = {fmt_id(adf_s7[0], 3)} · Autokorelasi musiman mingguan tertangani.",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    kandidat_df, best_name, best_res = run_model_selection(tuple(y_train.values.tolist()))

    with st.container(border=True):
        st.markdown('<div class="card-title">Perbandingan Kandidat Model SARIMA</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-sub">Diurutkan berdasarkan nilai AIC terendah (baris tersorot = model terbaik)</div>', unsafe_allow_html=True)

        def highlight_best(row):
            if row["Model"] == best_name:
                return [f"background-color: {ORANGE_BG}; font-weight: 600; color: {INK};"] * len(row)
            return [""] * len(row)

        styled = (
            kandidat_df.style
            .apply(highlight_best, axis=1)
            .format({"AIC": lambda v: fmt_id(v, 2), "BIC": lambda v: fmt_id(v, 2)})
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)

    # Uji Asumsi Residual
    resid = pd.Series(best_res.resid).iloc[7:].dropna()
    _, sh_p = stats.shapiro(resid)
    lb_p = float(acorr_ljungbox(resid, lags=[7], return_df=True)["lb_pvalue"].iloc[0])
    _, arch_p, _, _ = het_arch(resid, nlags=1)

    param_summary = ", ".join(
        f"{p} = {fmt_id(float(best_res.params[p]), 2)} (p={fmt_id(float(best_res.pvalues[p]), 4)})"
        for p in best_res.params.index if p != "sigma2"
    )
    st.markdown(
        f"<div style='font-size:0.9rem;font-weight:600;color:{INK};margin:0.85rem 0 0.45rem 0;'>"
        f"Uji Asumsi Residual ({best_name} · {param_summary})</div>",
        unsafe_allow_html=True,
    )
    d1, d2, d3 = st.columns(3)
    for col, title, pval, ok_lbl, fail_lbl in [
        (d1, "Normalitas (Shapiro-Wilk)", sh_p, "Normal", "Tidak Normal"),
        (d2, "White Noise (Ljung-Box lag 7)", lb_p, "Lolos", "Autokorelasi"),
        (d3, "Homoskedastis (ARCH-LM lag 1)", arch_p, "Lolos", "Heteroskedastis"),
    ]:
        ok = pval > 0.05
        with col:
            st.markdown(
                cairn_card_html(
                    title,
                    f"p = {fmt_id(pval, 4)}",
                    ok_lbl if ok else fail_lbl,
                    bg=GREEN_BG if ok else ROSE_BG,
                    txt=GREEN_TXT if ok else ROSE_TXT,
                ),
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(f'<div class="card-title">Validasi 3-Fold Rolling Cross-Validation ({lv.kurir})</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-sub">Perbandingan akurasi out-of-sample (horizon uji 7 hari × 3 fold)</div>', unsafe_allow_html=True)
        st.dataframe(
            cv_active.style.format(
                {
                    "AIC": lambda v: fmt_id(v, 2),
                    "CV WAPE (%)": lambda v: f"{fmt_id(v, 2)}%",
                    "CV MAE": lambda v: fmt_id(v, 2),
                    "CV RMSE": lambda v: fmt_id(v, 2),
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


# ==============================================================================
# TAB 4: SKENARIO TERSIMPAN & REKOMENDASI STRATEGIS DELIVO
# ==============================================================================
with tab_scen:
    scenarios = saved_scenarios_for(lv)
    pln_omz_ref = sim_plan["summary"]["omz_p50"]

    rows = []
    for s_name, s_lv in scenarios:
        s_aligned = replace(s_lv, horizon=lv.horizon, uncertainty=lv.uncertainty, simulations=lv.simulations)
        s_sim = simulate_scenario(df, s_aligned)["summary"]
        rows.append(
            {
                "Skenario": s_name,
                "Pengaturan Tuas": s_aligned.describe(),
                "Resi (P50)": round(s_sim["resi_p50"], 0),
                "Omzet (Rp Jt)": round(s_sim["omz_p50"], 2),
                "vs Dasar (%)": round(pct_change(s_sim["omz_p50"], pln_omz_ref), 1),
                "Risiko Overload (%)": round(s_sim["overload_risk"] * 100, 1),
            }
        )
    scen_df = pd.DataFrame(rows)

    with st.container(border=True):
        sh_l, sh_r = st.columns([3, 1], vertical_alignment="center")
        with sh_l:
            st.markdown(f'<div class="card-title">Perbandingan Skenario ({lv.kurir})</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="card-sub">Median dari {lv.simulations:,} simulasi ({lv.horizon} hari). Pilih skenario untuk memuat atau menghapus.</div>',
                unsafe_allow_html=True,
            )
        with sh_r:
            st.download_button(
                "Ekspor CSV",
                scen_df.to_csv(index=False).encode("utf-8"),
                file_name=f"delivo_skenario_{lv.kurir.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(scen_df, use_container_width=True, hide_index=True)

        if scenarios:
            ac1, ac2, ac3 = st.columns([2.5, 1, 1], vertical_alignment="bottom")
            with ac1:
                chosen_name = st.selectbox("Kelola skenario tersimpan", [s[0] for s in scenarios], key="manage_scen_sel")
            chosen_idx = [s[0] for s in scenarios].index(chosen_name)
            with ac2:
                st.button(
                    "Muat ke Tuas",
                    on_click=apply_levers_callback,
                    args=(scenarios[chosen_idx][1],),
                    use_container_width=True,
                )
            with ac3:
                if st.button("Hapus", use_container_width=True, disabled=len(scenarios) <= 1):
                    del scenarios[chosen_idx]
                    st.rerun()

    # Grafik Perbandingan Skenario (Boxplot Risiko & Garis Harian)
    compared = [(n, replace(s, horizon=lv.horizon, uncertainty=lv.uncertainty, simulations=lv.simulations)) for n, s in scenarios]
    if all(lv != s for _, s in compared):
        compared.append(("Aktif Saat Ini", lv))

    sc_l, sc_r = st.columns(2)
    with sc_l:
        with st.container(border=True):
            st.markdown('<div class="card-title">Risiko & Imbal Hasil Omzet</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Sebaran total omzet antar simulasi (box P25–P75)</div>', unsafe_allow_html=True)
            fig_sbox = go.Figure()
            for i, (s_name, s_lv) in enumerate(compared):
                omz_dist = simulate_scenario(df, s_lv)["tot_omz_sims"]
                fig_sbox.add_trace(
                    go.Box(
                        y=omz_dist,
                        name=s_name,
                        marker_color=CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)],
                        boxpoints=False,
                    )
                )
            apply_editorial_layout(fig_sbox, height=300, y_title="Total Omzet (Rp Juta)")
            fig_sbox.update_layout(showlegend=False)
            st.plotly_chart(fig_sbox, use_container_width=True, key="chart_scen_box")

    with sc_r:
        with st.container(border=True):
            st.markdown('<div class="card-title">Perbandingan Proyeksi Resi Harian</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Median volume resi harian untuk setiap skenario</div>', unsafe_allow_html=True)
            fig_sline = go.Figure()
            for i, (s_name, s_lv) in enumerate(compared):
                d_sim = simulate_scenario(df, s_lv)["daily"]
                fig_sline.add_trace(
                    go.Scatter(
                        x=d_sim["tanggal"],
                        y=d_sim["resi_p50"],
                        mode="lines+markers",
                        name=s_name,
                        line=dict(color=CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)], width=2.2),
                        marker=dict(size=4.5),
                    )
                )
            apply_editorial_layout(fig_sline, height=300, y_title="Resi / Hari")
            st.plotly_chart(fig_sline, use_container_width=True, key="chart_scen_line")

    # ── 4 Kartu Rekomendasi Strategis Delivo Solo (dari adw_app.py Tab 4) ──────
    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="card-title" style="font-size:1.15rem;">Rekomendasi Strategis Operasional Delivo Solo</div>', unsafe_allow_html=True)
    st.markdown('<div class="card-sub">Berbasis temuan statistik 92 hari & parameter eksogen SARIMAX</div>', unsafe_allow_html=True)

    base_global = fit_baseline_forecast(df, "Semua Kurir", lv.horizon)
    lion_omz = float(kurir_summary.loc[kurir_summary["Kurir"] == "Lion", "Omzet_Jt"].iloc[0])
    lion_resi = int(kurir_summary.loc[kurir_summary["Kurir"] == "Lion", "Resi"].iloc[0])
    wahana_resi = int(kurir_summary.loc[kurir_summary["Kurir"] == "WAHANA", "Resi"].iloc[0])

    sun_mask = [d.dayofweek == 6 for d in base_global["future_dates"]]
    sun_vals = base_global["r_mean"][sun_mask]
    sun_avg = float(np.mean(sun_vals)) if len(sun_vals) > 0 else float(df.loc[df["nama_hari_id"] == "Minggu", "total_resi"].mean())

    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            f'<div class="cairn-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
            f'    <span style="font-size:1.05rem;">📦</span>'
            f'    <span class="pill" style="background:{ORANGE_BG};color:{ORANGE_TXT};">Prioritas Tinggi</span>'
            f'  </div>'
            f'  <div class="cairn-label">Fokus Kemitraan Kurir</div>'
            f'  <div class="cairn-value">{fmt_id(lion_share, 1)}% omzet</div>'
            f'  <div class="cairn-caption">• Lion: {fmt_rp_jt(lion_omz, 2)} ({fmt_id(lion_resi, 0)} resi)<br>'
            f'  • WAHANA: {fmt_id(wahana_share, 1)}% volume ({fmt_id(wahana_resi, 0)} resi)</div>'
            f'  <div class="action-note" style="background:{ORANGE_BG};color:{ORANGE_TXT};">'
            f'    Prioritaskan SLA Lion & efisiensi pemrosesan paket ritel WAHANA.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            f'<div class="cairn-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
            f'    <span style="font-size:1.05rem;">📅</span>'
            f'    <span class="pill" style="background:{AMBER_BG};color:{AMBER_TXT};">Efisiensi Biaya</span>'
            f'  </div>'
            f'  <div class="cairn-label">Operasional Hari Minggu</div>'
            f'  <div class="cairn-value">{fmt_id(sunday_idx, 1)} resi</div>'
            f'  <div class="cairn-caption">• Indeks musiman Minggu: {fmt_id(sunday_idx, 2)} resi<br>'
            f'  • Prediksi Minggu: ~{fmt_id(sun_avg, 1)} resi/hari</div>'
            f'  <div class="action-note" style="background:{AMBER_BG};color:{AMBER_TXT};">'
            f'    Terapkan shift minimal / skeletal staff setiap hari Minggu.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    r3, r4 = st.columns(2)
    with r3:
        st.markdown(
            f'<div class="cairn-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
            f'    <span style="font-size:1.05rem;">🏷️</span>'
            f'    <span class="pill" style="background:{TEAL_BG};color:{TEAL_TXT};">Peluang Promo</span>'
            f'  </div>'
            f'  <div class="cairn-label">Strategi Masa Payday</div>'
            f'  <div class="cairn-value">{fmt_id(base_global["p_pay"], 1)} resi/hr</div>'
            f'  <div class="cairn-caption">• Tgl 25–2 lebih sepi ({fmt_id(g_payday.mean(), 2)} vs {fmt_id(g_normal.mean(), 2)} resi)<br>'
            f'  • Uji t: p = {fmt_id(t_pval, 3)} · SARIMAX: p = {fmt_id(base_global["pv_pay"], 3)}</div>'
            f'  <div class="action-note" style="background:{TEAL_BG};color:{TEAL_TXT};">'
            f'    Uji promo diskon / bundling UMKM Tgl 25–2 langsung lewat tuas sidebar.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r4:
        pv_hol_str = "< 0,001" if base_global["pv_hol"] < 0.001 else f"= {fmt_id(base_global['pv_hol'], 3)}"
        st.markdown(
            f'<div class="cairn-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
            f'    <span style="font-size:1.05rem;">⚠️</span>'
            f'    <span class="pill" style="background:{ROSE_BG};color:{ROSE_TXT};">Mitigasi Risiko</span>'
            f'  </div>'
            f'  <div class="cairn-label">Hari Libur Nasional</div>'
            f'  <div class="cairn-value">{fmt_id(base_global["p_hol"], 1)} resi</div>'
            f'  <div class="cairn-caption">• Efek eksogen signifikan (p {pv_hol_str})<br>'
            f'  • Berdampak langsung pada penurunan antrean pickup</div>'
            f'  <div class="action-note" style="background:{ROSE_BG};color:{ROSE_TXT};">'
            f'    Tunda pickup massal & jadwalkan pemeliharaan operasional.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="info-banner" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.6rem;">'
        f'  <strong>Ringkasan Skenario Aktif ({tgl_id(sim_active["daily"]["tanggal"].iloc[0])} – {tgl_id(sim_active["daily"]["tanggal"].iloc[-1])})</strong>'
        f'  <div style="display:flex;flex-wrap:wrap;gap:0.45rem;">'
        f'    <span class="pill" style="background:{ORANGE_BG};color:{ORANGE_TXT};">Volume: {fmt_id(sim_active["summary"]["resi_p50"], 0)} resi</span>'
        f'    <span class="pill" style="background:{TEAL_BG};color:{TEAL_TXT};">Omzet: {fmt_rp_jt(sim_active["summary"]["omz_p50"], 2)}</span>'
        f'    <span class="pill" style="background:{NEUTRAL_BG};color:{NEUTRAL_TXT};">Model: SARIMAX (WAPE {fmt_id(wape_active, 2)}%)</span>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )
