from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

# Konfigurasi halaman
st.set_page_config(
    page_title="Delivo: Analisis & Peramalan Multi-Ekspedisi Solo",
    page_icon=":material/inventory_2:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Warna dan tema Delivo (Inter)
NAVY = "#1A1F5C"
ROYAL = "#282F8E"
ORANGE = "#E0823E"
SLATE = "#64748B"
BG_MAIN = "#FAFBFD"
BG_SIDEBAR = "#F1F4FB"
BORDER = "#DDE3F0"
MUTED = "#64748B"
GREEN_BG, GREEN_TXT = "#DCFCE7", "#166534"
BLUE_BG, BLUE_TXT = "#E4E9F7", "#1A1F5C"
ORANGE_BG, ORANGE_TXT = "#FEF3C7", "#B45309"
TEAL_BG, TEAL_TXT = "#CCFBF1", "#0F766E"
ROSE_BG, ROSE_TXT = "#FFE4E6", "#BE123C"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: {NAVY};
        background-color: {BG_MAIN};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {BG_SIDEBAR};
        border-right: 1px solid {BORDER};
    }}
    /* 1. Bar header atas transparan */
    header[data-testid="stHeader"],
    .stAppHeader {{
        background: transparent !important;
        background-color: rgba(0, 0, 0, 0) !important;
    }}
    /* 2. Ruang atas agar tab turun bersih di bawah header */
    .block-container,
    .stMainBlockContainer {{
        padding-top: 3.75rem !important;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }}
    /* 3. Gaya Tab Navigasi (override warna merah bawaan Streamlit) */
    div[data-baseweb="tab-list"] {{
        gap: 0.4rem;
        border-bottom: 1px solid {BORDER};
        padding-bottom: 0.4rem;
    }}
    button[data-baseweb="tab"] {{
        font-family: 'Inter', sans-serif !important;
        font-weight: 500 !important;
        color: #475569 !important;
        border-radius: 10px !important;
        padding: 0.45rem 0.9rem !important;
        background-color: transparent !important;
        border: none !important;
    }}
    button[data-baseweb="tab"] p {{
        color: #475569 !important;
        font-weight: 500 !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: {BLUE_BG} !important;
        color: {NAVY} !important;
        font-weight: 600 !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {NAVY} !important;
        font-weight: 600 !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        display: none !important;
        background-color: transparent !important;
    }}
    div[data-baseweb="tab-border"] {{
        background-color: {BORDER} !important;
    }}
    /* 4. Filter Ekspedisi & Rentang Waktu (st.segmented_control) -> Pill Biru Delivo */
    div[data-testid="stButtonGroup"],
    div[data-baseweb="button-group"] {{
        display: inline-flex !important;
        flex-wrap: nowrap !important;
        gap: 0.2rem !important;
        background: #FFFFFF !important;
        border: 1px solid {BORDER} !important;
        border-radius: 999px !important;
        padding: 0.2rem !important;
        margin-bottom: 0.45rem !important;
    }}
    div[data-testid="stButtonGroup"] button,
    div[data-baseweb="button-group"] button {{
        border: 1px solid transparent !important;
        border-radius: 999px !important;
        background: transparent !important;
        color: #475569 !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        padding: 0.28rem 0.85rem !important;
        min-height: 1.95rem !important;
        white-space: nowrap !important;
        box-shadow: none !important;
        transition: all 0.15s ease;
    }}
    div[data-testid="stButtonGroup"] button:hover,
    div[data-baseweb="button-group"] button:hover {{
        background: #F1F4FB !important;
        color: {NAVY} !important;
    }}
    div[data-testid="stButtonGroup"] button[aria-checked="true"],
    div[data-testid="stButtonGroup"] button[aria-pressed="true"],
    button[data-testid="stBaseButton-segmented_controlActive"],
    button[kind="segmented_controlActive"] {{
        background: #EEF2FF !important;
        border: 1.5px solid {ROYAL} !important;
        color: {ROYAL} !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stButtonGroup"] button[aria-checked="true"] p,
    div[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
    button[data-testid="stBaseButton-segmented_controlActive"] p,
    button[kind="segmented_controlActive"] p {{
        color: {ROYAL} !important;
        font-weight: 600 !important;
    }}
    /* 5. Kartu Kontainer Streamlit */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: #FFFFFF !important;
        border: 1px solid {BORDER} !important;
        border-radius: 14px !important;
    }}
    /* Judul Halaman */
    .page-title {{
        font-size: 1.85rem;
        font-weight: 700;
        color: {NAVY};
        margin: 0.2rem 0 0.15rem 0;
        letter-spacing: -0.02em;
    }}
    .page-sub {{
        font-size: 0.92rem;
        color: {MUTED};
        margin-bottom: 0.95rem;
    }}
    .section-title {{
        font-size: 1.08rem;
        font-weight: 700;
        color: {NAVY};
        margin: 0.15rem 0 0.05rem 0;
    }}
    .section-sub {{
        font-size: 0.82rem;
        color: {MUTED};
        margin-bottom: 0.25rem;
    }}
    /* Kartu Putih */
    .delivo-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1rem 1.2rem;
        height: 100%;
    }}
    .card-label {{
        font-size: 0.82rem;
        font-weight: 500;
        color: #475569;
        margin-bottom: 0.35rem;
    }}
    .card-value {{
        font-size: 1.8rem;
        font-weight: 700;
        color: {NAVY};
        line-height: 1.15;
        margin-bottom: 0.5rem;
    }}
    .card-caption {{
        font-size: 0.79rem;
        color: {MUTED};
        margin-top: 0.35rem;
    }}
    .chart-meta {{
        font-size: 0.78rem;
        color: {MUTED};
        margin: -0.15rem 0 0.25rem 0;
    }}
    .pill {{
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
    }}
    .info-banner {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-left: 4px solid {ROYAL};
        border-radius: 12px;
        padding: 0.8rem 1.1rem;
        font-size: 0.88rem;
        color: {NAVY};
        margin-top: 0.6rem;
    }}
    .action-note {{
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 500;
        margin-top: 0.65rem;
    }}
    .brand-wordmark {{
        font-size: 1.75rem;
        font-weight: 800;
        color: {ROYAL};
        letter-spacing: 0.02em;
        line-height: 1;
    }}
    .brand-tagline {{
        font-size: 0.72rem;
        color: {ROYAL};
        opacity: 0.85;
        margin-bottom: 1.1rem;
    }}
    .dataset-pill {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 0.55rem 0.7rem;
        font-size: 0.8rem;
        color: {NAVY};
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.9rem;
    }}
    .rec-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 0.4rem;
    }}
    @media (max-width: 900px) {{
        .rec-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    .rec-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 1.25rem 1.35rem;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .rec-eyebrow {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {ROYAL};
        margin-bottom: 0.55rem;
    }}
    .rec-metric {{
        font-size: 1.75rem;
        font-weight: 700;
        color: {NAVY};
        line-height: 1.15;
        letter-spacing: -0.02em;
        margin-bottom: 0.6rem;
    }}
    .rec-facts {{
        font-size: 0.82rem;
        line-height: 1.55;
        color: #475569;
        margin-bottom: 1rem;
    }}
    .rec-action {{
        border-top: 1px solid #EEF2F9;
        padding-top: 0.85rem;
        font-size: 0.86rem;
        line-height: 1.5;
        color: {NAVY};
        font-weight: 500;
    }}
    .proj-bar {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 1rem 1.35rem;
        margin-top: 1rem;
        display: grid;
        grid-template-columns: 1.4fr repeat(3, 1fr);
        gap: 1rem;
        align-items: center;
    }}
    @media (max-width: 900px) {{
        .proj-bar {{
            grid-template-columns: 1fr 1fr;
        }}
    }}
    .proj-label {{
        font-size: 0.74rem;
        color: {MUTED};
        margin-bottom: 0.15rem;
    }}
    .proj-val {{
        font-size: 0.96rem;
        font-weight: 700;
        color: {NAVY};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# Konstanta hari dan bulan (independen dari locale OS)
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


# Helper format dan grafik
def fmt_id(value: float, decimals: int = 2) -> str:
    s = f"{value:,.{decimals}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def tgl_id(dt: pd.Timestamp) -> str:
    return f"{dt.day} {BULAN_ID[dt.month]} {dt.year}"


def tgl_short(dt: pd.Timestamp) -> str:
    return f"{dt.day} {BULAN_ID[dt.month]}"


def build_tick_subset(dt_series: pd.Series, max_ticks: int = 10):
    """Menentukan titik label sumbu X yang merata dan tidak bertumpuk."""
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


def kpi_card_html(label: str, value: str, badge_text: str, bg=BLUE_BG, txt=BLUE_TXT) -> str:
    return (
        f'<div class="delivo-card">'
        f'  <div class="card-label">{label}</div>'
        f'  <div class="card-value">{value}</div>'
        f'  <span class="pill" style="background:{bg};color:{txt};">{badge_text}</span>'
        f'</div>'
    )


def build_trend_figure(
    df_plot: pd.DataFrame,
    y_series: pd.Series,
    y_title: str,
    unit_fmt_fn,
    avg_fmt_fn=None,
    kind: str = "area",
    color: str = ROYAL,
    decimals: int = 1,
    height: int = 290,
    max_ticks: int = 10,
) -> tuple[go.Figure, str]:
    """Grafik tren harian dengan sumbu X/Y, garis rata-rata, dan hover Indonesia."""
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
        bar_colors = [ORANGE if sun else color for sun in is_sunday]
        fig.add_trace(
            go.Bar(
                x=df_p["tanggal"],
                y=y_clean,
                marker_color=bar_colors,
                marker_line_width=0,
                text=["" if (not show_bar_labels or pd.isna(v)) else fmt_id(float(v), 0) for v in y_clean],
                textposition="outside",
                textfont=dict(size=10, color=NAVY),
                customdata=custom,
                hovertemplate="<b>%{customdata[0]}</b><br>" + y_title + ": %{customdata[1]}<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=color, name="Sen–Sab"))
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=ORANGE, name="Minggu"))
    else:
        fill_color = "rgba(40,47,142,0.12)" if color == ROYAL else "rgba(100,116,139,0.14)"
        fig.add_trace(
            go.Scatter(
                x=df_p["tanggal"],
                y=y_clean,
                mode="lines+markers" if show_markers else "lines",
                line=dict(color=color, width=2.2, shape="linear"),
                marker=dict(size=6, color="#FFFFFF", line=dict(color=color, width=2)),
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
            line_color=SLATE if kind == "bar" else ORANGE,
            line_width=1.4,
            annotation_text=f"Rata-rata: {fmt_id(avg_val, decimals)}",
            annotation_position="top right",
            annotation_font=dict(size=10, color="#475569"),
            annotation_bgcolor="rgba(255,255,255,0.88)",
        )
        if kind != "bar":
            fig.add_trace(
                go.Scatter(
                    x=[df_p["tanggal"].iloc[idx_max]],
                    y=[val_max],
                    mode="markers",
                    marker=dict(size=9, color=ORANGE, line=dict(color="#FFFFFF", width=2)),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        y_top = val_max * (1.28 if show_bar_labels else 1.24)
    else:
        stats_line = "Data tidak tersedia untuk rentang ini."
        y_top = 1.0

    fig.update_layout(
        height=height,
        margin=dict(l=12, r=18, t=30 if kind == "bar" else 16, b=12),
        bargap=0.28,
        separators=",.",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color=NAVY, size=11),
        xaxis=dict(
            title=dict(text="Tanggal", font=dict(size=12, color="#475569")),
            tickvals=tickvals,
            ticktext=ticktext,
            tickfont=dict(size=11, color="#475569"),
            showline=True,
            linecolor="#CBD5E1",
            linewidth=1,
            showgrid=False,
            ticks="outside",
            tickcolor="#CBD5E1",
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=12, color="#475569")),
            tickfont=dict(size=11, color="#475569"),
            showline=True,
            linecolor="#CBD5E1",
            linewidth=1,
            gridcolor="#EEF2F9",
            range=[0, max(y_top, 1.0)],
            ticks="outside",
            tickcolor="#CBD5E1",
            zeroline=True,
            zerolinecolor="#CBD5E1",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        hovermode="x unified",
    )
    return fig, stats_line


def build_acf_pacf_figure(series: pd.Series, kind: str = "ACF", nlags: int = 21, height: int = 270) -> go.Figure:
    """Plot ACF atau PACF dengan batas signifikansi 95% dan sorotan lag musiman kelipatan 7."""
    s = series.dropna().astype(float)
    n = len(s)
    max_lags = min(nlags, max(1, n // 2 - 1))
    if kind == "ACF":
        vals = acf(s, nlags=max_lags, fft=False)[1:]
    else:
        vals = pacf(s, nlags=max_lags, method="ywm")[1:]
    lags = list(range(1, len(vals) + 1))
    ci = 1.96 / np.sqrt(n) if n > 0 else 0.0
    bar_colors = [ORANGE if (lg % 7 == 0) else ROYAL for lg in lags]

    fig = go.Figure()
    fig.add_hrect(
        y0=-ci, y1=ci,
        fillcolor="rgba(40,47,142,0.08)",
        line_width=0,
    )
    fig.add_hline(y=ci, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig.add_hline(y=-ci, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig.add_trace(
        go.Bar(
            x=lags,
            y=vals,
            width=0.32,
            marker_color=bar_colors,
            marker_line_width=0,
            hovertemplate="Lag %{x}: %{y:.3f}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=ROYAL, name="Lag biasa"))
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=ORANGE, name="Lag musiman (7, 14, 21)"))
    y_lim = max(1.05, float(np.max(np.abs(vals))) * 1.15) if len(vals) > 0 else 1.05
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=14, t=28, b=10),
        separators=",.",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color=NAVY, size=11),
        xaxis=dict(
            title=dict(text="Lag", font=dict(size=11, color="#475569")),
            dtick=1 if max_lags <= 14 else 2,
            showline=True,
            linecolor="#CBD5E1",
            ticks="outside",
            tickcolor="#CBD5E1",
        ),
        yaxis=dict(
            title=dict(text=kind, font=dict(size=11, color="#475569")),
            range=[-y_lim, y_lim],
            gridcolor="#EEF2F9",
            showline=True,
            linecolor="#CBD5E1",
            zeroline=True,
            zerolinecolor="#94A3B8",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
    )
    return fig


def courier_selector(key_suffix: str) -> str:
    options = ["Semua Ekspedisi", "Lion", "WAHANA", "JNE", "JNT", "TIKI"]
    if hasattr(st, "segmented_control"):
        selected = st.segmented_control(
            "Filter ekspedisi",
            options,
            default=st.session_state.get("kurir_aktif", "Semua Ekspedisi"),
            label_visibility="collapsed",
            key=f"seg_{key_suffix}",
        )
        return selected if selected else "Semua Ekspedisi"
    return st.radio(
        "Filter ekspedisi",
        options,
        index=options.index(st.session_state.get("kurir_aktif", "Semua Ekspedisi")),
        horizontal=True,
        label_visibility="collapsed",
        key=f"rad_{key_suffix}",
    )


def range_selector(n_days: int, key_suffix: str) -> int:
    lbl_all = f"Semua ({n_days} Hr)"
    options = ["20 Hari", "30 Hari", lbl_all]
    if hasattr(st, "segmented_control"):
        selected = st.segmented_control(
            "Rentang waktu",
            options,
            default="20 Hari",
            label_visibility="collapsed",
            key=f"rng_{key_suffix}",
        )
        choice = selected if selected else "20 Hari"
    else:
        choice = st.radio(
            "Rentang waktu",
            options,
            index=0,
            horizontal=True,
            label_visibility="collapsed",
            key=f"rng_rad_{key_suffix}",
        )
    if choice == "20 Hari":
        return min(20, n_days)
    if choice == "30 Hari":
        return min(30, n_days)
    return n_days


# Load dataset
@st.cache_data
def load_data(file_source) -> pd.DataFrame:
    df = pd.read_csv(file_source)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").reset_index(drop=True)
    if "is_holiday" not in df.columns:
        df["is_holiday"] = 0
    if "is_payday" not in df.columns:
        df["is_payday"] = df["tanggal"].dt.day.isin([25, 26, 27, 28, 29, 30, 31, 1, 2]).astype(int)
    df["nama_hari_id"] = df["tanggal"].dt.dayofweek.map(HARI_ID)
    df["hari_singkat"] = df["tanggal"].dt.dayofweek.map(dict(enumerate(HARI_SHORT)))
    df["kategori_tgl"] = np.where(
        df["is_holiday"] == 1,
        "Libur Nasional",
        np.where(df["is_payday"] == 1, "Payday (Tgl 25–2)", "Normal (Tgl 3–24)"),
    )
    return df


# Pemodelan
@st.cache_data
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
    pvals_map = {}
    for name, order, sorder in candidates:
        res = SARIMAX(
            y_train,
            order=order,
            seasonal_order=sorder,
            enforce_stationarity=True,
            enforce_invertibility=True,
        ).fit(disp=False)
        sig_flags = []
        clean_pvals = {}
        for param_name, pval in res.pvalues.items():
            if param_name == "sigma2":
                continue
            val = float(res.params[param_name])
            p_use = float(pval) if not pd.isna(pval) else np.nan
            # Di batas invertibilitas (|theta| >= 0.99), uji Wald di statsmodels
            # mengalami degenerasi Hessian; gunakan Likelihood Ratio Test (LRT).
            if abs(val) >= 0.99 and (np.isnan(p_use) or p_use >= 0.05):
                null_order, null_sorder = order, sorder
                if param_name.startswith("ma.S") and sorder[2] > 0:
                    null_sorder = (sorder[0], sorder[1], sorder[2] - 1, sorder[3])
                elif param_name.startswith("ma.L") and order[2] > 0:
                    null_order = (order[0], order[1], order[2] - 1)
                if (null_order, null_sorder) != (order, sorder):
                    res_null = SARIMAX(
                        y_train,
                        order=null_order,
                        seasonal_order=null_sorder,
                        enforce_stationarity=True,
                        enforce_invertibility=True,
                    ).fit(disp=False)
                    lr_stat = max(0.0, 2.0 * (float(res.llf) - float(res_null.llf)))
                    p_use = float(stats.chi2.sf(lr_stat, df=1))
            clean_pvals[param_name] = p_use
            status = "sig." if (not np.isnan(p_use) and p_use < 0.05) else "tdk sig."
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
        pvals_map[name] = clean_pvals
    table = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    best_name = table.loc[0, "Model"]
    return table, best_name, fitted_map[best_name], pvals_map[best_name]


@st.cache_data
def run_holdout_eval(y_values: tuple, is_omzet: bool = False):
    """Evaluasi out-of-sample pada 20% data terakhir menggunakan split 80/20."""
    y = pd.Series(y_values, dtype=float)
    train_n = int(np.floor(0.8 * len(y)))
    y_tr, y_te = y.iloc[:train_n], y.iloc[train_n:]
    steps = len(y_te)

    sorder = (1, 1, 1, 7) if is_omzet else (0, 1, 1, 7)
    model = SARIMAX(y_tr, order=(0, 0, 0), seasonal_order=sorder).fit(disp=False)
    pred = np.maximum(0, model.get_forecast(steps=steps).predicted_mean.values)

    actual = y_te.values
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    wape = float(np.sum(np.abs(err)) / np.sum(actual) * 100) if np.sum(actual) > 0 else np.nan
    return train_n, pred, mae, rmse, wape




# Sidebar
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset_harian_delivo.csv"
LOGO_PATH = BASE_DIR / "Logo DELIVO.png"
if not LOGO_PATH.exists():
    LOGO_PATH = BASE_DIR / "logo_delivo.png"

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.markdown(
            '<div class="brand-wordmark">DELIVO</div>'
            '<div class="brand-tagline">satu pintu untuk semua</div>',
            unsafe_allow_html=True,
        )

    st.markdown("**Pengaturan Model**")
    horizon = st.slider("Horizon ramalan (hari)", min_value=7, max_value=30, value=14, step=1)

    st.markdown("<div style='font-size:0.82rem;font-weight:600;margin-top:0.8rem;margin-bottom:0.3rem;'>Dataset aktif</div>", unsafe_allow_html=True)
    if DATA_PATH.exists():
        df_source = DATA_PATH
        st.markdown(
            '<div class="dataset-pill"><span>dataset_harian_delivo.csv</span>'
            '<span style="color:#16A34A;font-weight:700;">Aktif</span></div>',
            unsafe_allow_html=True,
        )
    else:
        uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"], label_visibility="collapsed")
        if uploaded is None:
            st.warning("Letakkan `dataset_harian_delivo.csv` di folder yang sama dengan `adw_app.py`, atau unggah di atas.")
            st.stop()
        df_source = uploaded
        st.markdown(
            f'<div class="dataset-pill"><span>{uploaded.name}</span>'
            '<span style="color:#16A34A;font-weight:700;">Aktif</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div style='font-size:0.74rem;color:#64748B;margin-top:1.4rem;'>"
        "Kelompok ADW, Sains Data SDT 5 (2026)"
        "</div>",
        unsafe_allow_html=True,
    )

df = load_data(df_source)
n_days = len(df)
min_dt, max_dt = df["tanggal"].min(), df["tanggal"].max()
periode_str = f"{tgl_id(min_dt)}–{tgl_id(max_dt)}"

# Metrik inti global untuk Tab 1 dan Tab 4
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

# Dekomposisi mingguan untuk indeks musiman harian
decomp = seasonal_decompose(df["total_resi"].astype(float), model="additive", period=7)
df_dec = df[["tanggal", "nama_hari_id"]].copy()
df_dec["seasonal"] = decomp.seasonal.values
sunday_idx = float(df_dec.loc[df_dec["nama_hari_id"] == "Minggu", "seasonal"].mean())
friday_idx = float(df_dec.loc[df_dec["nama_hari_id"] == "Jumat", "seasonal"].mean())
tuesday_idx = float(df_dec.loc[df_dec["nama_hari_id"] == "Selasa", "seasonal"].mean())
sunday_mean = float(df.loc[df["nama_hari_id"] == "Minggu", "total_resi"].mean())

# Fit model global SARIMA(0,0,0)(0,1,1)7 resi dan SARIMA omzet
model_resi_global = SARIMAX(df["total_resi"].astype(float), order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
model_omz_global = SARIMAX(df["omzet_juta"].astype(float), order=(0, 0, 0), seasonal_order=(1, 1, 1, 7)).fit(disp=False)

future_dates = pd.date_range(start=max_dt + pd.Timedelta(days=1), periods=horizon, freq="D")
fc_resi_g = model_resi_global.get_forecast(steps=horizon)
fc_omz_g = model_omz_global.get_forecast(steps=horizon)
pred_resi_g_sum = float(np.maximum(0, fc_resi_g.predicted_mean.values).sum())
pred_omz_g_sum = float(np.maximum(0, fc_omz_g.predicted_mean.values).sum())

# Navigasi tab
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Deskripsi Data",
        "Uji Stasioner & Model",
        "Hasil & Uji Peramalan",
        "Rekomendasi",
    ]
)

# Tab 1: Deskripsi Data
with tab1:
    st.markdown('<div class="page-title">Deskripsi Data</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Multi-Ekspedisi Solo · 5 Ekspedisi · Data {n_days} Hari ({periode_str})</div>', unsafe_allow_html=True)

    kurir_t1 = courier_selector("t1")
    st.session_state["kurir_aktif"] = kurir_t1

    if kurir_t1 == "Semua Ekspedisi":
        s_resi = df["total_resi"].astype(float)
        s_omz = df["omzet_juta"].astype(float)
        val_resi = fmt_id(s_resi.sum(), 0)
        badge_resi = f"Rata-rata {fmt_id(s_resi.mean(), 1)}/hr"
        val_omz = f"Rp {fmt_id(s_omz.sum(), 2)} Jt"
        badge_omz = f"Lion {fmt_id(lion_share, 1)}%"
        if "total_berat_kg" in df.columns:
            s_m3 = df["total_berat_kg"].astype(float)
            val_m3 = f"{fmt_id(s_m3.mean(), 1)} kg/hr"
            badge_m3 = f"Median {fmt_id(s_m3.median(), 1)} kg/hr"
        else:
            s_m3 = pd.Series(np.nan, index=df.index)
            val_m3 = "-"
            badge_m3 = "Data berat tidak tersedia"
        lbl3 = "Rata-rata Berat"
        chart3_title = "Tren Harian Berat Kiriman"
        chart3_y = "Berat (kg)"
        chart3_fmt = lambda v: f"{fmt_id(v, 1)} kg"
        chart3_dec = 1
    else:
        s_resi = df[f"resi_{kurir_t1}"].astype(float)
        s_omz = df[f"omzet_{kurir_t1}"].astype(float) / 1e6
        val_resi = fmt_id(s_resi.sum(), 0)
        badge_resi = f"Porsi {fmt_id(s_resi.sum() / tot_resi_all * 100, 1)}%"
        val_omz = f"Rp {fmt_id(s_omz.sum(), 2)} Jt"
        badge_omz = f"Porsi {fmt_id(s_omz.sum() / tot_omz_all * 100, 1)}%"
        avg_per_resi = (s_omz.sum() * 1e6 / s_resi.sum()) if s_resi.sum() > 0 else 0.0
        val_m3 = f"Rp {fmt_id(avg_per_resi / 1000, 1)} Rb"
        badge_m3 = "Rata-rata omzet/resi"
        s_m3_arr = np.divide(
            s_omz.to_numpy() * 1e6,
            s_resi.to_numpy(),
            out=np.full(len(s_resi), np.nan, dtype=float),
            where=s_resi.to_numpy() > 0,
        ) / 1000.0
        s_m3 = pd.Series(s_m3_arr, index=df.index)
        lbl3 = "Nilai per Resi"
        chart3_title = f"Tren Harian Nilai per Resi ({kurir_t1})"
        chart3_y = "Omzet / Resi (Rp Rb)"
        chart3_fmt = lambda v: f"Rp {fmt_id(v, 1)} Rb"
        chart3_dec = 1

    # Baris 1: Kartu KPI
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(kpi_card_html(f"Total Resi ({n_days} Hr)", val_resi, badge_resi), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card_html(f"Total Omzet ({n_days} Hr)", val_omz, badge_omz), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card_html(lbl3, val_m3, badge_m3, bg="#EEF2F9", txt="#475569"), unsafe_allow_html=True)

    # Baris 2: Grafik Tren Harian
    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    hdr_tl, hdr_tr = st.columns([2.2, 1.3])
    with hdr_tl:
        st.markdown(
            f'<div class="section-title">Tren Harian ({kurir_t1})</div>',
            unsafe_allow_html=True,
        )
    with hdr_tr:
        win_n = range_selector(n_days, "t1")

    df_win = df.tail(win_n)
    win_start = tgl_id(df_win["tanggal"].min())
    win_end = tgl_id(df_win["tanggal"].max())
    st.markdown(
        f'<div class="section-sub">{win_n} hari terakhir ({win_start}–{win_end})</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(f"**Tren Harian Jumlah Resi ({kurir_t1})**")
        fig_resi, stat_resi = build_trend_figure(
            df_win,
            s_resi.tail(win_n),
            y_title="Jumlah Resi",
            unit_fmt_fn=lambda v: f"{fmt_id(v, 0)} resi",
            avg_fmt_fn=lambda v: f"{fmt_id(v, 1)} resi",
            kind="bar",
            color=ROYAL,
            decimals=1,
            height=300,
            max_ticks=12 if win_n <= 30 else 10,
        )
        st.markdown(f'<div class="chart-meta">{stat_resi}</div>', unsafe_allow_html=True)
        st.plotly_chart(fig_resi, use_container_width=True, key="chart_t1_resi")

    col_t2, col_t3 = st.columns(2)
    with col_t2:
        with st.container(border=True):
            st.markdown(f"**Tren Harian Omzet ({kurir_t1})**")
            fig_omz, stat_omz = build_trend_figure(
                df_win,
                s_omz.tail(win_n),
                y_title="Omzet (Rp Juta)",
                unit_fmt_fn=lambda v: f"Rp {fmt_id(v, 2)} Jt",
                kind="area",
                color=ROYAL,
                decimals=2,
                height=290,
                max_ticks=6,
            )
            st.markdown(f'<div class="chart-meta">{stat_omz}</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_omz, use_container_width=True, key="chart_t1_omz")

    with col_t3:
        with st.container(border=True):
            st.markdown(f"**{chart3_title}**")
            fig_m3, stat_m3 = build_trend_figure(
                df_win,
                s_m3.tail(win_n),
                y_title=chart3_y,
                unit_fmt_fn=chart3_fmt,
                kind="area",
                color=SLATE,
                decimals=chart3_dec,
                height=290,
                max_ticks=6,
            )
            st.markdown(f'<div class="chart-meta">{stat_m3}</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_m3, use_container_width=True, key="chart_t1_m3")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)

    with col_l:
        with st.container(border=True):
            st.markdown("**Volume Resi vs Omzet per Ekspedisi**")
            fig_bar = go.Figure()
            fig_bar.add_trace(
                go.Bar(
                    x=kurir_summary["Kurir"],
                    y=kurir_summary["Resi"],
                    name="Resi",
                    marker_color=ROYAL,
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
                    marker_color=ORANGE,
                    text=[fmt_id(v, 2) for v in kurir_summary["Omzet_Jt"]],
                    textposition="outside",
                    yaxis="y2",
                    offsetgroup=1,
                )
            )
            fig_bar.update_layout(
                barmode="group",
                height=330,
                margin=dict(l=10, r=10, t=22, b=10),
                separators=",.",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", color=NAVY),
                xaxis=dict(title="Ekspedisi", showline=True, linecolor="#CBD5E1"),
                yaxis=dict(title=dict(text="Resi", font=dict(color=ROYAL)), gridcolor="#EEF2F9", showline=True, linecolor="#CBD5E1"),
                yaxis2=dict(
                    title=dict(text="Omzet (Rp Jt)", font=dict(color=ORANGE)),
                    overlaying="y",
                    side="right",
                    showgrid=False,
                    showline=True,
                    linecolor="#CBD5E1",
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        with st.container(border=True):
            st.markdown(f"**Pola Mingguan Volume Resi ({kurir_t1})**")
            fig_box = go.Figure()
            for day in HARI_SHORT:
                vals = df.loc[df["hari_singkat"] == day, "total_resi" if kurir_t1 == "Semua Ekspedisi" else f"resi_{kurir_t1}"]
                fig_box.add_trace(
                    go.Box(
                        y=vals,
                        name=day,
                        marker_color=ROYAL,
                        fillcolor=ROYAL,
                        line=dict(color=NAVY, width=1.4),
                        boxmean=False,
                    )
                )
            fig_box.update_layout(
                height=330,
                margin=dict(l=10, r=10, t=22, b=10),
                separators=",.",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", color=NAVY),
                xaxis=dict(title="Hari", showline=True, linecolor="#CBD5E1"),
                yaxis=dict(title="Resi / Hari", gridcolor="#EEF2F9", showline=True, linecolor="#CBD5E1"),
                showlegend=False,
            )
            st.plotly_chart(fig_box, use_container_width=True)


# Tab 2: Uji Stasioner & Model
with tab2:
    train_n = int(np.floor(0.8 * n_days))
    y_train = df["total_resi"].astype(float).iloc[:train_n]

    st.markdown('<div class="page-title">Uji Stasioner & Model</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-sub">Data Latih {train_n} Hari (80%) · Uji ADF, Seleksi SARIMA & Uji Asumsi Residual</div>',
        unsafe_allow_html=True,
    )

    adf_lvl = adfuller(y_train, maxlag=4, autolag=None)
    y_diff7 = y_train.diff(7).dropna()
    adf_s7 = adfuller(y_diff7, maxlag=4, autolag=None)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st_lbl = "Stasioner" if adf_lvl[1] < 0.05 else "Non-Stasioner"
        st_bg, st_tx = (GREEN_BG, GREEN_TXT) if adf_lvl[1] < 0.05 else (ROSE_BG, ROSE_TXT)
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div class="card-label"><strong>Uji ADF: Data Level</strong></div>'
            f'  <div class="card-value" style="font-size:1.55rem;">p = {fmt_id(adf_lvl[1], 4)} '
            f'    <span class="pill" style="background:{st_bg};color:{st_tx};vertical-align:middle;">{st_lbl}</span>'
            f'  </div>'
            f'  <div class="card-caption">Statistik ADF = {fmt_id(adf_lvl[0], 3)} · Pola musiman tetap diperiksa pada lag 7, 14, 21.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_a2:
        st_lbl2 = "Stasioner" if adf_s7[1] < 0.05 else "Non-Stasioner"
        st_bg2, st_tx2 = (GREEN_BG, GREEN_TXT) if adf_s7[1] < 0.05 else (ROSE_BG, ROSE_TXT)
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div class="card-label"><strong>Uji ADF: Diff Musiman (D=1, s=7)</strong></div>'
            f'  <div class="card-value" style="font-size:1.55rem;">p = {fmt_id(adf_s7[1], 4)} '
            f'    <span class="pill" style="background:{st_bg2};color:{st_tx2};vertical-align:middle;">{st_lbl2}</span>'
            f'  </div>'
            f'  <div class="card-caption">Statistik ADF = {fmt_id(adf_s7[0], 3)} · Autokorelasi musiman mingguan tertangani.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        acf_hdr_l, acf_hdr_r = st.columns([2.2, 1.5])
        with acf_hdr_l:
            st.markdown("**Plot ACF dan PACF (Identifikasi Orde)**")
        with acf_hdr_r:
            acf_mode = st.radio(
                "Data ACF/PACF",
                ["Diff Musiman (D=1, s=7)", "Data Level"],
                horizontal=True,
                label_visibility="collapsed",
                key="toggle_acf_mode",
            )
        series_acf = y_diff7 if acf_mode.startswith("Diff") else y_train
        c_acf, c_pacf = st.columns(2)
        with c_acf:
            st.plotly_chart(
                build_acf_pacf_figure(series_acf, kind="ACF", nlags=21, height=270),
                use_container_width=True,
                key="chart_t2_acf",
            )
        with c_pacf:
            st.plotly_chart(
                build_acf_pacf_figure(series_acf, kind="PACF", nlags=21, height=270),
                use_container_width=True,
                key="chart_t2_pacf",
            )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    kandidat_df, best_name, best_res, best_pvals = run_model_selection(tuple(y_train.values.tolist()))

    with st.container(border=True):
        st.markdown("**Perbandingan Kandidat Model SARIMA**")

        def highlight_best(row):
            if row["Model"] == best_name:
                return [f"background-color: #EEF2FF; font-weight: 600; color: {NAVY};"] * len(row)
            return [""] * len(row)

        styled = (
            kandidat_df.style
            .apply(highlight_best, axis=1)
            .format({"AIC": lambda v: fmt_id(v, 2), "BIC": lambda v: fmt_id(v, 2)})
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)

    # Uji asumsi residual model terbaik
    resid = pd.Series(best_res.resid).iloc[7:].dropna()
    sh_stat, sh_p = stats.shapiro(resid)
    lb_df = acorr_ljungbox(resid, lags=[7], return_df=True)
    lb_p = float(lb_df["lb_pvalue"].iloc[0])
    arch_stat, arch_p, _, _ = het_arch(resid, nlags=1)

    param_summary = ", ".join(
        f"{p} = {fmt_id(float(best_res.params[p]), 2)} "
        f"(p {'< 0,0001' if best_pvals.get(p, 1.0) < 0.0001 else '= ' + fmt_id(best_pvals.get(p, float(best_res.pvalues[p])), 4)})"
        for p in best_res.params.index if p != "sigma2"
    )
    st.markdown(
        f"<div style='font-size:0.88rem;font-weight:600;color:{NAVY};margin:0.85rem 0 0.4rem 0;'>"
        f"Uji Asumsi Residual ({best_name} · {param_summary})"
        f"</div>",
        unsafe_allow_html=True,
    )
    d1, d2, d3 = st.columns(3)
    diag_items = [
        (d1, "Normalitas (Shapiro-Wilk)", sh_p, "Normal", "Tidak Normal"),
        (d2, "White Noise (Ljung-Box lag 7)", lb_p, "Lolos", "Autokorelasi"),
        (d3, "Homoskedastis (ARCH-LM lag 1)", arch_p, "Lolos", "Heteroskedastis"),
    ]
    for col, title, pval, ok_lbl, fail_lbl in diag_items:
        ok = pval > 0.05
        with col:
            st.markdown(
                kpi_card_html(
                    title,
                    f"p = {fmt_id(pval, 4)}",
                    ok_lbl if ok else fail_lbl,
                    bg=GREEN_BG if ok else ROSE_BG,
                    txt=GREEN_TXT if ok else ROSE_TXT,
                ),
                unsafe_allow_html=True,
            )

# Tab 3: Hasil & Uji Peramalan
with tab3:
    st.markdown('<div class="page-title">Hasil & Uji Peramalan</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-sub">Multi-Ekspedisi Solo · 5 Ekspedisi · Data {n_days} Hari ({periode_str}) · SARIMA(0,0,0)(0,1,1)7</div>',
        unsafe_allow_html=True,
    )

    kurir_t3 = courier_selector("t3")
    st.session_state["kurir_aktif"] = kurir_t3

    if kurir_t3 == "Semua Ekspedisi":
        y_resi = df["total_resi"].astype(float)
        y_omz = df["omzet_juta"].astype(float)
        m_resi = model_resi_global
        m_omz = model_omz_global
        fc_r = m_resi.get_forecast(steps=horizon)
        fc_o = m_omz.get_forecast(steps=horizon)
    else:
        y_resi = df[f"resi_{kurir_t3}"].astype(float)
        y_omz = df[f"omzet_{kurir_t3}"].astype(float) / 1e6
        m_resi = SARIMAX(y_resi, order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        m_omz = SARIMAX(y_omz, order=(0, 0, 0), seasonal_order=(1, 1, 1, 7)).fit(disp=False)
        fc_r = m_resi.get_forecast(steps=horizon)
        fc_o = m_omz.get_forecast(steps=horizon)

    r_mean = np.maximum(0, fc_r.predicted_mean.values)
    r_ci = fc_r.conf_int(alpha=0.05)
    r_low, r_high = np.maximum(0, r_ci.iloc[:, 0].values), np.maximum(0, r_ci.iloc[:, 1].values)

    o_mean = np.maximum(0, fc_o.predicted_mean.values)
    o_ci = fc_o.conf_int(alpha=0.05)
    o_low, o_high = np.maximum(0, o_ci.iloc[:, 0].values), np.maximum(0, o_ci.iloc[:, 1].values)

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(kpi_card_html(f"Proyeksi Resi ({horizon} Hr)", fmt_id(r_mean.sum(), 1), "SARIMA Resi"), unsafe_allow_html=True)
    with k2:
        st.markdown(kpi_card_html(f"Proyeksi Omzet ({horizon} Hr)", f"Rp {fmt_id(o_mean.sum(), 2)} Jt", "SARIMA Omzet"), unsafe_allow_html=True)
    with k3:
        st.markdown(kpi_card_html("Total Data Historis", f"{fmt_id(y_resi.sum(), 0)} resi", f"Rp {fmt_id(y_omz.sum(), 2)} Jt", bg="#EEF2F9", txt="#475569"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3, 1])
        with hdr_l:
            st.markdown(f"**Ramalan Harian {horizon} Hari ke Depan**")
            st.caption(
                f"Prediksi SARIMA(0,0,0)(0,1,1)7 · Interval kepercayaan 95% "
                f"({tgl_id(future_dates[0])}–{tgl_id(future_dates[-1])})"
            )
        with hdr_r:
            mode = st.radio("Metrik", ["Resi", "Omzet"], horizontal=True, label_visibility="collapsed", key="toggle_metrik")

        if mode == "Resi":
            hist_vals, f_vals, f_low, f_high, y_title = y_resi, r_mean, r_low, r_high, "Resi / Hari"
            avg_normal = float(df.loc[df["nama_hari_id"] != "Minggu",
                                      "total_resi" if kurir_t3 == "Semua Ekspedisi" else f"resi_{kurir_t3}"].mean())
            model_lbl = "Prediksi SARIMA"
        else:
            hist_vals, f_vals, f_low, f_high, y_title = y_omz, o_mean, o_low, o_high, "Omzet (Rp Juta)"
            avg_normal = float(y_omz[df["nama_hari_id"] != "Minggu"].mean())
            model_lbl = "Prediksi SARIMA Omzet"

        all_dates_fc = pd.concat([df["tanggal"], pd.Series(future_dates)], ignore_index=True)
        tv_fc, tt_fc = build_tick_subset(all_dates_fc, max_ticks=11)

        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=df["tanggal"], y=hist_vals,
                mode="lines", name="Aktual",
                line=dict(color=NAVY, width=2),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(f_high) + list(f_low[::-1]),
                fill="toself",
                fillcolor="rgba(40,47,142,0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Interval 95%",
                hoverinfo="skip",
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=future_dates, y=f_vals,
                mode="lines+markers", name=model_lbl,
                line=dict(color=ROYAL, width=2.4),
                marker=dict(size=5, color="#FFFFFF", line=dict(color=ROYAL, width=1.8)),
            )
        )
        fig_fc.add_hline(
            y=avg_normal,
            line_dash="dot",
            line_color=ORANGE,
            line_width=1.8,
            annotation_text=f"Rata-rata Sen–Sab: {fmt_id(avg_normal, 1 if mode == 'Resi' else 2)}",
            annotation_position="top left",
            annotation_font_color=ORANGE,
        )
        fig_fc.add_shape(
            type="line",
            x0=max_dt, x1=max_dt,
            y0=0, y1=1, yref="paper",
            line=dict(dash="dash", color="#94A3B8", width=1.2),
        )
        fig_fc.add_annotation(
            x=max_dt, y=1.02, yref="paper",
            text=tgl_short(max_dt),
            showarrow=False, font=dict(size=11, color=MUTED),
        )
        fig_fc.update_layout(
            height=380,
            margin=dict(l=12, r=16, t=30, b=12),
            separators=",.",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", color=NAVY),
            xaxis=dict(
                title=dict(text="Tanggal", font=dict(size=12, color="#475569")),
                tickvals=tv_fc,
                ticktext=tt_fc,
                showline=True,
                linecolor="#CBD5E1",
                ticks="outside",
                tickcolor="#CBD5E1",
            ),
            yaxis=dict(
                title=dict(text=y_title, font=dict(size=12, color="#475569")),
                gridcolor="#EEF2F9",
                showline=True,
                linecolor="#CBD5E1",
                ticks="outside",
                tickcolor="#CBD5E1",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
            hovermode="x unified",
        )
        st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        is_omz_mode = mode == "Omzet"
        eval_series = y_omz if is_omz_mode else y_resi
        tr_n, test_pred, eval_mae, eval_rmse, eval_wape = run_holdout_eval(
            tuple(eval_series.values.tolist()),
            is_omzet=is_omz_mode,
        )
        test_dates = df["tanggal"].iloc[tr_n:].reset_index(drop=True)
        test_actual = eval_series.iloc[tr_n:].reset_index(drop=True)
        test_n = len(test_dates)
        unit_eval = "Rp Jt" if is_omz_mode else "resi"
        dec_eval = 2 if is_omz_mode else 1
        wape_str = "-" if np.isnan(eval_wape) else f"{fmt_id(eval_wape, 2)}%"

        st.markdown(f"**Evaluasi Data Uji 20% ({kurir_t3} · {mode})**")
        st.markdown(
            f'<div class="chart-meta">'
            f'Latih {tr_n} hari · Uji {test_n} hari ({tgl_id(test_dates.iloc[0])}–{tgl_id(test_dates.iloc[-1])}) · '
            f'MAE: {fmt_id(eval_mae, dec_eval)} {unit_eval} · '
            f'RMSE: {fmt_id(eval_rmse, dec_eval)} {unit_eval} · '
            f'WAPE: {wape_str}'
            f'</div>',
            unsafe_allow_html=True,
        )

        tv_ev, tt_ev = build_tick_subset(test_dates, max_ticks=9)
        fig_eval = go.Figure()
        fig_eval.add_trace(
            go.Scatter(
                x=test_dates,
                y=test_actual,
                mode="lines+markers",
                name="Aktual (Uji)",
                line=dict(color=NAVY, width=2.2),
                marker=dict(size=6, color=NAVY),
            )
        )
        fig_eval.add_trace(
            go.Scatter(
                x=test_dates,
                y=test_pred,
                mode="lines+markers",
                name="Prediksi Model",
                line=dict(color=ORANGE, width=2.2, dash="dash"),
                marker=dict(size=6, color="#FFFFFF", line=dict(color=ORANGE, width=2)),
            )
        )
        fig_eval.update_layout(
            height=290,
            margin=dict(l=12, r=16, t=24, b=12),
            separators=",.",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", color=NAVY, size=11),
            xaxis=dict(
                title=dict(text="Tanggal (Data Uji 20%)", font=dict(size=12, color="#475569")),
                tickvals=tv_ev,
                ticktext=tt_ev,
                showline=True,
                linecolor="#CBD5E1",
                ticks="outside",
                tickcolor="#CBD5E1",
            ),
            yaxis=dict(
                title=dict(text=y_title, font=dict(size=12, color="#475569")),
                gridcolor="#EEF2F9",
                showline=True,
                linecolor="#CBD5E1",
                ticks="outside",
                tickcolor="#CBD5E1",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
            hovermode="x unified",
        )
        st.plotly_chart(fig_eval, use_container_width=True, key="chart_t3_eval")

    with st.expander(f"Tabel Prediksi Harian ({tgl_id(future_dates[0])}–{tgl_id(future_dates[-1])})"):
        fc_table = pd.DataFrame(
            {
                "Tanggal": [tgl_id(d) for d in future_dates],
                "Hari": [HARI_ID[d.dayofweek] for d in future_dates],
                "Prediksi Resi": np.round(r_mean, 1),
                "Batas Bawah 95%": np.round(r_low, 1),
                "Batas Atas 95%": np.round(r_high, 1),
                "Prediksi Omzet (Rp Jt)": np.round(o_mean, 2),
            }
        )
        st.dataframe(fc_table, use_container_width=True, hide_index=True)
        csv_bytes = fc_table.to_csv(index=False).encode("utf-8-sig")
        slug = kurir_t3.lower().replace(" ", "_")
        st.download_button(
            label="Unduh Tabel Prediksi (CSV)",
            data=csv_bytes,
            file_name=f"prediksi_delivo_{slug}_{horizon}hari.csv",
            mime="text/csv",
        )

# Tab 4: Rekomendasi
with tab4:
    st.markdown('<div class="page-title">Rekomendasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Tindak Lanjut Operasional & Kemitraan Ekspedisi Delivo Solo</div>', unsafe_allow_html=True)

    lion_omz = float(kurir_summary.loc[kurir_summary["Kurir"] == "Lion", "Omzet_Jt"].iloc[0])
    lion_resi = int(kurir_summary.loc[kurir_summary["Kurir"] == "Lion", "Resi"].iloc[0])
    wahana_resi = int(kurir_summary.loc[kurir_summary["Kurir"] == "WAHANA", "Resi"].iloc[0])
    lion_resi_share = float(lion_resi / tot_resi_all * 100) if tot_resi_all > 0 else 0.0
    top2_share = wahana_share + lion_resi_share

    fc_g_mean = np.maximum(0, fc_resi_g.predicted_mean.values)
    fc_g_ci = fc_resi_g.conf_int(alpha=0.05)
    fc_g_high = np.maximum(0, fc_g_ci.iloc[:, 1].values)
    ci_half_width = float(np.mean(fc_g_high - fc_g_mean))
    max_upper_95 = float(np.max(fc_g_high))
    _, _, _, _, eval_wape_global = run_holdout_eval(
        tuple(df["total_resi"].astype(float).values.tolist()),
        is_omzet=False,
    )
    wape_global_str = "-" if np.isnan(eval_wape_global) else f"{fmt_id(eval_wape_global, 2)}%"

    st.markdown(
        f"""
        <div class="rec-grid">
          <div class="rec-card">
            <div>
              <div class="rec-eyebrow">01 · Penjadwalan Shift</div>
              <div class="rec-metric">{fmt_id(sunday_idx, 2)} resi</div>
              <div class="rec-facts">
                Indeks musiman tertinggi pada Jumat (+{fmt_id(friday_idx, 2)}) dan Selasa (+{fmt_id(tuesday_idx, 2)}).<br>
                Hari Minggu rata-rata {fmt_id(sunday_mean, 2)} resi/hari.
              </div>
            </div>
            <div class="rec-action">
              Jadwalkan petugas penuh pada Senin sampai Sabtu, terutama Selasa dan Jumat, lalu kurangi petugas pada Minggu.
            </div>
          </div>

          <div class="rec-card">
            <div>
              <div class="rec-eyebrow">02 · Jalur Sortir & Mitra Utama</div>
              <div class="rec-metric">{fmt_id(top2_share, 2)}% volume</div>
              <div class="rec-facts">
                WAHANA menyumbang {fmt_id(wahana_share, 2)}% ({fmt_id(wahana_resi, 0)} resi).<br>
                Lion menyumbang {fmt_id(lion_resi_share, 2)}% ({fmt_id(lion_resi, 0)} resi, Rp {fmt_id(lion_omz, 2)} Jt).
              </div>
            </div>
            <div class="rec-action">
              Sediakan jalur sortir tersendiri untuk WAHANA dan Lion agar antrean mitra lain tidak terhambat.
            </div>
          </div>

          <div class="rec-card">
            <div>
              <div class="rec-eyebrow">03 · Stok Kemasan & Pemodelan</div>
              <div class="rec-metric">±{fmt_id(ci_half_width, 0)} resi</div>
              <div class="rec-facts">
                Batas atas interval 95% mencapai {fmt_id(max_upper_95, 1)} resi/hari.<br>
                WAPE data uji 20% tercatat {wape_global_str}.
              </div>
            </div>
            <div class="rec-action">
              Siapkan cadangan bahan kemasan dengan mengacu pada batas atas interval, dan latih ulang model setiap akhir bulan dengan data terbaru.
            </div>
          </div>
        </div>

        <div class="proj-bar">
          <div>
            <div class="proj-label">Ringkasan Proyeksi ({horizon} Hari)</div>
            <div class="proj-val">{tgl_id(future_dates[0])}–{tgl_id(future_dates[-1])}</div>
          </div>
          <div>
            <div class="proj-label">Proyeksi Volume</div>
            <div class="proj-val">{fmt_id(pred_resi_g_sum, 1)} resi</div>
          </div>
          <div>
            <div class="proj-label">Proyeksi Omzet</div>
            <div class="proj-val">Rp {fmt_id(pred_omz_g_sum, 2)} Jt</div>
          </div>
          <div>
            <div class="proj-label">Model Aktif</div>
            <div class="proj-val">SARIMA(0,0,0)(0,1,1)7</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
