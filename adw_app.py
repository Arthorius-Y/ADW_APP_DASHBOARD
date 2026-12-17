import base64
from io import BytesIO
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
    .brand-logo-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 0.55rem 0.7rem;
        margin-bottom: 1.05rem;
    }}
    .brand-logo-img {{
        width: 100%;
        height: auto;
        display: block;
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




# Path aset & fallback logo DELIVO (base64 agar tetap tampil walau file gambar belum ada)
BASE_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    BASE_DIR / "dataset_final_harian_92hari.csv",
    Path("dataset_final_harian_92hari.csv"),
]
LOGO_CANDIDATES = [
    BASE_DIR / "Logo DELIVO.png",
    BASE_DIR / "logo_delivo.png",
    BASE_DIR / "assets" / "Logo DELIVO.png",
    BASE_DIR / "assets" / "logo_delivo.png",
    Path("Logo DELIVO.png"),
    Path("logo_delivo.png"),
    BASE_DIR / "logo.png",
    Path("logo.png"),
]
EMBEDDED_LOGO_B64 = (
    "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"
    "PZ93uyxy0+VyMZ1eapwJZ2w/SbQXp7GRsnZ0fMXzzJYFdRGzAq+vU/1KbaTnBz65htaHiiG+ZxD9txhUMYEVR2+OtNfvrW+s"
    "5ai4dHDjxs2br7599fob0JyDDtcyIPHrFhGccpqinqAlYvi3Xwa9KqbB8pZ3L6Q3jJnV0eoHnWA1Y3w5OETVhzZZCOoQnEQt"
    "HDYHRZ4OB4xEovpF7ChzEq/goQpDajawUnFRM5IoIptimyMO5zqKy7lQMf4dsLn56sWN13+Lpzc7bmU7ZppO62EOzt8pLR89"
    "xlsvgM7DpaVlJHO7Z2/bSAkDUtVskYU5gaPkRZOcsBxM03HpZN2CP91l4ZsVnGal090YLFtMnaE5QbtxUszGM2vq8KUizUcs"
    "rSrUFZGli3BAT2gjCoiMCgIzjC1/9T83b964ceP1/7Ls45YrVKtVU3MXIhvr9zPm7mEj6CaTRsar9x4/7jaMsx2MykqJoD3D"
    "s/6mBqi8ebHHTNplQZ086uCBn+yyCFpQoYGWBsphGB/OUGdrwO3yfTjhCaYvCzUWeb+QzvMwOxwQ9HjWG7uJPWRVwCbNfn3T"
    "h/NdvNwttExBSRaSptte33vDNc5uHPcf/D0oPqKIPbZLiKGk8UaQxCf6uyykxPhpnZUorDmsv0iG9ueM9B9Y/1f1KSV2ShDh"
    "bH8hWuelhGVGx0fuYDjgXsvfYTivvzkolzd3PUfQMpmQlxf3mNF3r87a4TcoI+ufmuClxr8VHV8kxWL7C00xe/JpDd2K2v/U"
    "G11rknvBVbpTWzOeZokRKh4vFqFEqk+2g+j22ioo8ddfH33vK87f5lCaU7aFsBCx3H0leqkb+X5J+1ENRm3EYpWGyhhTZ3bt"
    "7p348l9ffI8c8o3Xr79fnkNw2JpQ7x07nUvcmv3LevmPPNfUSDlcfrT4Jbjjm6//7/vvXuJdgOkie6fSyjv/5DuPz+EfyAz4"
    "lb9/+ff/5xqPHj/fLPk7JOm7nQL5i3zOP4vIqcUrC09flspo82hubfXa7B3GE/8kHDx6Oj8//6iMKs3c2sb6g1/O5DqpN/gS"
    "Uzn3rvIfGEhqy8sv99HGdR6hgaJq/ed42aE7uWDT+kUuSXjmWdYXMwcapm3uUuyUJLrLS0ubTxYX3QURowHFeUuvWMmZlN9k"
    "NVBfpRolSYaEOOs3Co0ofgmXiaIjKgzklCYjE/CPxBGYiMLpqNw/S2jBWfRnQrXKBJs58FXIDKrYZEYGJxtFbz/LjP9npDJn"
    "hWXmAK041KHubj1BWrO+sfOWXrCSFbsNelG3LIshwpSokUw2RTSyqEDgDrWelcwQxKFJqNl6M+JBVX3HOiba24ScraAQrPUI"
    "QhGI46ywG4FBtVo7RbTDhNyOEeEkkWl30KBY0z6MElGlbWky4Yn1rBg+FNsM4bWhSrVBXy0rm5m+XBXD4dvKO06hJWxsbN27"
    "/nbQwC+LssFAbczItkbIloBa5CrRwN0ortmMElVQgCTcd9Ej6hZH9BTZICyTMMQYhqMRhF0lVOBWz5JEzzZILgtw4GzYUi1/"
    "S2KzTkQNom4TcjJMeMWG0RQZJhImtkWDECy0y1iuN6c/Pi0Obji0KrQKBskIb/OVzqhiCWA0YU1oKnAb4DNSIsARcauuuQ0f"
    "aykC7ikjykTFgltEqwkDcHzNUbNwFv6qaC0vawJljwhHapavDl5WqRBc0hZMSwOFMoAwgK/6cICKqdWV7LR7lk11u5yOi00N"
    "bc323u7LwGRKa8L0GQMrAYITUYlKAEcgsBJZACcbBTgyUYdRHMCK1k40B0apYhSjQ3C4rADOCzQnZFqBI5cr8NnSGFVliG0r"
    "gCMAHMDZhF9QyfA0OMhB1UtzSwcoWrlO661md2pdFdoAp9HIgvUrzQppZJsxBTclODvpxZI90AUB7iAKJghPugalvSZ6dQn7"
    "HDMUNiMCuCKAUzOIcA0erVbz6qxHCCK6bVTAds0UaFLMqjQE8GtABB4Hl6wTKtXzsuCZIjHVrk0JbWDEqc3SUprNzrtuwXi7"
    "wTvaVXopgjQPwyZojaqA01HtXqWLNyzYYdMWDIJ83iGYrkwcQ5Ud7WkQa7TDWBe/YQLOImZW8NnUydme7cHZDnw2n6AsptE7"
    "RC22mKaYMj7sweEu+CNv1/RAOc3Drje1gCcJoTSHPXLHectsJudkwVPk2j/cxOe48xQe3I/Q7dRBCYWr+J0Y99ZJkGfcfyVF"
    "TI+w5y/GSJI4c3MIeabdt/HiOJvNEDMZZfPYOygX06zN/NJKzZ9/OimTqZfKbESYFeHjlUNGftjtpe2ZSU3qBJI9yChTM7WZ"
    "mOV0KzMI05IwU511/KbpTSU6YzONjTr7fw2a6o2jxgzCTGYyk5n83PIPkrySWtt0ucEAAAAASUVORK5CYII="
)


@st.cache_data(show_spinner=False)
def load_logo_b64() -> str:
    """Muat logo dari file lokal jika ada (prioritas resolusi asli), atau pakai fallback tersemat."""
    logo_path = next((p for p in LOGO_CANDIDATES if p.exists()), None)
    if logo_path is not None:
        try:
            from PIL import Image

            img = Image.open(logo_path).convert("RGBA")
            arr = np.array(img)
            non_bg = (arr[:, :, 3] > 20) & ~(
                (arr[:, :, 0] > 245) & (arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
            )
            coords = np.argwhere(non_bg)
            if coords.size > 0:
                y0, x0 = coords.min(axis=0)
                y1, x1 = coords.max(axis=0) + 1
                pad = 6
                img = img.crop(
                    (
                        max(0, x0 - pad),
                        max(0, y0 - pad),
                        min(img.width, x1 + pad),
                        min(img.height, y1 + pad),
                    )
                )
            buf = BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return EMBEDDED_LOGO_B64


# Sidebar
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), Path("dataset_final_harian_92hari.csv"))
LOGO_B64 = load_logo_b64()

with st.sidebar:
    if LOGO_B64:
        st.markdown(
            f'<div class="brand-logo-card">'
            f'<img src="data:image/png;base64,{LOGO_B64}" class="brand-logo-img" alt="Logo DELIVO" />'
            f'</div>',
            unsafe_allow_html=True,
        )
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
            '<div class="dataset-pill"><span>dataset_final_harian_92hari.csv</span>'
            '<span style="color:#16A34A;font-weight:700;">Aktif</span></div>',
            unsafe_allow_html=True,
        )
    else:
        uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"], label_visibility="collapsed")
        if uploaded is None:
            st.warning("Letakkan `dataset_final_harian_92hari.csv` di folder yang sama dengan `adw_app.py`, atau unggah di atas.")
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
    kandidat_df, best_name, best_res = run_model_selection(tuple(y_train.values.tolist()))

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
        f"{p} = {fmt_id(float(best_res.params[p]), 2)} (p={fmt_id(float(best_res.pvalues[p]), 4)})"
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

    idx_peak = int(df["total_resi"].idxmax())
    max_resi_val = float(df["total_resi"].iloc[idx_peak])
    max_resi_date = df["tanggal"].iloc[idx_peak]

    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
            f'    <div class="card-label" style="margin-bottom:0;"><strong>Jalur Sortir & Fokus Mitra Utama</strong></div>'
            f'    <span class="pill" style="background:{BLUE_BG};color:{BLUE_TXT};">Prioritas Tinggi</span>'
            f'  </div>'
            f'  <div class="card-value">{fmt_id(top2_share, 2)}% volume</div>'
            f'  <div class="card-caption">WAHANA: {fmt_id(wahana_share, 2)}% ({fmt_id(wahana_resi, 0)} resi)<br>'
            f'  Lion: {fmt_id(lion_resi_share, 2)}% ({fmt_id(lion_resi, 0)} resi · Rp {fmt_id(lion_omz, 2)} Jt)</div>'
            f'  <div class="action-note" style="background:{BLUE_BG};color:{BLUE_TXT};">'
            f'    Sediakan jalur sortir khusus WAHANA dan Lion agar antrean JNE, JNT, dan TIKI tidak terhambat.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
            f'    <div class="card-label" style="margin-bottom:0;"><strong>Penjadwalan Shift Harian</strong></div>'
            f'    <span class="pill" style="background:{ORANGE_BG};color:{ORANGE_TXT};">Efisiensi Biaya</span>'
            f'  </div>'
            f'  <div class="card-value">{fmt_id(sunday_idx, 2)} resi</div>'
            f'  <div class="card-caption">Puncak Jumat (+{fmt_id(friday_idx, 2)}) & Selasa (+{fmt_id(tuesday_idx, 2)} resi)<br>'
            f'  Minggu turun jauh (rata-rata {fmt_id(sunday_mean, 2)} resi/hari)</div>'
            f'  <div class="action-note" style="background:{ORANGE_BG};color:{ORANGE_TXT};">'
            f'    Jadwalkan petugas penuh pada Senin sampai Sabtu (terutama Selasa dan Jumat) dan terapkan shift minimal pada Minggu.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    r3, r4 = st.columns(2)
    with r3:
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
            f'    <div class="card-label" style="margin-bottom:0;"><strong>Stok Kemasan & Re-estimasi Bulanan</strong></div>'
            f'    <span class="pill" style="background:{TEAL_BG};color:{TEAL_TXT};">Antisipasi Lonjakan</span>'
            f'  </div>'
            f'  <div class="card-value">±{fmt_id(ci_half_width, 0)} resi</div>'
            f'  <div class="card-caption">Batas atas interval 95% hingga {fmt_id(max_upper_95, 1)} resi/hari<br>'
            f'  WAPE data uji 20%: {wape_global_str}</div>'
            f'  <div class="action-note" style="background:{TEAL_BG};color:{TEAL_TXT};">'
            f'    Siapkan cadangan bahan kemasan mengacu pada batas atas interval 95%, bukan hanya titik prediksi, dan latih ulang model setiap akhir bulan.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r4:
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
            f'    <div class="card-label" style="margin-bottom:0;"><strong>Pencatatan Variabel Eksternal</strong></div>'
            f'    <span class="pill" style="background:{ROSE_BG};color:{ROSE_TXT};">Pengembangan Data</span>'
            f'  </div>'
            f'  <div class="card-value">{fmt_id(max_resi_val, 0)} resi</div>'
            f'  <div class="card-caption">Lonjakan tertinggi terjadi pada {tgl_id(max_resi_date)}<br>'
            f'  Model murni belum memuat variabel promo atau kampanye</div>'
            f'  <div class="action-note" style="background:{ROSE_BG};color:{ROSE_TXT};">'
            f'    Mulai catat tanggal promo, kampanye belanja, dan hari libur nasional sebagai variabel penjelas untuk pemodelan berikutnya.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="info-banner" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.6rem;margin-top:0.9rem;">'
        f'  <strong>Ringkasan Proyeksi ({tgl_id(future_dates[0])}–{tgl_id(future_dates[-1])})</strong>'
        f'  <div style="display:flex;flex-wrap:wrap;gap:0.5rem;">'
        f'    <span class="pill" style="background:{BLUE_BG};color:{BLUE_TXT};">Volume: {fmt_id(pred_resi_g_sum, 1)} resi</span>'
        f'    <span class="pill" style="background:{TEAL_BG};color:{TEAL_TXT};">Omzet: Rp {fmt_id(pred_omz_g_sum, 2)} Jt</span>'
        f'    <span class="pill" style="background:#EEF2F9;color:{NAVY};">Model: SARIMA(0,0,0)(0,1,1)7</span>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )
