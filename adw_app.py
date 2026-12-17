from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
import streamlit as st
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, kpss

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI HALAMAN & PALET BRAND DELIVO (#34368D)
# ==============================================================================
st.set_page_config(
    page_title="DELIVO — Peramalan Volume Resi Harian",
    layout="wide",
    initial_sidebar_state="collapsed",
)

COLORS = {
    "bg": "#FFFFFF",
    "surface": "#F8F9FD",
    "tint": "#EEF0FA",
    "border": "#E2E5F1",
    "grid": "#F1F3F9",
    "text": "#11132E",
    "slate": "#334155",
    "muted": "#646985",
    "brand": "#34368D",          # Warna utama logo DELIVO
    "brand_dark": "#1F215E",     # Indigo gelap untuk penekanan & bar reguler
    "brand_mid": "#6E70B8",      # Indigo medium untuk garis CV OOS
    "brand_light": "#C7C9E2",    # Indigo terang untuk bar terendah / minor
    "brand_soft": "rgba(52, 54, 141, 0.13)",  # Pita CI 95%
    "ci_line": "rgba(52, 54, 141, 0.28)",
}

HARI_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN_ID = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}
EKSPEDISI_COLS = [
    ("WAHANA", "resi_WAHANA"),
    ("Lion", "resi_Lion"),
    ("JNE", "resi_JNE"),
    ("JNT", "resi_JNT"),
    ("TIKI", "resi_TIKI"),
]

MODEL_SPECS = {
    "SARIMA(0,0,0)(0,1,1)7": {
        "order": (0, 0, 0),
        "seasonal_order": (0, 1, 1, 7),
        "tag": "Model Final",
    },
    "SARIMA(0,0,0)(1,1,0)7": {
        "order": (0, 0, 0),
        "seasonal_order": (1, 1, 0, 7),
        "tag": "Pembanding AR",
    },
    "SARIMA(2,1,0)(0,1,1)7": {
        "order": (2, 1, 0),
        "seasonal_order": (0, 1, 1, 7),
        "tag": "Kandidat 3",
    },
}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_CANDIDATES = [
    BASE_DIR / "dataset_final_harian_92hari.csv",
    Path("dataset_final_harian_92hari.csv"),
    BASE_DIR / "data" / "dataset_final_harian_92hari.csv",
]
LOGO_CANDIDATES = [
    BASE_DIR / "cropped-icon.png",
    Path("cropped-icon.png"),
    BASE_DIR / "assets" / "cropped-icon.png",
    BASE_DIR / "logo.png",
]

# ==============================================================================
# GAYA CSS MINIMALIS KORPORAT — DISESUAIKAN DENGAN WARNA DELIVO
# ==============================================================================
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {COLORS['text']};
    }}
    .stApp {{
        background-color: {COLORS['bg']};
    }}
    #MainMenu, footer, header[data-testid="stHeader"] {{
        visibility: hidden;
        height: 0px;
    }}
    section[data-testid="stSidebar"] {{
        display: none;
    }}
    .block-container {{
        max-width: 1240px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }}

    /* Header & Brand */
    .brand-row {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.35rem;
    }}
    .brand-logo {{
        height: 30px;
        width: auto;
        display: block;
    }}
    .app-eyebrow {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {COLORS['brand']};
        margin: 0;
    }}
    .app-title {{
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: {COLORS['text']};
        line-height: 1.2;
        margin: 0;
    }}
    .app-subtitle {{
        font-size: 0.87rem;
        color: {COLORS['muted']};
        margin-top: 0.25rem;
        margin-bottom: 0;
    }}

    /* KPI Card */
    .kpi-card {{
        background: {COLORS['bg']};
        border: 1px solid {COLORS['border']};
        border-top: 2.5px solid {COLORS['brand']};
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {COLORS['muted']};
        margin-bottom: 0.4rem;
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.55rem;
        font-weight: 600;
        color: {COLORS['text']};
        line-height: 1.15;
    }}
    .kpi-sub {{
        font-size: 0.8rem;
        color: {COLORS['muted']};
        margin-top: 0.35rem;
    }}
    .kpi-badge {{
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 500;
        color: {COLORS['brand']};
        background: {COLORS['tint']};
        border-radius: 999px;
        padding: 0.12rem 0.55rem;
        margin-top: 0.4rem;
    }}

    /* Section Header */
    .sec-title {{
        font-size: 0.96rem;
        font-weight: 600;
        color: {COLORS['text']};
        margin-bottom: 0.12rem;
    }}
    .sec-caption {{
        font-size: 0.8rem;
        color: {COLORS['muted']};
        margin-bottom: 0.7rem;
    }}

    /* Recommendation Card */
    .rec-item {{
        background: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-left: 3px solid {COLORS['brand']};
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
    }}
    .rec-num {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        font-weight: 600;
        color: {COLORS['brand']};
        letter-spacing: 0.05em;
    }}
    .rec-head {{
        font-size: 0.88rem;
        font-weight: 600;
        color: {COLORS['text']};
        margin: 0.15rem 0 0.25rem 0;
    }}
    .rec-body {{
        font-size: 0.81rem;
        color: {COLORS['slate']};
        line-height: 1.48;
        margin: 0;
    }}

    /* Tabs selaras warna DELIVO */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 1.6rem;
        border-bottom: 1px solid {COLORS['border']};
        margin-bottom: 1.25rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        padding: 0.55rem 0.15rem;
        font-size: 0.9rem;
        font-weight: 500;
        color: {COLORS['muted']};
    }}
    .stTabs [aria-selected="true"] {{
        color: {COLORS['brand']} !important;
        font-weight: 600 !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        background-color: {COLORS['brand']} !important;
    }}

    /* Tombol & Expander */
    div[data-testid="stExpander"] {{
        border: 1px solid {COLORS['border']};
        border-radius: 10px;
        background: {COLORS['bg']};
    }}
    div[data-testid="stDataFrame"] {{
        border: 1px solid {COLORS['border']};
        border-radius: 8px;
        overflow: hidden;
    }}
    .stDownloadButton button, .stPopover button {{
        border-color: {COLORS['border']} !important;
        color: {COLORS['brand']} !important;
        font-weight: 500 !important;
    }}
    .stDownloadButton button:hover, .stPopover button:hover {{
        border-color: {COLORS['brand']} !important;
        background-color: {COLORS['tint']} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# UTILITAS FORMAT & LOGO
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_logo_b64() -> str | None:
    logo_path = next((p for p in LOGO_CANDIDATES if p.exists()), None)
    if logo_path is None:
        return None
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


def fmt_id(val: float, decimals: int = 2) -> str:
    if pd.isna(val):
        return "-"
    s = f"{val:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_int(val: float) -> str:
    if pd.isna(val):
        return "-"
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_tgl(ts: pd.Timestamp) -> str:
    return f"{ts.day} {BULAN_ID[ts.month][:3]} {ts.year}"


def render_kpi(label: str, value: str, sub: str, badge: str | None = None) -> None:
    badge_html = f'<div class="kpi-badge">{badge}</div>' if badge else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str = "") -> None:
    cap_html = f'<div class="sec-caption">{caption}</div>' if caption else ""
    st.markdown(
        f'<div class="sec-title">{title}</div>{cap_html}',
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=24, b=16),
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["bg"],
        font=dict(family="Inter, sans-serif", size=12, color=COLORS["text"]),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=COLORS["border"],
            font=dict(family="Inter, sans-serif", size=12, color=COLORS["text"]),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=COLORS["slate"]),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=COLORS["border"],
        tickfont=dict(size=11, color=COLORS["muted"]),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLORS["grid"],
        zeroline=False,
        tickfont=dict(size=11, color=COLORS["muted"]),
    )
    return fig


# ==============================================================================
# PEMUATAN DATA & PEMODELAN SARIMA MURNI (SESUAI LAPORAN)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_dataset(csv_bytes: bytes | None = None) -> tuple[pd.DataFrame, str]:
    if csv_bytes is not None:
        df = pd.read_csv(BytesIO(csv_bytes))
        source = "Unggahan pengguna"
    else:
        found = next((p for p in DEFAULT_CSV_CANDIDATES if p.exists()), None)
        if found is None:
            raise FileNotFoundError(
                "File dataset_final_harian_92hari.csv tidak ditemukan di direktori aplikasi."
            )
        df = pd.read_csv(found)
        source = found.name

    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").reset_index(drop=True)
    df["total_resi"] = pd.to_numeric(df["total_resi"], errors="coerce").fillna(0.0)
    df["dow"] = df["tanggal"].dt.day_of_week
    df["hari"] = df["dow"].map(lambda i: HARI_ID[i])
    return df, source


@st.cache_data(show_spinner=False)
def fit_sarima_and_forecast(
    y_vals: tuple[float, ...],
    dates_iso: tuple[str, ...],
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    horizon: int,
) -> dict:
    y = pd.Series(list(y_vals), dtype=float)
    dates = pd.Series(pd.to_datetime(list(dates_iso)))

    model = SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)

    fc = res.get_forecast(steps=horizon)
    mean_fc = np.clip(fc.predicted_mean.to_numpy(dtype=float), 0.0, None)
    ci = fc.conf_int(alpha=0.05)
    lower = np.clip(ci.iloc[:, 0].to_numpy(dtype=float), 0.0, None)
    upper = np.clip(ci.iloc[:, 1].to_numpy(dtype=float), 0.0, None)

    last_date = dates.iloc[-1]
    fc_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    burn_in = seasonal_order[3] if seasonal_order[1] > 0 else 0
    resid = pd.Series(res.resid).iloc[burn_in:].reset_index(drop=True)
    resid_dates = dates.iloc[burn_in:].reset_index(drop=True)

    lb = acorr_ljungbox(resid, lags=[7, 14], return_df=True)
    ml = acorr_ljungbox(resid ** 2, lags=[7, 14], return_df=True)
    arch1_stat, arch1_p, _, _ = het_arch(resid, nlags=1)
    arch7_stat, arch7_p, _, _ = het_arch(resid, nlags=7)
    jb_stat, jb_p = stats.jarque_bera(resid)

    params_df = pd.DataFrame(
        {
            "Parameter": res.params.index,
            "Estimasi": res.params.values,
            "Std. Error": res.bse.values,
            "z-Statistik": res.zvalues.values,
            "p-Value": res.pvalues.values,
        }
    )

    return {
        "aic": float(res.aic),
        "bic": float(res.bic),
        "fc_df": pd.DataFrame(
            {
                "tanggal": fc_dates,
                "hari": [HARI_ID[d.day_of_week] for d in fc_dates],
                "prediksi": mean_fc,
                "ci_bawah": lower,
                "ci_atas": upper,
            }
        ),
        "resid": resid.to_numpy(dtype=float),
        "resid_dates": resid_dates,
        "params_df": params_df,
        "diag": {
            "n_resid": len(resid),
            "lb7_stat": float(lb.loc[7, "lb_stat"]),
            "lb7_p": float(lb.loc[7, "lb_pvalue"]),
            "lb14_stat": float(lb.loc[14, "lb_stat"]),
            "lb14_p": float(lb.loc[14, "lb_pvalue"]),
            "arch1_stat": float(arch1_stat),
            "arch1_p": float(arch1_p),
            "arch7_stat": float(arch7_stat),
            "arch7_p": float(arch7_p),
            "ml7_stat": float(ml.loc[7, "lb_stat"]),
            "ml7_p": float(ml.loc[7, "lb_pvalue"]),
            "ml14_stat": float(ml.loc[14, "lb_stat"]),
            "ml14_p": float(ml.loc[14, "lb_pvalue"]),
            "jb_stat": float(jb_stat),
            "jb_p": float(jb_p),
            "skew": float(stats.skew(resid)),
            "kurt": float(stats.kurtosis(resid, fisher=False)),
        },
    }


@st.cache_data(show_spinner=False)
def run_3fold_rolling_cv(
    y_vals: tuple[float, ...],
    dates_iso: tuple[str, ...],
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> dict:
    y = pd.Series(list(y_vals), dtype=float)
    dates = pd.Series(pd.to_datetime(list(dates_iso)))
    n = len(y)
    test_len = 7
    folds = 3
    if n < 35:
        return {"wape": np.nan, "mae": np.nan, "rmse": np.nan, "oos_df": pd.DataFrame()}

    oos_rows = []
    for k in range(folds):
        split_end = n - (folds - k) * test_len
        train_y = y.iloc[:split_end]
        test_y = y.iloc[split_end : split_end + test_len]
        test_dates = dates.iloc[split_end : split_end + test_len]

        fit = SARIMAX(
            train_y,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        pred = np.clip(fit.get_forecast(steps=test_len).predicted_mean.to_numpy(dtype=float), 0.0, None)
        naive = y.iloc[split_end - 7 : split_end - 7 + test_len].to_numpy(dtype=float)

        for dt, act, pr, nv in zip(test_dates, test_y.to_numpy(dtype=float), pred, naive):
            oos_rows.append(
                {
                    "tanggal": dt,
                    "aktual": act,
                    "prediksi": pr,
                    "naive": nv,
                }
            )

    oos_df = pd.DataFrame(oos_rows)
    err = oos_df["aktual"] - oos_df["prediksi"]
    err_nv = oos_df["aktual"] - oos_df["naive"]
    denom = float(oos_df["aktual"].sum())

    return {
        "wape": float(err.abs().sum() / denom * 100.0) if denom > 0 else np.nan,
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "naive_wape": float(err_nv.abs().sum() / denom * 100.0) if denom > 0 else np.nan,
        "naive_mae": float(err_nv.abs().mean()),
        "naive_rmse": float(np.sqrt(np.mean(err_nv ** 2))),
        "oos_df": oos_df,
    }


@st.cache_data(show_spinner=False)
def compute_stationarity(y_vals: tuple[float, ...]) -> pd.DataFrame:
    y = pd.Series(list(y_vals), dtype=float)
    y_diff7 = y.diff(7).dropna()

    adf_lvl = adfuller(y, autolag="AIC")
    kpss_lvl = kpss(y, regression="c", nlags="auto")
    adf_d7 = adfuller(y_diff7, autolag="AIC")
    kpss_d7 = kpss(y_diff7, regression="c", nlags="auto")

    return pd.DataFrame(
        [
            {
                "Deret": f"Level y_t (n = {len(y)})",
                "ADF Statistik": fmt_id(adf_lvl[0], 4),
                "ADF p-Value": fmt_id(adf_lvl[1], 4),
                "KPSS Statistik": fmt_id(kpss_lvl[0], 4),
                "KPSS p-Value": fmt_id(kpss_lvl[1], 4),
                "Status": "Stasioner level (musiman s=7 kuat)",
            },
            {
                "Deret": f"Diff Musiman Lag 7 (n = {len(y_diff7)})",
                "ADF Statistik": fmt_id(adf_d7[0], 4),
                "ADF p-Value": "< 0,0001" if adf_d7[1] < 0.0001 else fmt_id(adf_d7[1], 4),
                "KPSS Statistik": fmt_id(kpss_d7[0], 4),
                "KPSS p-Value": fmt_id(kpss_d7[1], 4),
                "Status": "Stasioner kuat pasca D=1",
            },
        ]
    )


# ==============================================================================
# GRAFIK BERSIH — SELARAS PALET DELIVO (#34368D)
# ==============================================================================
def build_forecast_chart(
    df: pd.DataFrame,
    fc_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    show_oos: bool,
    model_name: str,
) -> go.Figure:
    fig = go.Figure()

    # Pita CI 95% (Indigo lembut)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["tanggal"], fc_df["tanggal"][::-1]]),
            y=pd.concat([fc_df["ci_atas"], fc_df["ci_bawah"][::-1]]),
            fill="toself",
            fillcolor=COLORS["brand_soft"],
            line=dict(color=COLORS["ci_line"], width=0.5),
            name="Interval Kepercayaan 95%",
            hoverinfo="skip",
        )
    )

    # Aktual historis (Slate gelap netral)
    fig.add_trace(
        go.Scatter(
            x=df["tanggal"],
            y=df["total_resi"],
            mode="lines",
            name="Aktual Harian (92 Hari)",
            line=dict(color=COLORS["slate"], width=1.8),
            hovertemplate="Aktual: <b>%{y:.0f}</b> resi<extra></extra>",
        )
    )

    # Validasi OOS 21 hari (Indigo medium putus-putus)
    if show_oos and not oos_df.empty:
        fig.add_trace(
            go.Scatter(
                x=oos_df["tanggal"],
                y=oos_df["prediksi"],
                mode="lines",
                name="Validasi 3-Fold CV (21 Hari)",
                line=dict(color=COLORS["brand_mid"], width=1.9, dash="dot"),
                hovertemplate="CV OOS: <b>%{y:.1f}</b> resi<extra></extra>",
            )
        )

    # Ramalan utama (Indigo utama DELIVO #34368D)
    bridge_x = pd.concat([pd.Series([df["tanggal"].iloc[-1]]), fc_df["tanggal"]], ignore_index=True)
    bridge_y = pd.concat([pd.Series([df["total_resi"].iloc[-1]]), fc_df["prediksi"]], ignore_index=True)
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name=f"Ramalan {model_name}",
            line=dict(color=COLORS["brand"], width=2.6),
            marker=dict(size=5.5, color=COLORS["brand"]),
            hovertemplate="Ramalan: <b>%{y:.1f}</b> resi<extra></extra>",
        )
    )

    split_x = df["tanggal"].iloc[-1]
    fig.add_vline(x=split_x, line_width=1, line_dash="dash", line_color=COLORS["brand_light"])

    apply_chart_theme(fig, height=375)
    fig.update_yaxes(title_text="Volume Resi / Hari", title_font=dict(size=11.5, color=COLORS["muted"]))
    return fig


def build_weekly_chart(df: pd.DataFrame) -> go.Figure:
    wk = (
        df.groupby("dow", as_index=False)["total_resi"]
        .mean()
        .sort_values("dow")
    )
    wk["hari"] = wk["dow"].map(lambda i: HARI_ID[i])
    max_idx = wk["total_resi"].idxmax()
    min_idx = wk["total_resi"].idxmin()

    bar_colors = []
    for idx in wk.index:
        if idx == max_idx:
            bar_colors.append(COLORS["brand"])
        elif idx == min_idx:
            bar_colors.append(COLORS["brand_light"])
        else:
            bar_colors.append(COLORS["brand_mid"])

    fig = go.Figure(
        go.Bar(
            x=wk["hari"],
            y=wk["total_resi"],
            marker_color=bar_colors,
            marker_line_width=0,
            text=[fmt_id(v, 1) for v in wk["total_resi"]],
            textposition="outside",
            textfont=dict(size=11, color=COLORS["text"]),
            hovertemplate="%{x}: <b>%{y:.2f}</b> resi/hari<extra></extra>",
        )
    )
    apply_chart_theme(fig, height=300)
    fig.update_layout(showlegend=False, hovermode="closest")
    fig.update_yaxes(range=[0, wk["total_resi"].max() * 1.18], title_text="Rata-Rata Resi")
    return fig


def build_courier_chart(df: pd.DataFrame) -> go.Figure:
    rows = []
    total_all = float(df["total_resi"].sum())
    for label, col in EKSPEDISI_COLS:
        if col in df.columns:
            s = float(df[col].sum())
            rows.append({"ekspedisi": label, "total": s, "share": (s / total_all * 100.0) if total_all else 0.0})
    cdf = pd.DataFrame(rows).sort_values("total", ascending=True)

    colors = [COLORS["brand"] if x in ("WAHANA", "Lion") else COLORS["brand_light"] for x in cdf["ekspedisi"]]
    fig = go.Figure(
        go.Bar(
            x=cdf["total"],
            y=cdf["ekspedisi"],
            orientation="h",
            marker_color=colors,
            text=[f"{fmt_int(t)} ({fmt_id(sh, 1)}%)" for t, sh in zip(cdf["total"], cdf["share"])],
            textposition="outside",
            textfont=dict(size=11, color=COLORS["text"]),
            hovertemplate="%{y}: <b>%{x:,.0f}</b> resi<extra></extra>",
        )
    )
    apply_chart_theme(fig, height=300)
    fig.update_layout(showlegend=False, hovermode="closest", margin=dict(l=12, r=76, t=20, b=16))
    fig.update_xaxes(range=[0, cdf["total"].max() * 1.3], showgrid=True, gridcolor=COLORS["grid"])
    fig.update_yaxes(showgrid=False)
    return fig


def build_acf_chart(series: np.ndarray, nlags: int, title_y: str) -> go.Figure:
    vals = acf(series, nlags=nlags, fft=False)
    lags = np.arange(1, len(vals))
    acf_v = vals[1:]
    ci_bound = 1.96 / np.sqrt(len(series))

    fig = go.Figure()
    fig.add_hrect(y0=-ci_bound, y1=ci_bound, fillcolor=COLORS["brand_soft"], line_width=0)
    fig.add_hline(y=0, line_width=1, line_color=COLORS["border"])

    for lag, val in zip(lags, acf_v):
        col = COLORS["brand"] if abs(val) > ci_bound else COLORS["brand_mid"]
        fig.add_trace(
            go.Scatter(
                x=[lag, lag],
                y=[0, val],
                mode="lines",
                line=dict(color=col, width=2),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=lags,
            y=acf_v,
            mode="markers",
            marker=dict(
                size=6,
                color=[COLORS["brand"] if abs(v) > ci_bound else COLORS["brand_mid"] for v in acf_v],
            ),
            showlegend=False,
            hovertemplate="Lag %{x}: <b>%{y:.3f}</b><extra></extra>",
        )
    )
    apply_chart_theme(fig, height=235)
    fig.update_layout(hovermode="closest", margin=dict(l=12, r=12, t=12, b=12))
    fig.update_xaxes(dtick=1, title_text="Lag")
    fig.update_yaxes(range=[-1.05, 1.05], title_text=title_y)
    return fig


# ==============================================================================
# ANTARMUKA UTAMA — EXECUTIVE TWO-VIEW (DELIVO)
# ==============================================================================
if "uploaded_csv" not in st.session_state:
    st.session_state["uploaded_csv"] = None

logo_b64 = load_logo_b64()

head_l, head_r = st.columns([1.45, 1.0], vertical_alignment="bottom")

with head_l:
    if logo_b64:
        brand_html = (
            f'<div class="brand-row">'
            f'<img src="data:image/png;base64,{logo_b64}" class="brand-logo" alt="DELIVO" />'
            f'<div class="app-eyebrow">Analisis Deret Waktu · SARIMA Murni</div>'
            f'</div>'
        )
    else:
        brand_html = '<div class="app-eyebrow">DELIVO · Satu Pintu Untuk Semua · SARIMA Murni</div>'

    st.markdown(
        f"""
        {brand_html}
        <h1 class="app-title">Peramalan Volume Resi Harian</h1>
        <p class="app-subtitle">Agen Pengiriman Multi-Ekspedisi Solo · Data Harian Q3 2026 (92 Hari)</p>
        """,
        unsafe_allow_html=True,
    )

with head_r:
    c_mod, c_hor, c_dat = st.columns([1.55, 0.9, 0.55], vertical_alignment="bottom")
    with c_mod:
        selected_model = st.selectbox(
            "Model SARIMA",
            options=list(MODEL_SPECS.keys()),
            index=0,
            key="sel_model",
        )
    with c_hor:
        horizon = st.selectbox(
            "Horizon",
            options=[14, 7],
            format_func=lambda h: f"{h} Hari",
            index=0,
            key="sel_horizon",
        )
    with c_dat:
        with st.popover("Data", width="stretch"):
            up = st.file_uploader("Ganti dataset CSV (opsional)", type=["csv"])
            if up is not None:
                st.session_state["uploaded_csv"] = up.getvalue()
            if st.session_state["uploaded_csv"] is not None:
                if st.button("Kembali ke data bawaan", width="stretch"):
                    st.session_state["uploaded_csv"] = None
                    st.rerun()

try:
    df, data_source = load_dataset(st.session_state["uploaded_csv"])
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

y_tuple = tuple(df["total_resi"].astype(float).tolist())
dates_tuple = tuple(df["tanggal"].dt.strftime("%Y-%m-%d").tolist())

spec = MODEL_SPECS[selected_model]
fit_res = fit_sarima_and_forecast(
    y_tuple, dates_tuple, spec["order"], spec["seasonal_order"], horizon
)
cv_res = run_3fold_rolling_cv(y_tuple, dates_tuple, spec["order"], spec["seasonal_order"])
fc_df = fit_res["fc_df"]

st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

tab_fc, tab_val = st.tabs(["Peramalan & Operasional", "Data & Validasi Model"])


# ------------------------------------------------------------------------------
# TAB 1: PERAMALAN & OPERASIONAL
# ------------------------------------------------------------------------------
with tab_fc:
    fc_total = float(fc_df["prediksi"].sum())
    fc_mean = float(fc_df["prediksi"].mean())
    peak_row = fc_df.loc[fc_df["prediksi"].idxmax()]
    low_row = fc_df.loc[fc_df["prediksi"].idxmin()]

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi(
            f"Proyeksi {horizon} Hari",
            f"{fmt_id(fc_total, 1)}",
            f"Rata-rata {fmt_id(fc_mean, 1)} resi/hari",
            f"{fmt_tgl(fc_df['tanggal'].iloc[0])} – {fmt_tgl(fc_df['tanggal'].iloc[-1])}",
        )
    with k2:
        render_kpi(
            "Hari Puncak",
            f"{fmt_id(peak_row['prediksi'], 1)}",
            f"{peak_row['hari']} · CI 95% atas {fmt_id(peak_row['ci_atas'], 1)}",
            "Siapkan kapasitas penuh",
        )
    with k3:
        render_kpi(
            "Hari Terendah",
            f"{fmt_id(low_row['prediksi'], 1)}",
            f"{low_row['hari']} · Siklus musiman s = 7",
            "Shift minimum",
        )
    with k4:
        render_kpi(
            "Akurasi 3-Fold CV",
            f"{fmt_id(cv_res['wape'], 2)}%",
            f"MAE {fmt_id(cv_res['mae'], 2)} · RMSE {fmt_id(cv_res['rmse'], 2)}",
            f"Naive: {fmt_id(cv_res['naive_wape'], 2)}%",
        )

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    ch_l, ch_r = st.columns([3.5, 1.0], vertical_alignment="center")
    with ch_l:
        render_section_header(
            f"Aktual Harian & Proyeksi {horizon} Hari ({selected_model})",
            f"Sumber: {data_source} ({len(df)} hari, {fmt_tgl(df['tanggal'].iloc[0])} – {fmt_tgl(df['tanggal'].iloc[-1])})",
        )
    with ch_r:
        show_oos = st.toggle("Tampilkan garis CV 21 hari", value=True, key="toggle_oos")

    fig_fc = build_forecast_chart(df, fc_df, cv_res["oos_df"], show_oos, selected_model)
    st.plotly_chart(fig_fc, width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    col_tbl, col_rec = st.columns([1.35, 1.0], gap="large")

    with col_tbl:
        th_l, th_r = st.columns([2.2, 1.0], vertical_alignment="center")
        with th_l:
            render_section_header(
                f"Jadwal Proyeksi {horizon} Hari",
                "Estimasi titik dan interval kepercayaan 95% (resi/hari)",
            )
        with th_r:
            csv_export = fc_df.assign(tanggal=fc_df["tanggal"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh CSV",
                data=csv_export,
                file_name=f"ramalan_resi_{horizon}hari.csv",
                mime="text/csv",
                width="stretch",
            )

        tbl_disp = pd.DataFrame(
            {
                "Tanggal": fc_df["tanggal"].map(fmt_tgl),
                "Hari": fc_df["hari"],
                "Prediksi": fc_df["prediksi"].round(1),
                "CI Bawah": fc_df["ci_bawah"].round(1),
                "CI Atas": fc_df["ci_atas"].round(1),
            }
        )
        max_pred = float(max(tbl_disp["Prediksi"].max(), 1.0))
        st.dataframe(
            tbl_disp,
            width="stretch",
            hide_index=True,
            height=360,
            column_config={
                "Prediksi": st.column_config.ProgressColumn(
                    "Prediksi (Resi)",
                    format="%.1f",
                    min_value=0.0,
                    max_value=round(max_pred * 1.15, 1),
                ),
                "CI Bawah": st.column_config.NumberColumn("CI 95% Bawah", format="%.1f"),
                "CI Atas": st.column_config.NumberColumn("CI 95% Atas", format="%.1f"),
            },
        )

    with col_rec:
        render_section_header(
            "Rekomendasi Operasional (Bab 4.2)",
            "Prioritas tindakan berbasis pola musiman dan proyeksi model",
        )
        st.markdown(
            f"""
            <div class="rec-item">
                <div class="rec-num">01 · PENJADWALAN SHIFT</div>
                <div class="rec-head">Alokasi Staf Berbasis Siklus 7 Hari</div>
                <p class="rec-body">Tempatkan staf penuh pada Senin–Sabtu (khususnya Selasa dan Jumat, puncak {fmt_id(peak_row['prediksi'], 1)} resi) serta turunkan ke shift minimum pada Minggu ({fmt_id(low_row['prediksi'], 1)} resi).</p>
            </div>
            <div class="rec-item">
                <div class="rec-num">02 · JALUR SORTIR</div>
                <div class="rec-head">Pemisahan Jalur WAHANA dan Lion</div>
                <p class="rec-body">WAHANA (42,79%) dan Lion (40,65%) menyumbang 83,44% volume total. Pisahkan meja sortir dan koordinasi penjemputan khusus untuk keduanya agar tidak terjadi antrean pada hari puncak.</p>
            </div>
            <div class="rec-item">
                <div class="rec-num">03 · KAPASITAS SIAGA</div>
                <div class="rec-head">Buffer Lonjakan dan Kalibrasi Bulanan</div>
                <p class="rec-body">Gunakan batas atas CI 95% ({fmt_id(peak_row['ci_atas'], 1)} resi) sebagai acuan stok bahan kemas dan tenaga cadangan, lalu kalibrasi ulang parameter SARIMA setiap akhir bulan.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------------------
# TAB 2: DATA & VALIDASI MODEL
# ------------------------------------------------------------------------------
with tab_val:
    total_resi = float(df["total_resi"].sum())
    mean_resi = float(df["total_resi"].mean())
    std_resi = float(df["total_resi"].std(ddof=1))
    cv_pct = (std_resi / mean_resi * 100.0) if mean_resi > 0 else 0.0

    top2_share = 0.0
    if "resi_WAHANA" in df.columns and "resi_Lion" in df.columns and total_resi > 0:
        top2_share = float((df["resi_WAHANA"].sum() + df["resi_Lion"].sum()) / total_resi * 100.0)

    d1, d2, d3, d4 = st.columns(4, gap="medium")
    with d1:
        render_kpi("Total Resi Q3", fmt_int(total_resi), f"{len(df)} hari pengamatan (0 null)")
    with d2:
        render_kpi("Rata-Rata Harian", fmt_id(mean_resi, 2), f"Median {fmt_id(df['total_resi'].median(), 2)} · SD {fmt_id(std_resi, 2)}")
    with d3:
        render_kpi("Konsentrasi Top 2", f"{fmt_id(top2_share, 2)}%", "WAHANA + Lion dari 5 ekspedisi")
    with d4:
        render_kpi(
            "Rentang Harian",
            f"{fmt_int(df['total_resi'].min())} – {fmt_int(df['total_resi'].max())}",
            f"Koefisien variasi (CV) {fmt_id(cv_pct, 2)}%",
        )

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    g1, g2 = st.columns(2, gap="large")
    with g1:
        render_section_header(
            "Pola Musiman Mingguan (s = 7)",
            "Rata-rata volume resi per hari; Jumat tertinggi, Minggu turun tajam",
        )
        st.plotly_chart(build_weekly_chart(df), width="stretch", config={"displayModeBar": False})

    with g2:
        render_section_header(
            "Kontribusi 5 Mitra Ekspedisi (Tabel 3.1)",
            "Distribusi volume resi Q3 2026 didominasi WAHANA dan Lion",
        )
        st.plotly_chart(build_courier_chart(df), width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    ev1, ev2 = st.columns([1.25, 1.0], gap="large")

    cand_rows = []
    bench_rows = []
    for name, sp in MODEL_SPECS.items():
        fr = fit_sarima_and_forecast(y_tuple, dates_tuple, sp["order"], sp["seasonal_order"], 14)
        cr = run_3fold_rolling_cv(y_tuple, dates_tuple, sp["order"], sp["seasonal_order"])
        cand_rows.append(
            {
                "Model": name,
                "Peran": sp["tag"],
                "AIC": fmt_id(fr["aic"], 2),
                "BIC": fmt_id(fr["bic"], 2),
                "LB(7) p": fmt_id(fr["diag"]["lb7_p"], 4),
                "LB(14) p": fmt_id(fr["diag"]["lb14_p"], 4),
                "CV WAPE": f"{fmt_id(cr['wape'], 2)}%",
            }
        )
        if name != "SARIMA(2,1,0)(0,1,1)7":
            bench_rows.append(
                {
                    "Model": name,
                    "WAPE": f"{fmt_id(cr['wape'], 2)}%",
                    "MAE": fmt_id(cr["mae"], 2),
                    "RMSE": fmt_id(cr["rmse"], 2),
                }
            )

    bench_rows.append(
        {
            "Model": "Seasonal Naive (Lag 7)",
            "WAPE": f"{fmt_id(cv_res['naive_wape'], 2)}%",
            "MAE": fmt_id(cv_res["naive_mae"], 2),
            "RMSE": fmt_id(cv_res["naive_rmse"], 2),
        }
    )

    with ev1:
        render_section_header(
            "Perbandingan 3 Kandidat SARIMA Murni (Tabel 3.3)",
            "Seleksi berdasarkan AIC/BIC terendah, residual white noise, dan CV WAPE",
        )
        st.dataframe(pd.DataFrame(cand_rows), width="stretch", hide_index=True)

    with ev2:
        render_section_header(
            "Validasi 3-Fold Rolling CV (21 Hari Uji)",
            "Perbandingan akurasi out-of-sample terhadap baseline Seasonal Naive",
        )
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.expander("Detail Teknis: Uji Stasioneritas, Parameter Model, Diagnostik Residual, dan ACF", expanded=False):
        t_stat, t_par = st.columns([1.2, 1.0], gap="large")
        with t_stat:
            render_section_header("Uji Stasioneritas ADF & KPSS (Tabel 3.2)")
            st.dataframe(compute_stationarity(y_tuple), width="stretch", hide_index=True)

        with t_par:
            render_section_header(f"Estimasi Parameter — {selected_model}")
            p_disp = fit_res["params_df"].copy()
            p_disp["Estimasi"] = p_disp["Estimasi"].map(lambda v: fmt_id(v, 4))
            p_disp["Std. Error"] = p_disp["Std. Error"].map(lambda v: fmt_id(v, 4))
            p_disp["z-Statistik"] = p_disp["z-Statistik"].map(lambda v: fmt_id(v, 3))
            p_disp["p-Value"] = p_disp["p-Value"].map(lambda v: "< 0,0001" if v < 0.0001 else fmt_id(v, 4))
            st.dataframe(p_disp, width="stretch", hide_index=True)

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        dg = fit_res["diag"]
        diag_df = pd.DataFrame(
            [
                {
                    "Uji Diagnostik": "Ljung-Box (Lag 7 / Lag 14)",
                    "Statistik": f"{fmt_id(dg['lb7_stat'], 2)} / {fmt_id(dg['lb14_stat'], 2)}",
                    "p-Value": f"{fmt_id(dg['lb7_p'], 4)} / {fmt_id(dg['lb14_p'], 4)}",
                    "Kesimpulan": "White noise (bebas autokorelasi)" if (dg["lb7_p"] > 0.05 and dg["lb14_p"] > 0.05) else "Ada autokorelasi sisa",
                },
                {
                    "Uji Diagnostik": "Engle ARCH-LM (Lag 1 / Lag 7)",
                    "Statistik": f"{fmt_id(dg['arch1_stat'], 2)} / {fmt_id(dg['arch7_stat'], 2)}",
                    "p-Value": f"{fmt_id(dg['arch1_p'], 4)} / {fmt_id(dg['arch7_p'], 4)}",
                    "Kesimpulan": "Homoskedastis (bebas efek ARCH)" if (dg["arch1_p"] > 0.05 and dg["arch7_p"] > 0.05) else "Terindikasi efek ARCH",
                },
                {
                    "Uji Diagnostik": "McLeod-Li (Lag 7 / Lag 14)",
                    "Statistik": f"{fmt_id(dg['ml7_stat'], 2)} / {fmt_id(dg['ml14_stat'], 2)}",
                    "p-Value": f"{fmt_id(dg['ml7_p'], 4)} / {fmt_id(dg['ml14_p'], 4)}",
                    "Kesimpulan": "Varians residual stabil" if (dg["ml7_p"] > 0.05 and dg["ml14_p"] > 0.05) else "Ada dependensi kuadrat",
                },
                {
                    "Uji Diagnostik": "Jarque-Bera (Normalitas)",
                    "Statistik": fmt_id(dg["jb_stat"], 2),
                    "p-Value": fmt_id(dg["jb_p"], 4),
                    "Kesimpulan": f"Skew {fmt_id(dg['skew'], 2)} · Kurt {fmt_id(dg['kurt'], 2)}",
                },
            ]
        )
        render_section_header(f"Uji Diagnostik Residual Pasca Burn-In (n = {dg['n_resid']}, Tabel 3.4)")
        st.dataframe(diag_df, width="stretch", hide_index=True)

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

        a1, a2 = st.columns(2, gap="large")
        with a1:
            render_section_header("ACF Diff Musiman Lag 7 (Lag 1–14)")
            y_d7 = df["total_resi"].diff(7).dropna().to_numpy(dtype=float)
            st.plotly_chart(build_acf_chart(y_d7, nlags=14, title_y="ACF"), width="stretch", config={"displayModeBar": False})
        with a2:
            render_section_header(f"ACF Residual {selected_model} (Lag 1–14)")
            st.plotly_chart(build_acf_chart(fit_res["resid"], nlags=14, title_y="ACF Residual"), width="stretch", config={"displayModeBar": False})
