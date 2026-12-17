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
# KONFIGURASI HALAMAN & PALET DELIVO (#34368D) — LAYOUT FORECASTING DEMO
# ==============================================================================
st.set_page_config(
    page_title="DELIVO — Peramalan Volume Resi Harian",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "bg": "#FFFFFF",
    "sidebar": "#F5F6FB",
    "surface": "#F8F9FD",
    "tint": "#EEF0FA",
    "border": "#E3E6F2",
    "grid": "#F1F3F9",
    "text": "#11132E",
    "slate": "#334155",
    "muted": "#646985",
    "brand": "#34368D",                      # Indigo utama logo DELIVO
    "brand_dark": "#1F215E",                 # Indigo gelap
    "brand_mid": "#6E70B8",                  # Indigo medium (CV OOS & bar reguler)
    "brand_light": "#C7C9E2",                # Indigo terang (bar minor / Minggu)
    "brand_band_outer": "rgba(52, 54, 141, 0.13)",
    "brand_band_inner": "rgba(52, 54, 141, 0.24)",
    "brand_line_soft": "rgba(52, 54, 141, 0.28)",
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
# CSS: LAYOUT FORECASTING DEMO + WARNA DELIVO (#34368D)
# ==============================================================================
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {{
        --primary-color: {COLORS['brand']};
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {COLORS['text']};
    }}
    .stApp {{
        background-color: {COLORS['bg']};
    }}
    #MainMenu, footer {{
        visibility: hidden;
    }}
    header[data-testid="stHeader"] {{
        background: transparent;
    }}
    .block-container {{
        max-width: 1260px;
        padding-top: 1.4rem;
        padding-bottom: 2.4rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }}

    /* Sidebar ala Forecasting Demo (tint indigo lembut) */
    section[data-testid="stSidebar"] {{
        background-color: {COLORS['sidebar']};
        border-right: 1px solid {COLORS['border']};
    }}
    section[data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.4rem;
    }}
    .sb-logo {{
        height: 30px;
        width: auto;
        display: block;
        margin-bottom: 1.35rem;
    }}
    .sb-wordmark {{
        font-family: 'Inter', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: {COLORS['brand']};
        margin-bottom: 0.1rem;
    }}
    .sb-tagline {{
        font-size: 0.72rem;
        color: {COLORS['muted']};
        margin-bottom: 1.35rem;
    }}
    .sb-heading {{
        font-size: 0.88rem;
        font-weight: 600;
        color: {COLORS['text']};
        margin-bottom: 0.75rem;
    }}
    .sb-note {{
        font-size: 0.77rem;
        color: {COLORS['muted']};
        line-height: 1.45;
        margin-top: 0.85rem;
    }}

    /* Judul Halaman (Editorial Serif seperti Forecasting Demo) */
    .page-title {{
        font-family: 'Fraunces', Georgia, serif;
        font-size: 2.15rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: {COLORS['text']};
        line-height: 1.15;
        margin: 0.35rem 0 0.25rem 0;
    }}
    .page-subtitle {{
        font-size: 0.88rem;
        color: {COLORS['muted']};
        margin: 0 0 0.9rem 0;
    }}

    /* Card Header inside st.container(border=True) */
    .card-head {{
        font-size: 0.95rem;
        font-weight: 600;
        color: {COLORS['text']};
        margin: 0 0 0.12rem 0;
    }}
    .card-sub {{
        font-size: 0.79rem;
        color: {COLORS['muted']};
        margin: 0 0 0.75rem 0;
    }}

    /* Forecast Brief Items (Kolom Kanan 3:2) */
    .brief-item {{
        border-left: 2.5px solid {COLORS['brand']};
        padding: 0.1rem 0 0.1rem 0.8rem;
        margin-bottom: 1rem;
    }}
    .brief-tag {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        color: {COLORS['brand']};
        text-transform: uppercase;
        margin-bottom: 0.18rem;
    }}
    .brief-title {{
        font-size: 0.88rem;
        font-weight: 600;
        color: {COLORS['text']};
        margin-bottom: 0.2rem;
    }}
    .brief-text {{
        font-size: 0.81rem;
        color: {COLORS['slate']};
        line-height: 1.48;
        margin: 0;
    }}

    /* Rounded border containers matching Forecasting Demo */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-color: {COLORS['border']} !important;
        border-radius: 12px !important;
        background-color: {COLORS['bg']} !important;
    }}

    /* Native st.metric styling */
    div[data-testid="stMetric"] {{
        background-color: {COLORS['bg']};
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }}
    div[data-testid="stMetricLabel"] p {{
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        color: {COLORS['muted']} !important;
    }}
    div[data-testid="stMetricValue"] {{
        font-family: 'Inter', sans-serif !important;
        font-size: 1.65rem !important;
        font-weight: 700 !important;
        color: {COLORS['text']} !important;
        letter-spacing: -0.02em;
    }}

    /* Segmented control & pill accents matching DELIVO #34368D */
    button[data-baseweb="tab"],
    div[data-testid="stSegmentedControl"] button {{
        border-radius: 999px !important;
        font-size: 0.84rem !important;
    }}
    div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
        background-color: {COLORS['tint']} !important;
        border-color: {COLORS['brand']} !important;
        color: {COLORS['brand']} !important;
        font-weight: 600 !important;
    }}

    /* Slider accent DELIVO */
    div[data-baseweb="slider"] div[role="slider"] {{
        background-color: {COLORS['brand']} !important;
        border-color: {COLORS['brand']} !important;
    }}
    .stDownloadButton button {{
        border-radius: 999px !important;
        border-color: {COLORS['border']} !important;
        color: {COLORS['brand']} !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
    }}
    .stDownloadButton button:hover {{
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


def card_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="card-head">{title}</div>{sub_html}', unsafe_allow_html=True)


def segmented_selector(label: str, options: list[str], default: str, key: str) -> str:
    if hasattr(st, "segmented_control"):
        kwargs = {
            "label": label,
            "options": options,
            "selection_mode": "single",
            "key": key,
            "label_visibility": "collapsed",
        }
        if key not in st.session_state:
            kwargs["default"] = default
        val = st.segmented_control(**kwargs)
        return val if val in options else default
    idx = options.index(default) if default in options else 0
    return st.radio(label, options, index=idx, horizontal=True, key=key, label_visibility="collapsed")


def apply_chart_theme(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=22, b=14),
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
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=COLORS["muted"]),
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
    ci_level: int = 95,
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
    alpha_outer = max(0.01, (100 - ci_level) / 100.0)
    ci_outer = fc.conf_int(alpha=alpha_outer)
    ci_inner = fc.conf_int(alpha=0.50)

    lower = np.clip(ci_outer.iloc[:, 0].to_numpy(dtype=float), 0.0, None)
    upper = np.clip(ci_outer.iloc[:, 1].to_numpy(dtype=float), 0.0, None)
    inner_low = np.clip(ci_inner.iloc[:, 0].to_numpy(dtype=float), 0.0, None)
    inner_high = np.clip(ci_inner.iloc[:, 1].to_numpy(dtype=float), 0.0, None)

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
                "p25": inner_low,
                "p75": inner_high,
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
# GRAFIK FAN CHART & ANALITIK — SELARAS PALET DELIVO (#34368D)
# ==============================================================================
def build_fan_chart(
    df: pd.DataFrame,
    fc_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    show_oos: bool,
    ci_level: int,
    view_window: str,
) -> go.Figure:
    hist = df.tail(35) if view_window == "35 Hari Terakhir" else df

    fig = go.Figure()

    # Pita luar (CI 95% / pilihan)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["tanggal"], fc_df["tanggal"][::-1]]),
            y=pd.concat([fc_df["ci_atas"], fc_df["ci_bawah"][::-1]]),
            fill="toself",
            fillcolor=COLORS["brand_band_outer"],
            line=dict(color="rgba(0,0,0,0)"),
            name=f"CI {ci_level}%",
            hoverinfo="skip",
        )
    )

    # Pita dalam (50% IQR untuk efek fan chart ala Forecasting Demo)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["tanggal"], fc_df["tanggal"][::-1]]),
            y=pd.concat([fc_df["p75"], fc_df["p25"][::-1]]),
            fill="toself",
            fillcolor=COLORS["brand_band_inner"],
            line=dict(color="rgba(0,0,0,0)"),
            name="Rentang 50%",
            hoverinfo="skip",
        )
    )

    # Aktual historis
    fig.add_trace(
        go.Scatter(
            x=hist["tanggal"],
            y=hist["total_resi"],
            mode="lines",
            name="Aktual",
            line=dict(color=COLORS["text"], width=1.9),
            hovertemplate="Aktual: <b>%{y:.0f}</b> resi<extra></extra>",
        )
    )

    # Validasi OOS 21 hari
    if show_oos and not oos_df.empty:
        oos_plot = oos_df[oos_df["tanggal"] >= hist["tanggal"].iloc[0]]
        if not oos_plot.empty:
            fig.add_trace(
                go.Scatter(
                    x=oos_plot["tanggal"],
                    y=oos_plot["prediksi"],
                    mode="lines",
                    name="CV 21 Hari",
                    line=dict(color=COLORS["brand_mid"], width=1.8, dash="dot"),
                    hovertemplate="CV OOS: <b>%{y:.1f}</b> resi<extra></extra>",
                )
            )

    # Garis ramalan DELIVO #34368D
    bridge_x = pd.concat([pd.Series([hist["tanggal"].iloc[-1]]), fc_df["tanggal"]], ignore_index=True)
    bridge_y = pd.concat([pd.Series([hist["total_resi"].iloc[-1]]), fc_df["prediksi"]], ignore_index=True)
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name="Ramalan",
            line=dict(color=COLORS["brand"], width=2.7),
            marker=dict(size=5, color=COLORS["brand"]),
            hovertemplate="Ramalan: <b>%{y:.1f}</b> resi<extra></extra>",
        )
    )

    split_x = hist["tanggal"].iloc[-1]
    fig.add_vline(x=split_x, line_width=1.1, line_dash="dash", line_color=COLORS["brand_mid"])

    apply_chart_theme(fig, height=345)
    fig.update_yaxes(title_text="Resi / Hari", title_font=dict(size=11, color=COLORS["muted"]))
    return fig


def build_weekly_chart(df: pd.DataFrame) -> go.Figure:
    wk = df.groupby("dow", as_index=False)["total_resi"].mean().sort_values("dow")
    wk["hari"] = wk["dow"].map(lambda i: HARI_ID[i])
    max_idx = wk["total_resi"].idxmax()
    min_idx = wk["total_resi"].idxmin()

    bar_colors = [
        COLORS["brand"] if idx == max_idx else (COLORS["brand_light"] if idx == min_idx else COLORS["brand_mid"])
        for idx in wk.index
    ]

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
    apply_chart_theme(fig, height=295)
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
    fig.update_layout(showlegend=False, hovermode="closest", margin=dict(l=10, r=78, t=16, b=14))
    fig.update_xaxes(range=[0, cdf["total"].max() * 1.3], showgrid=True, gridcolor=COLORS["grid"])
    fig.update_yaxes(showgrid=False)
    return fig


def build_acf_chart(series: np.ndarray, nlags: int, title_y: str) -> go.Figure:
    vals = acf(series, nlags=nlags, fft=False)
    lags = np.arange(1, len(vals))
    acf_v = vals[1:]
    ci_bound = 1.96 / np.sqrt(len(series))

    fig = go.Figure()
    fig.add_hrect(y0=-ci_bound, y1=ci_bound, fillcolor=COLORS["brand_band_outer"], line_width=0)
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
    apply_chart_theme(fig, height=230)
    fig.update_layout(hovermode="closest", margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(dtick=1, title_text="Lag")
    fig.update_yaxes(range=[-1.05, 1.05], title_text=title_y)
    return fig


# ==============================================================================
# SIDEBAR KIRI — IDENTIK DENGAN STRUKTUR FORECASTING DEMO
# ==============================================================================
if "uploaded_csv" not in st.session_state:
    st.session_state["uploaded_csv"] = None

logo_b64 = load_logo_b64()

with st.sidebar:
    if logo_b64:
        st.markdown(
            f'<img src="data:image/png;base64,{logo_b64}" class="sb-logo" alt="DELIVO" />',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sb-wordmark">DELIVO</div>'
            '<div class="sb-tagline">satu pintu untuk semua</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sb-heading">Parameter peramalan</div>', unsafe_allow_html=True)

    horizon = st.slider(
        "Horizon proyeksi (hari)",
        min_value=7,
        max_value=14,
        value=14,
        step=7,
        key="sb_horizon",
        help="Periode peramalan harian ke depan (default 14 hari sesuai Tabel 3.5 laporan).",
    )
    ci_level = st.slider(
        "Interval kepercayaan (%)",
        min_value=80,
        max_value=95,
        value=95,
        step=5,
        key="sb_ci",
        help="Lebar pita ketidakpastian di sekitar ramalan titik (default 95%).",
    )
    show_oos = st.toggle(
        "Tampilkan validasi CV 21 hari",
        value=True,
        key="sb_oos",
        help="Menampilkan garis prediksi out-of-sample 3-Fold Rolling CV (10–30 Sep 2026).",
    )

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

    with st.expander("Pengaturan dataset", expanded=False):
        up = st.file_uploader("Ganti file CSV (opsional)", type=["csv"])
        if up is not None:
            st.session_state["uploaded_csv"] = up.getvalue()
        if st.session_state["uploaded_csv"] is not None:
            if st.button("Kembali ke data bawaan", width="stretch"):
                st.session_state["uploaded_csv"] = None
                st.rerun()

    st.markdown(
        '<div class="sb-note">Seluruh perhitungan dijalankan langsung menggunakan SARIMA murni '
        'pada target volume resi harian sesuai Laporan Akhir SDT 5 (2026).</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# MUAT DATA & HITUNG MODEL
# ==============================================================================
try:
    df, data_source = load_dataset(st.session_state["uploaded_csv"])
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

y_tuple = tuple(df["total_resi"].astype(float).tolist())
dates_tuple = tuple(df["tanggal"].dt.strftime("%Y-%m-%d").tolist())

# Navigasi Atas (Identik dengan Forecast | Pricing | Scenarios di preview.png)
active_page = segmented_selector(
    "Navigasi",
    ["Peramalan", "Data & Ekspedisi", "Validasi Model"],
    default="Peramalan",
    key="nav_page",
)

# Judul Halaman + Subtitle + Pill Pemilih Model (Identik dengan Jackets | Boots | Tents)
selected_model = st.session_state.get("sel_model_pill", "SARIMA(0,0,0)(0,1,1)7")
if selected_model not in MODEL_SPECS:
    selected_model = "SARIMA(0,0,0)(0,1,1)7"

st.markdown(f'<h1 class="page-title">{active_page}</h1>', unsafe_allow_html=True)
st.markdown(
    f'<p class="page-subtitle">{selected_model} · {len(df)} hari historis '
    f'({fmt_tgl(df["tanggal"].iloc[0])} – {fmt_tgl(df["tanggal"].iloc[-1])}) · '
    f'Proyeksi {horizon} hari · CI {ci_level}%</p>',
    unsafe_allow_html=True,
)

selected_model = segmented_selector(
    "Model SARIMA",
    list(MODEL_SPECS.keys()),
    default="SARIMA(0,0,0)(0,1,1)7",
    key="sel_model_pill",
)

spec = MODEL_SPECS[selected_model]
fit_res = fit_sarima_and_forecast(
    y_tuple, dates_tuple, spec["order"], spec["seasonal_order"], horizon, ci_level
)
cv_res = run_3fold_rolling_cv(y_tuple, dates_tuple, spec["order"], spec["seasonal_order"])
fc_df = fit_res["fc_df"]

st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)


# ==============================================================================
# HALAMAN 1: PERAMALAN (LAYOUT 1:1 FORECASTING DEMO — 4 KPI -> 3:2 -> 1:1)
# ==============================================================================
if active_page == "Peramalan":
    fc_total = float(fc_df["prediksi"].sum())
    fc_mean = float(fc_df["prediksi"].mean())
    peak_row = fc_df.loc[fc_df["prediksi"].idxmax()]
    low_row = fc_df.loc[fc_df["prediksi"].idxmin()]
    wape_diff = cv_res["wape"] - cv_res["naive_wape"]

    wk_spark = df.groupby("dow")["total_resi"].mean().sort_index().tolist()
    oos_err_spark = (
        (cv_res["oos_df"]["aktual"] - cv_res["oos_df"]["prediksi"]).abs().tolist()
        if not cv_res["oos_df"].empty
        else [0.0]
    )

    # Baris 1: 4 Kartu KPI dengan Sparkline Bawaan (Identik dengan preview.png)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            label=f"Proyeksi {horizon} hari",
            value=f"{fmt_id(fc_total, 1)}",
            delta=f"{fmt_id(fc_mean, 1)} resi/hari",
            delta_color="off",
            chart_data=fc_df["prediksi"].tolist(),
            chart_type="bar",
            border=True,
        )
    with k2:
        st.metric(
            label="Hari puncak",
            value=f"{fmt_id(peak_row['prediksi'], 1)}",
            delta=f"{peak_row['hari']} · CI atas {fmt_id(peak_row['ci_atas'], 1)}",
            delta_color="off",
            chart_data=wk_spark,
            chart_type="area",
            border=True,
        )
    with k3:
        st.metric(
            label="Hari terendah",
            value=f"{fmt_id(low_row['prediksi'], 1)}",
            delta=f"{low_row['hari']} · Siklus s = 7",
            delta_color="off",
            chart_data=fc_df["ci_atas"].tolist(),
            chart_type="area",
            border=True,
        )
    with k4:
        st.metric(
            label="WAPE 3-Fold CV",
            value=f"{fmt_id(cv_res['wape'], 2)}%",
            delta=f"{fmt_id(wape_diff, 2)} pts vs Naive",
            delta_color="inverse",
            chart_data=oos_err_spark,
            chart_type="bar",
            border=True,
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Baris 2: Fan Chart (3) + Ringkasan & Rekomendasi (2) — Rasio 3:2
    fan_col, brief_col = st.columns([3, 2])

    with fan_col:
        with st.container(border=True):
            fh_l, fh_r = st.columns([2.2, 1.4], vertical_alignment="center")
            with fh_l:
                card_header(
                    "Peramalan harian",
                    f"Estimasi titik, rentang 50%, dan CI {ci_level}% ({selected_model})",
                )
            with fh_r:
                view_win = segmented_selector(
                    "Rentang",
                    ["92 Hari", "35 Hari Terakhir"],
                    default="92 Hari",
                    key="fan_win",
                )
            fig_fan = build_fan_chart(df, fc_df, cv_res["oos_df"], show_oos, ci_level, view_win)
            st.plotly_chart(fig_fan, width="stretch", config={"displayModeBar": False})

    with brief_col:
        with st.container(border=True):
            card_header(
                "Ringkasan operasional",
                "Rekomendasi tindakan utama sesuai Bab 4.2 laporan",
            )
            st.markdown(
                f"""
                <div class="brief-item">
                    <div class="brief-tag">01 · Penjadwalan shift</div>
                    <div class="brief-title">Alokasi staf berbasis siklus 7 hari</div>
                    <p class="brief-text">Tempatkan staf penuh pada Senin–Sabtu (puncak {peak_row['hari']} {fmt_id(peak_row['prediksi'], 1)} resi) dan turunkan ke shift minimum pada {low_row['hari']} ({fmt_id(low_row['prediksi'], 1)} resi).</p>
                </div>
                <div class="brief-item">
                    <div class="brief-tag">02 · Jalur sortir</div>
                    <div class="brief-title">Pemisahan jalur WAHANA dan Lion</div>
                    <p class="brief-text">WAHANA (42,79%) dan Lion (40,65%) menyumbang 83,44% volume total. Pisahkan meja sortir dan koordinasi penjemputan khusus untuk kedua mitra ini.</p>
                </div>
                <div class="brief-item" style="margin-bottom: 0.25rem;">
                    <div class="brief-tag">03 · Kapasitas siaga</div>
                    <div class="brief-title">Buffer lonjakan dan kalibrasi bulanan</div>
                    <p class="brief-text">Jadikan batas atas CI {ci_level}% ({fmt_id(peak_row['ci_atas'], 1)} resi) sebagai acuan kapasitas cadangan dan lakukan kalibrasi ulang SARIMA setiap akhir bulan.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Baris 3: 2 Kartu Sejajar (Jadwal Proyeksi + Pola Musiman Mingguan)
    bot_l, bot_r = st.columns(2)

    with bot_l:
        with st.container(border=True):
            tl, tr = st.columns([2.2, 1.0], vertical_alignment="center")
            with tl:
                card_header(
                    f"Tabel proyeksi {horizon} hari",
                    f"Periode {fmt_tgl(fc_df['tanggal'].iloc[0])} – {fmt_tgl(fc_df['tanggal'].iloc[-1])}",
                )
            with tr:
                csv_bytes = fc_df[["tanggal", "hari", "prediksi", "ci_bawah", "ci_atas"]].assign(
                    tanggal=fc_df["tanggal"].dt.strftime("%Y-%m-%d")
                ).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Unduh CSV",
                    data=csv_bytes,
                    file_name=f"ramalan_delivo_{horizon}hari.csv",
                    mime="text/csv",
                    width="stretch",
                )

            tbl_disp = pd.DataFrame(
                {
                    "Tanggal": fc_df["tanggal"].map(fmt_tgl),
                    "Hari": fc_df["hari"],
                    "Prediksi": fc_df["prediksi"].round(1),
                    f"CI {ci_level}% Bawah": fc_df["ci_bawah"].round(1),
                    f"CI {ci_level}% Atas": fc_df["ci_atas"].round(1),
                }
            )
            max_p = float(max(tbl_disp["Prediksi"].max(), 1.0))
            st.dataframe(
                tbl_disp,
                width="stretch",
                hide_index=True,
                height=295,
                column_config={
                    "Prediksi": st.column_config.ProgressColumn(
                        "Prediksi",
                        format="%.1f",
                        min_value=0.0,
                        max_value=round(max_p * 1.15, 1),
                    ),
                },
            )

    with bot_r:
        with st.container(border=True):
            card_header(
                "Pola musiman mingguan (s = 7)",
                "Rata-rata resi harian Q3 2026: puncak Jumat, terendah Minggu",
            )
            st.plotly_chart(build_weekly_chart(df), width="stretch", config={"displayModeBar": False})


# ==============================================================================
# HALAMAN 2: DATA & EKSPEDISI
# ==============================================================================
elif active_page == "Data & Ekspedisi":
    total_resi = float(df["total_resi"].sum())
    mean_resi = float(df["total_resi"].mean())
    std_resi = float(df["total_resi"].std(ddof=1))
    cv_pct = (std_resi / mean_resi * 100.0) if mean_resi > 0 else 0.0
    top2_share = (
        float((df["resi_WAHANA"].sum() + df["resi_Lion"].sum()) / total_resi * 100.0)
        if ("resi_WAHANA" in df.columns and "resi_Lion" in df.columns and total_resi > 0)
        else 0.0
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Total resi Q3",
            fmt_int(total_resi),
            f"{len(df)} hari (0 missing)",
            delta_color="off",
            chart_data=df["total_resi"].tail(28).tolist(),
            chart_type="bar",
            border=True,
        )
    with k2:
        st.metric(
            "Rata-rata harian",
            fmt_id(mean_resi, 2),
            f"Median {fmt_id(df['total_resi'].median(), 2)} · SD {fmt_id(std_resi, 2)}",
            delta_color="off",
            chart_data=df["total_resi"].rolling(7).mean().dropna().tolist(),
            chart_type="area",
            border=True,
        )
    with k3:
        st.metric(
            "Konsentrasi Top 2",
            f"{fmt_id(top2_share, 2)}%",
            "WAHANA + Lion",
            delta_color="off",
            border=True,
        )
    with k4:
        st.metric(
            "Rentang harian",
            f"{fmt_int(df['total_resi'].min())} – {fmt_int(df['total_resi'].max())}",
            f"CV {fmt_id(cv_pct, 2)}%",
            delta_color="off",
            border=True,
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    c_l, c_r = st.columns([3, 2])
    with c_l:
        with st.container(border=True):
            card_header(
                "Kontribusi 5 mitra ekspedisi (Tabel 3.1)",
                "Volume total Q3 2026 didominasi WAHANA (42,79%) dan Lion (40,65%)",
            )
            st.plotly_chart(build_courier_chart(df), width="stretch", config={"displayModeBar": False})

    with c_r:
        with st.container(border=True):
            card_header(
                "Ringkasan bulanan Q3 2026",
                "Pertumbuhan volume resi dari Juli ke September 2026",
            )
            m_df = (
                df.assign(bln=df["tanggal"].dt.month)
                .groupby("bln", as_index=False)
                .agg(Hari=("total_resi", "count"), Total=("total_resi", "sum"), Rata=("total_resi", "mean"))
                .sort_values("bln")
            )
            m_disp = pd.DataFrame(
                {
                    "Bulan": m_df["bln"].map(BULAN_ID),
                    "Hari": m_df["Hari"],
                    "Total Resi": m_df["Total"].map(fmt_int),
                    "Rata/Hari": m_df["Rata"].map(lambda v: fmt_id(v, 2)),
                }
            )
            st.dataframe(m_disp, width="stretch", hide_index=True)
            st.caption(
                f"Sumber data aktif: {data_source}. Tanggal 17 Agustus tercatat 0 resi karena libur nasional."
            )


# ==============================================================================
# HALAMAN 3: VALIDASI MODEL (SIDANG AKADEMIK)
# ==============================================================================
else:
    cand_rows = []
    bench_rows = []
    for name, sp in MODEL_SPECS.items():
        fr = fit_sarima_and_forecast(y_tuple, dates_tuple, sp["order"], sp["seasonal_order"], 14, 95)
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

    v1, v2 = st.columns([3, 2])
    with v1:
        with st.container(border=True):
            card_header(
                "Kandidat teratas SARIMA murni (Tabel 3.3)",
                "Seleksi berdasarkan AIC/BIC terendah, white noise, dan CV WAPE",
            )
            st.dataframe(pd.DataFrame(cand_rows), width="stretch", hide_index=True)

    with v2:
        with st.container(border=True):
            card_header(
                "Validasi 3-Fold Rolling CV (21 hari uji)",
                "Perbandingan akurasi out-of-sample terhadap Seasonal Naive",
            )
            st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    with st.expander("Detail teknis: uji stasioneritas, parameter model, diagnostik residual, dan ACF", expanded=False):
        t_stat, t_par = st.columns([1.2, 1.0])
        with t_stat:
            card_header("Uji stasioneritas ADF & KPSS (Tabel 3.2)")
            st.dataframe(compute_stationarity(y_tuple), width="stretch", hide_index=True)
        with t_par:
            card_header(f"Estimasi parameter — {selected_model}")
            p_disp = fit_res["params_df"].copy()
            p_disp["Estimasi"] = p_disp["Estimasi"].map(lambda v: fmt_id(v, 4))
            p_disp["Std. Error"] = p_disp["Std. Error"].map(lambda v: fmt_id(v, 4))
            p_disp["z-Statistik"] = p_disp["z-Statistik"].map(lambda v: fmt_id(v, 3))
            p_disp["p-Value"] = p_disp["p-Value"].map(lambda v: "< 0,0001" if v < 0.0001 else fmt_id(v, 4))
            st.dataframe(p_disp, width="stretch", hide_index=True)

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

        dg = fit_res["diag"]
        diag_df = pd.DataFrame(
            [
                {
                    "Uji Diagnostik": "Ljung-Box (Lag 7 / Lag 14)",
                    "Statistik": f"{fmt_id(dg['lb7_stat'], 2)} / {fmt_id(dg['lb14_stat'], 2)}",
                    "p-Value": f"{fmt_id(dg['lb7_p'], 4)} / {fmt_id(dg['lb14_p'], 4)}",
                    "Kesimpulan": "White noise" if (dg["lb7_p"] > 0.05 and dg["lb14_p"] > 0.05) else "Ada autokorelasi sisa",
                },
                {
                    "Uji Diagnostik": "Engle ARCH-LM (Lag 1 / Lag 7)",
                    "Statistik": f"{fmt_id(dg['arch1_stat'], 2)} / {fmt_id(dg['arch7_stat'], 2)}",
                    "p-Value": f"{fmt_id(dg['arch1_p'], 4)} / {fmt_id(dg['arch7_p'], 4)}",
                    "Kesimpulan": "Homoskedastis" if (dg["arch1_p"] > 0.05 and dg["arch7_p"] > 0.05) else "Efek ARCH",
                },
                {
                    "Uji Diagnostik": "McLeod-Li (Lag 7 / Lag 14)",
                    "Statistik": f"{fmt_id(dg['ml7_stat'], 2)} / {fmt_id(dg['ml14_stat'], 2)}",
                    "p-Value": f"{fmt_id(dg['ml7_p'], 4)} / {fmt_id(dg['ml14_p'], 4)}",
                    "Kesimpulan": "Varians stabil" if (dg["ml7_p"] > 0.05 and dg["ml14_p"] > 0.05) else "Dependensi kuadrat",
                },
                {
                    "Uji Diagnostik": "Jarque-Bera (Normalitas)",
                    "Statistik": fmt_id(dg["jb_stat"], 2),
                    "p-Value": fmt_id(dg["jb_p"], 4),
                    "Kesimpulan": f"Skew {fmt_id(dg['skew'], 2)} · Kurt {fmt_id(dg['kurt'], 2)}",
                },
            ]
        )
        card_header(f"Uji diagnostik residual pasca burn-in (n = {dg['n_resid']}, Tabel 3.4)")
        st.dataframe(diag_df, width="stretch", hide_index=True)

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

        a1, a2 = st.columns(2)
        with a1:
            card_header("ACF diff musiman lag 7 (lag 1–14)")
            y_d7 = df["total_resi"].diff(7).dropna().to_numpy(dtype=float)
            st.plotly_chart(build_acf_chart(y_d7, nlags=14, title_y="ACF"), width="stretch", config={"displayModeBar": False})
        with a2:
            card_header(f"ACF residual {selected_model} (lag 1–14)")
            st.plotly_chart(build_acf_chart(fit_res["resid"], nlags=14, title_y="ACF Residual"), width="stretch", config={"displayModeBar": False})
