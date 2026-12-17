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
    page_title="Delivo — Analisis & Peramalan Multi-Kurir Solo",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Warna & Tema Delivo (Sans-Serif Sederhana: Inter) ──────────────────────────
NAVY = "#1A1F5C"
ROYAL = "#282F8E"
ORANGE = "#E0823E"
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
    /* 4. Filter Kurir (st.segmented_control) -> Pill Biru Delivo */
    div[data-testid="stButtonGroup"],
    div[data-baseweb="button-group"] {{
        display: inline-flex !important;
        flex-wrap: wrap !important;
        gap: 0.25rem !important;
        background: #FFFFFF !important;
        border: 1px solid {BORDER} !important;
        border-radius: 999px !important;
        padding: 0.22rem !important;
        margin-bottom: 0.55rem !important;
    }}
    div[data-testid="stButtonGroup"] button,
    div[data-baseweb="button-group"] button {{
        border: 1px solid transparent !important;
        border-radius: 999px !important;
        background: transparent !important;
        color: #475569 !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        padding: 0.3rem 0.9rem !important;
        min-height: 2rem !important;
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
    /* 5. Kartu Kontainer Streamlit (membungkus teks + sparkline menyatu) */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: #FFFFFF !important;
        border: 1px solid {BORDER} !important;
        border-radius: 14px !important;
    }}
    div[class*="st-key-kpi_"] {{
        background-color: #FFFFFF;
        border-radius: 14px;
    }}
    div[class*="st-key-kpi_"] [data-testid="stVerticalBlock"] {{
        gap: 0.35rem !important;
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
    /* Kartu Putih (untuk kartu tanpa sparkline di Tab 2 & Tab 4) */
    .delivo-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 1rem 1.15rem;
        height: 100%;
    }}
    .kpi-inner {{
        padding: 0.15rem 0.1rem 0 0.1rem;
    }}
    .card-label {{
        font-size: 0.82rem;
        font-weight: 500;
        color: #475569;
        margin-bottom: 0.35rem;
    }}
    .card-value {{
        font-size: 1.75rem;
        font-weight: 700;
        color: {NAVY};
        line-height: 1.15;
        margin-bottom: 0.45rem;
    }}
    .card-caption {{
        font-size: 0.79rem;
        color: {MUTED};
        margin-top: 0.35rem;
    }}
    .pill {{
        display: inline-block;
        padding: 0.18rem 0.6rem;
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
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helper Format Angka Indonesia ──────────────────────────────────────────────
def fmt_id(value: float, decimals: int = 2) -> str:
    s = f"{value:,.{decimals}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def kpi_card_html(label: str, value: str, badge_text: str, bg=BLUE_BG, txt=BLUE_TXT) -> str:
    return (
        f'<div class="delivo-card">'
        f'  <div class="card-label">{label}</div>'
        f'  <div class="card-value">{value}</div>'
        f'  <span class="pill" style="background:{bg};color:{txt};">{badge_text}</span>'
        f'</div>'
    )


def render_kpi_with_sparkline(
    card_id: str,
    label: str,
    value: str,
    badge_text: str,
    values: pd.Series,
    kind: str = "area",
    color: str = ROYAL,
    bg: str = BLUE_BG,
    txt: str = BLUE_TXT,
) -> None:
    """Kartu KPI utuh: label, angka, badge, dan sparkline di dalam satu border."""
    with st.container(border=True, key=f"kpi_{card_id}"):
        st.markdown(
            f'<div class="kpi-inner">'
            f'  <div class="card-label">{label}</div>'
            f'  <div class="card-value">{value}</div>'
            f'  <span class="pill" style="background:{bg};color:{txt};">{badge_text}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        clean_vals = pd.to_numeric(values, errors="coerce").dropna()
        fig = go.Figure()
        fill_color = "rgba(40,47,142,0.14)" if color == ROYAL else "rgba(100,116,139,0.16)"
        if kind == "bar":
            fig.add_trace(
                go.Bar(
                    y=clean_vals,
                    marker_color=color,
                    marker_line_width=0,
                    hovertemplate="%{y:,.1f}<extra></extra>",
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    y=clean_vals,
                    mode="lines",
                    line=dict(color=color, width=2, shape="spline", smoothing=0.9),
                    fill="tozeroy",
                    fillcolor=fill_color,
                    hovertemplate="%{y:,.1f}<extra></extra>",
                )
            )
        y_max = float(clean_vals.max()) * 1.18 if len(clean_vals) > 0 and float(clean_vals.max()) > 0 else 1.0
        fig.update_layout(
            height=56,
            margin=dict(l=0, r=0, t=6, b=2),
            bargap=0.35,
            xaxis=dict(visible=False, fixedrange=True),
            yaxis=dict(visible=False, fixedrange=True, range=[0, y_max]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False},
            key=f"spark_{card_id}",
        )


def courier_selector(key_suffix: str) -> str:
    options = ["Semua Kurir", "Lion", "WAHANA", "JNE", "JNT", "TIKI"]
    if hasattr(st, "segmented_control"):
        selected = st.segmented_control(
            "Filter kurir",
            options,
            default=st.session_state.get("kurir_aktif", "Semua Kurir"),
            label_visibility="collapsed",
            key=f"seg_{key_suffix}",
        )
        return selected if selected else "Semua Kurir"
    return st.radio(
        "Filter kurir",
        options,
        index=options.index(st.session_state.get("kurir_aktif", "Semua Kurir")),
        horizontal=True,
        label_visibility="collapsed",
        key=f"rad_{key_suffix}",
    )


# ── Konstanta Hari & Bulan Indonesia (Bebas Masalah Locale OS) ─────────────────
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


def tgl_id(dt: pd.Timestamp) -> str:
    return f"{dt.day} {BULAN_ID[dt.month]} {dt.year}"


# ── Load Dataset ───────────────────────────────────────────────────────────────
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


# ── Pemodelan & Validasi Dinamis ───────────────────────────────────────────────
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
def run_rolling_cv(df_raw: pd.DataFrame, target_col: str = "total_resi", test_len: int = 7, n_folds: int = 3):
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
        actual = np.array(actual, dtype=float)
        pred = np.array(pred, dtype=float)
        err = actual - pred
        mae = np.mean(np.abs(err))
        rmse = np.sqrt(np.mean(err ** 2))
        wape = (np.sum(np.abs(err)) / np.sum(actual) * 100) if np.sum(actual) > 0 else np.nan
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


# ── Sidebar Ringkas (Logo Delivo + Kontrol Esensial) ───────────────────────────
DATA_PATH = Path("dataset_final_harian_92hari.csv")
LOGO_PATH = Path("logo_delivo.png")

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
            '<div class="dataset-pill"><span>📄 dataset_final_harian_92hari.csv</span>'
            '<span style="color:#16A34A;font-weight:700;">✓</span></div>',
            unsafe_allow_html=True,
        )
    else:
        uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"], label_visibility="collapsed")
        if uploaded is None:
            st.warning("Letakkan `dataset_final_harian_92hari.csv` di folder yang sama dengan `adw_app.py`, atau unggah di atas.")
            st.stop()
        df_source = uploaded
        st.markdown(
            f'<div class="dataset-pill"><span>📄 {uploaded.name}</span>'
            '<span style="color:#16A34A;font-weight:700;">✓</span></div>',
            unsafe_allow_html=True,
        )

    if st.button("⚙️ Uji Validasi & CV", use_container_width=True):
        st.session_state["run_cv"] = True

    st.markdown(
        "<div style='font-size:0.74rem;color:#64748B;margin-top:1.4rem;'>"
        "Kelompok ADW — Sains Data SDT 5 (2026)"
        "</div>",
        unsafe_allow_html=True,
    )

df = load_data(df_source)
n_days = len(df)
min_dt, max_dt = df["tanggal"].min(), df["tanggal"].max()
periode_str = f"{tgl_id(min_dt)} – {tgl_id(max_dt)}"

# Metrik inti global untuk Tab 1 & Tab 4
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

# Dekomposisi mingguan untuk indeks hari Minggu
decomp = seasonal_decompose(df["total_resi"].astype(float), model="additive", period=7)
df_dec = df[["tanggal", "nama_hari_id"]].copy()
df_dec["seasonal"] = decomp.seasonal.values
sunday_idx = float(df_dec.loc[df_dec["nama_hari_id"] == "Minggu", "seasonal"].mean())

# Fit model global SARIMAX resi & SARIMA omzet
X_full = df[["is_holiday", "is_payday"]].astype(float)
model_resi_global = SARIMAX(df["total_resi"].astype(float), exog=X_full, order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
model_omz_global = SARIMAX(df["omzet_juta"].astype(float), order=(0, 0, 0), seasonal_order=(1, 1, 1, 7)).fit(disp=False)
cv_default = run_rolling_cv(df, target_col="total_resi", test_len=7, n_folds=3)
wape_sarimax = float(cv_default.loc[cv_default["Model"].str.contains("SARIMAX"), "CV WAPE (%)"].iloc[0])

future_dates = pd.date_range(start=max_dt + pd.Timedelta(days=1), periods=horizon, freq="D")
X_future_global = pd.DataFrame(
    {
        "is_holiday": 0.0,
        "is_payday": future_dates.day.isin([25, 26, 27, 28, 29, 30, 31, 1, 2]).astype(float),
    }
)
fc_resi_g = model_resi_global.get_forecast(steps=horizon, exog=X_future_global)
fc_omz_g = model_omz_global.get_forecast(steps=horizon)
pred_resi_g_sum = float(np.maximum(0, fc_resi_g.predicted_mean.values).sum())
pred_omz_g_sum = float(np.maximum(0, fc_omz_g.predicted_mean.values).sum())

# ── Navigasi 4 Tab Utama ───────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📄 Deskripsi Data",
        "📈 Uji Stasioner & Model",
        "📊 Hasil & Uji Peramalan",
        "🏅 Rekomendasi",
    ]
)

# ==============================================================================
# TAB 1: DESKRIPSI DATA
# ==============================================================================
with tab1:
    st.markdown('<div class="page-title">Deskripsi Data</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Multi-Kurir Solo · 5 Kurir · Data {n_days} Hari ({periode_str})</div>', unsafe_allow_html=True)

    kurir_t1 = courier_selector("t1")
    st.session_state["kurir_aktif"] = kurir_t1

    if kurir_t1 == "Semua Kurir":
        s_resi = df["total_resi"].astype(float)
        s_omz = df["omzet_juta"].astype(float)
        val_resi = fmt_id(s_resi.sum(), 0)
        badge_resi = f"Rata-rata {fmt_id(s_resi.mean(), 1)}/hr"
        val_omz = f"Rp {fmt_id(s_omz.sum(), 2)} Jt"
        badge_omz = f"Lion {fmt_id(lion_share, 1)}%"
        if "total_berat_kg" in df.columns:
            s_berat = df["total_berat_kg"].astype(float)
            val_berat = f"{fmt_id(s_berat.mean(), 1)} kg/hr"
            badge_berat = f"Median {fmt_id(s_berat.median(), 1)} kg/hr"
        else:
            s_berat = s_resi
            val_berat = "-"
            badge_berat = "Data berat tidak tersedia"
        lbl3 = "Rata-rata Berat"
    else:
        s_resi = df[f"resi_{kurir_t1}"].astype(float)
        s_omz = df[f"omzet_{kurir_t1}"].astype(float) / 1e6
        val_resi = fmt_id(s_resi.sum(), 0)
        badge_resi = f"Porsi {fmt_id(s_resi.sum() / tot_resi_all * 100, 1)}%"
        val_omz = f"Rp {fmt_id(s_omz.sum(), 2)} Jt"
        badge_omz = f"Porsi {fmt_id(s_omz.sum() / tot_omz_all * 100, 1)}%"
        avg_per_resi = (s_omz.sum() * 1e6 / s_resi.sum()) if s_resi.sum() > 0 else 0.0
        val_berat = f"Rp {fmt_id(avg_per_resi / 1000, 1)} Rb"
        badge_berat = "Rata-rata omzet/resi"
        s_berat = s_omz
        lbl3 = "Nilai per Resi"

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_with_sparkline("t1_resi", f"Total Resi ({n_days} Hr)", val_resi, badge_resi, s_resi.tail(20), kind="bar", color=ROYAL)
    with c2:
        render_kpi_with_sparkline("t1_omz", f"Total Omzet ({n_days} Hr)", val_omz, badge_omz, s_omz.tail(20), kind="area", color=ROYAL)
    with c3:
        render_kpi_with_sparkline("t1_berat", lbl3, val_berat, badge_berat, s_berat.tail(20), kind="area", color="#64748B", bg="#EEF2F9", txt="#475569")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)

    with col_l:
        with st.container(border=True):
            st.markdown("**Volume Resi vs Omzet per Kurir**")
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
                height=310,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", color=NAVY),
                yaxis=dict(title=dict(text="Resi", font=dict(color=ROYAL)), gridcolor="#EEF2F9"),
                yaxis2=dict(
                    title=dict(text="Omzet (Rp Jt)", font=dict(color=ORANGE)),
                    overlaying="y",
                    side="right",
                    showgrid=False,
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        with st.container(border=True):
            st.markdown(f"**Pola Mingguan Volume Resi ({kurir_t1})**")
            fig_box = go.Figure()
            for day in HARI_SHORT:
                vals = df.loc[df["hari_singkat"] == day, "total_resi" if kurir_t1 == "Semua Kurir" else f"resi_{kurir_t1}"]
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
                height=310,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", color=NAVY),
                yaxis=dict(title="Resi/Hari", gridcolor="#EEF2F9"),
                showlegend=False,
            )
            st.plotly_chart(fig_box, use_container_width=True)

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
# TAB 2: UJI STASIONER & MODEL
# ==============================================================================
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
            f'  <div class="card-label"><strong>Uji ADF — Data Level</strong></div>'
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
            f'  <div class="card-label"><strong>Uji ADF — Diff Musiman (D=1, s=7)</strong></div>'
            f'  <div class="card-value" style="font-size:1.55rem;">p = {fmt_id(adf_s7[1], 4)} '
            f'    <span class="pill" style="background:{st_bg2};color:{st_tx2};vertical-align:middle;">{st_lbl2}</span>'
            f'  </div>'
            f'  <div class="card-caption">Statistik ADF = {fmt_id(adf_s7[0], 3)} · Autokorelasi musiman mingguan tertangani.</div>'
            f'</div>',
            unsafe_allow_html=True,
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

    # Uji Asumsi Residual Model Terbaik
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

# ==============================================================================
# TAB 3: HASIL & UJI PERAMALAN
# ==============================================================================
with tab3:
    st.markdown('<div class="page-title">Hasil & Uji Peramalan</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-sub">Multi-Kurir Solo · 5 Kurir · Data {n_days} Hari ({periode_str}) · SARIMAX(0,0,0)(0,1,1)7</div>',
        unsafe_allow_html=True,
    )

    kurir_t3 = courier_selector("t3")
    st.session_state["kurir_aktif"] = kurir_t3

    if kurir_t3 == "Semua Kurir":
        y_resi = df["total_resi"].astype(float)
        y_omz = df["omzet_juta"].astype(float)
        m_resi = model_resi_global
        m_omz = model_omz_global
        fc_r = m_resi.get_forecast(steps=horizon, exog=X_future_global)
        fc_o = m_omz.get_forecast(steps=horizon)
        cv_df_active = cv_default
        badge_wape = f"WAPE {fmt_id(wape_sarimax, 2)}%"
    else:
        y_resi = df[f"resi_{kurir_t3}"].astype(float)
        y_omz = df[f"omzet_{kurir_t3}"].astype(float) / 1e6
        m_resi = SARIMAX(y_resi, exog=X_full, order=(0, 0, 0), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
        m_omz = SARIMAX(y_omz, order=(0, 0, 0), seasonal_order=(1, 1, 1, 7)).fit(disp=False)
        fc_r = m_resi.get_forecast(steps=horizon, exog=X_future_global)
        fc_o = m_omz.get_forecast(steps=horizon)
        cv_df_active = run_rolling_cv(df, target_col=f"resi_{kurir_t3}", test_len=7, n_folds=3)
        wape_k = float(cv_df_active.loc[cv_df_active["Model"].str.contains("SARIMAX"), "CV WAPE (%)"].iloc[0])
        badge_wape = f"WAPE {fmt_id(wape_k, 2)}%"

    r_mean = np.maximum(0, fc_r.predicted_mean.values)
    r_ci = fc_r.conf_int(alpha=0.05)
    r_low, r_high = np.maximum(0, r_ci.iloc[:, 0].values), np.maximum(0, r_ci.iloc[:, 1].values)

    o_mean = np.maximum(0, fc_o.predicted_mean.values)
    o_ci = fc_o.conf_int(alpha=0.05)
    o_low, o_high = np.maximum(0, o_ci.iloc[:, 0].values), np.maximum(0, o_ci.iloc[:, 1].values)

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_with_sparkline("t3_resi", f"Proyeksi Resi ({horizon} Hr)", fmt_id(r_mean.sum(), 1), badge_wape, pd.Series(r_mean), kind="bar", color=ROYAL)
    with k2:
        render_kpi_with_sparkline("t3_omz", f"Proyeksi Omzet ({horizon} Hr)", f"Rp {fmt_id(o_mean.sum(), 2)} Jt", "SARIMA Omzet", pd.Series(o_mean), kind="area", color=ROYAL)
    with k3:
        render_kpi_with_sparkline("t3_hist", "Total Data Historis", f"{fmt_id(y_resi.sum(), 0)} resi", f"Rp {fmt_id(y_omz.sum(), 2)} Jt", y_resi.tail(20), kind="area", color="#64748B", bg="#EEF2F9", txt="#475569")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3, 1])
        with hdr_l:
            st.markdown(f"**Ramalan Harian {horizon} Hari ke Depan**")
            st.caption(
                f"Prediksi SARIMAX + is_holiday + is_payday · Interval kepercayaan 95% "
                f"({tgl_id(future_dates[0])} – {tgl_id(future_dates[-1])})"
            )
        with hdr_r:
            mode = st.radio("Metrik", ["Resi", "Omzet"], horizontal=True, label_visibility="collapsed", key="toggle_metrik")

        if mode == "Resi":
            hist_vals, f_vals, f_low, f_high, y_title = y_resi, r_mean, r_low, r_high, "Resi / Hari"
            avg_normal = float(df.loc[(df["nama_hari_id"] != "Minggu") & (df["is_holiday"] == 0) & (df["is_payday"] == 0),
                                      "total_resi" if kurir_t3 == "Semua Kurir" else f"resi_{kurir_t3}"].mean())
            model_lbl = "Prediksi SARIMAX"
        else:
            hist_vals, f_vals, f_low, f_high, y_title = y_omz, o_mean, o_low, o_high, "Omzet (Rp Juta)"
            avg_normal = float(y_omz[(df["nama_hari_id"] != "Minggu") & (df["is_holiday"] == 0) & (df["is_payday"] == 0)].mean())
            model_lbl = "Prediksi SARIMA Omzet"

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
                mode="lines", name=model_lbl,
                line=dict(color=ROYAL, width=2.4),
            )
        )
        fig_fc.add_hline(
            y=avg_normal,
            line_dash="dot",
            line_color=ORANGE,
            line_width=1.8,
            annotation_text="Rata-rata normal",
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
            text=f"{max_dt.day} {BULAN_ID[max_dt.month]}",
            showarrow=False, font=dict(size=11, color=MUTED),
        )
        fig_fc.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=28, b=10),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", color=NAVY),
            yaxis=dict(title=y_title, gridcolor="#EEF2F9"),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
            hovermode="x unified",
        )
        st.plotly_chart(fig_fc, use_container_width=True)

    show_cv = st.session_state.get("run_cv", False)
    with st.expander(f"📋 Hasil Uji Validasi 3-Fold Rolling CV ({kurir_t3})", expanded=show_cv):
        st.dataframe(
            cv_df_active.style.format(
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

    with st.expander(f"📅 Tabel Prediksi Harian ({tgl_id(future_dates[0])} – {tgl_id(future_dates[-1])})"):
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

# ==============================================================================
# TAB 4: REKOMENDASI
# ==============================================================================
with tab4:
    st.markdown('<div class="page-title">Rekomendasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Strategi Operasional & Kemitraan Kurir Berbasis Temuan Data Delivo Solo</div>', unsafe_allow_html=True)

    lion_omz = float(kurir_summary.loc[kurir_summary["Kurir"] == "Lion", "Omzet_Jt"].iloc[0])
    lion_resi = int(kurir_summary.loc[kurir_summary["Kurir"] == "Lion", "Resi"].iloc[0])
    wahana_resi = int(kurir_summary.loc[kurir_summary["Kurir"] == "WAHANA", "Resi"].iloc[0])

    p_hol = float(model_resi_global.params.get("is_holiday", 0.0))
    pv_hol = float(model_resi_global.pvalues.get("is_holiday", 1.0))
    p_pay = float(model_resi_global.params.get("is_payday", 0.0))
    pv_pay = float(model_resi_global.pvalues.get("is_payday", 1.0))

    sun_pred_vals = r_mean[[d.dayofweek == 6 for d in future_dates]] if kurir_t3 == "Semua Kurir" else np.maximum(0, fc_resi_g.predicted_mean.values)[[d.dayofweek == 6 for d in future_dates]]
    sun_avg = float(np.mean(sun_pred_vals)) if len(sun_pred_vals) > 0 else float(df.loc[df["nama_hari_id"] == "Minggu", "total_resi"].mean())

    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
            f'    <span style="font-size:1.1rem;">📦</span>'
            f'    <span class="pill" style="background:{BLUE_BG};color:{BLUE_TXT};">Prioritas Tinggi</span>'
            f'  </div>'
            f'  <div class="card-label"><strong>Fokus Kemitraan Kurir</strong></div>'
            f'  <div class="card-value">{fmt_id(lion_share, 1)}% omzet</div>'
            f'  <div class="card-caption">• Lion: Rp {fmt_id(lion_omz, 2)} Jt ({fmt_id(lion_resi, 0)} resi)<br>'
            f'  • WAHANA: {fmt_id(wahana_share, 1)}% volume ({fmt_id(wahana_resi, 0)} resi)</div>'
            f'  <div class="action-note" style="background:{BLUE_BG};color:{BLUE_TXT};">'
            f'    Prioritaskan SLA Lion & efisiensi paket ritel WAHANA.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
            f'    <span style="font-size:1.1rem;">📅</span>'
            f'    <span class="pill" style="background:{ORANGE_BG};color:{ORANGE_TXT};">Efisiensi Biaya</span>'
            f'  </div>'
            f'  <div class="card-label"><strong>Operasional Hari Minggu</strong></div>'
            f'  <div class="card-value">{fmt_id(sunday_idx, 1)} resi</div>'
            f'  <div class="card-caption">• Indeks musiman Minggu: {fmt_id(sunday_idx, 2)} resi<br>'
            f'  • Prediksi Minggu: ~{fmt_id(sun_avg, 1)} resi/hari</div>'
            f'  <div class="action-note" style="background:{ORANGE_BG};color:{ORANGE_TXT};">'
            f'    Terapkan shift minimal / skeletal staff tiap Minggu.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    r3, r4 = st.columns(2)
    with r3:
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
            f'    <span style="font-size:1.1rem;">🏷️</span>'
            f'    <span class="pill" style="background:{TEAL_BG};color:{TEAL_TXT};">Peluang Promo</span>'
            f'  </div>'
            f'  <div class="card-label"><strong>Strategi Masa Payday</strong></div>'
            f'  <div class="card-value">{fmt_id(p_pay, 1)} resi/hr</div>'
            f'  <div class="card-caption">• Tgl 25–2 lebih sepi ({fmt_id(g_payday.mean(), 2)} vs {fmt_id(g_normal.mean(), 2)} resi)<br>'
            f'  • Uji t: p = {fmt_id(t_pval, 3)} · SARIMAX: p = {fmt_id(pv_pay, 3)}</div>'
            f'  <div class="action-note" style="background:{TEAL_BG};color:{TEAL_TXT};">'
            f'    Buat promo diskon / bundling UMKM tgl 25–2.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r4:
        pv_hol_str = "< 0,001" if pv_hol < 0.001 else f"= {fmt_id(pv_hol, 3)}"
        st.markdown(
            f'<div class="delivo-card">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">'
            f'    <span style="font-size:1.1rem;">⚠️</span>'
            f'    <span class="pill" style="background:{ROSE_BG};color:{ROSE_TXT};">Mitigasi Risiko</span>'
            f'  </div>'
            f'  <div class="card-label"><strong>Hari Libur Nasional</strong></div>'
            f'  <div class="card-value">{fmt_id(p_hol, 1)} resi</div>'
            f'  <div class="card-caption">• Efek eksogen signifikan (p {pv_hol_str})<br>'
            f'  • Berdampak besar pada antrean pickup</div>'
            f'  <div class="action-note" style="background:{ROSE_BG};color:{ROSE_TXT};">'
            f'    Tunda pickup massal & jadwalkan pemeliharaan.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="info-banner" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.6rem;margin-top:0.9rem;">'
        f'  <strong>Ringkasan Proyeksi ({tgl_id(future_dates[0])} – {tgl_id(future_dates[-1])})</strong>'
        f'  <div style="display:flex;flex-wrap:wrap;gap:0.5rem;">'
        f'    <span class="pill" style="background:{BLUE_BG};color:{BLUE_TXT};">Volume: {fmt_id(pred_resi_g_sum, 1)} resi</span>'
        f'    <span class="pill" style="background:{TEAL_BG};color:{TEAL_TXT};">Omzet: Rp {fmt_id(pred_omz_g_sum, 2)} Jt</span>'
        f'    <span class="pill" style="background:#EEF2F9;color:{NAVY};">Model: SARIMAX (WAPE {fmt_id(wape_sarimax, 2)}%)</span>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )
