import os
import sys
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.decomposition import PCA

# ------------------------------------------------------------
# Real Estate Price Determinants | GUI companion to the notebook
# The analysis follows the same cleaning and feature-engineering
# decisions documented in the team's original Jupyter Notebook.
# ------------------------------------------------------------

st.set_page_config(page_title="Real Estate Analytics | USA", page_icon="🏡", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f7fb; }
.block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: #101c34; }
[data-testid="stSidebar"] * { color: #edf3ff !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { background: rgba(255,255,255,.045); border-radius: 10px; padding: 8px 10px; margin-bottom: 5px; }
.hero { background: linear-gradient(115deg,#101c34 0%,#18365c 58%,#1c6680 100%); padding: 30px 34px; border-radius: 20px; color: white; margin-bottom: 22px; box-shadow: 0 12px 32px rgba(17,38,69,.13); }
.hero h1 { font-family: Manrope,sans-serif; font-size: 2.15rem; font-weight: 800; margin: 0 0 8px 0; color: white; }
.hero p { color: #d4e4f4; margin: 0; font-size: 1rem; }
.eyebrow { text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 700; color: #78d7d0; margin-bottom: 10px; }
.section-title { font-family: Manrope,sans-serif; color: #152640; font-weight: 800; font-size: 1.35rem; margin: 8px 0 3px; }
.section-sub { color: #66758b; margin-bottom: 18px; }
.metric-card { background: white; border: 1px solid #e7edf5; border-radius: 15px; padding: 17px 19px; box-shadow: 0 4px 14px rgba(20,40,70,.035); min-height: 104px; }
.metric-label { color: #718096; font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.metric-value { color: #142844; font-family: Manrope,sans-serif; font-size: 1.65rem; font-weight: 800; margin-top: 7px; }
.insight { background: #eaf4f5; border-left: 4px solid #168b91; padding: 13px 16px; border-radius: 9px; color: #24465a; margin: 10px 0 18px; }
.note { background: #fff8e8; border: 1px solid #f4dfad; padding: 12px 15px; border-radius: 10px; color: #71551c; }
.small-muted { color: #75849a; font-size: .84rem; }
h2, h3 { font-family: Manrope,sans-serif !important; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* GLOBAL TEXT VISIBILITY FIX */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #F5F7FB !important;
    color: #17263C !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] span,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] * {
    color: #17263C !important;
    opacity: 1 !important;
}

.section-title {
    color: #102A43 !important;
}

.section-sub {
    color: #52657A !important;
}

.metric-label {
    color: #52657A !important;
}

.metric-value {
    color: #102A43 !important;
}

.insight {
    color: #24465A !important;
}

.note {
    color: #71551C !important;
}

[data-testid="stCaptionContainer"] * {
    color: #52657A !important;
    opacity: 1 !important;
}


/* FIX SIDEBAR COLORS */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] a,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
    color: #FFFFFF !important;
}

/* FIX DARK CARDS */
[data-testid="stMetric"] *,
.stMetric * {
    color: #FFFFFF !important;
}

/* MAIN CONTENT HEADINGS */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: #17365D !important;
}

/* ===== DARK NAVY GRADIENT THEME ===== */

/* Main application background */
.stApp,
[data-testid="stAppViewContainer"] {
    background: linear-gradient(
        135deg,
        #080D1C 0%,
        #101B35 45%,
        #172B50 100%
    ) !important;
    color: #FFFFFF !important;
}

/* Main content */
[data-testid="stMain"] {
    background: transparent !important;
}

[data-testid="stMain"] * {
    color: #F5F8FF;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Paragraphs and descriptions */
p, li, label,
[data-testid="stMarkdownContainer"] {
    color: #E2EAF8 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #080D1C,
        #142747
    ) !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #172B50,
        #223E68
    ) !important;
    border: 1px solid #385681 !important;
    border-radius: 14px !important;
    padding: 15px !important;
}

[data-testid="stMetric"] * {
    color: #FFFFFF !important;
}

/* Data tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #14233F !important;
    border: 1px solid #344B70 !important;
    border-radius: 12px !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #101B35 !important;
    border-radius: 12px !important;
}

.stTabs [data-baseweb="tab"] {
    color: #FFFFFF !important;
}

.stTabs [aria-selected="true"] {
    background: #2456B3 !important;
    color: #FFFFFF !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(
        135deg,
        #2456B3,
        #3979D8
    ) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
}

/* Inputs */
input, textarea,
[data-baseweb="select"] {
    background-color: #172B50 !important;
    color: #FFFFFF !important;
}

/* Captions */
[data-testid="stCaptionContainer"] * {
    color: #B9C9E3 !important;
}

/* Dividers */
hr {
    border-color: #385681 !important;
}

/* =====================================
   PREMIUM NAVY DASHBOARD - FINAL FIX
===================================== */

/* Main background */
.stApp,
[data-testid="stAppViewContainer"] {
    background: linear-gradient(
        135deg,
        #080D1C 0%,
        #101B35 50%,
        #172B50 100%
    ) !important;
}

/* Force readable white typography */
.stApp [data-testid="stMain"] p,
.stApp [data-testid="stMain"] span,
.stApp [data-testid="stMain"] label,
.stApp [data-testid="stMain"] li,
.stApp [data-testid="stMain"] h1,
.stApp [data-testid="stMain"] h2,
.stApp [data-testid="stMain"] h3,
.stApp [data-testid="stMain"] h4,
.stApp [data-testid="stMain"] strong,
.stApp [data-testid="stMain"] b,
.stApp [data-testid="stMarkdownContainer"] * {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Professional headings */
.stApp h1,
.stApp h2,
.stApp h3 {
    color: #FFFFFF !important;
    font-weight: 750 !important;
    letter-spacing: -0.4px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #070B17,
        #142747
    ) !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Premium metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #1A3158,
        #10213F
    ) !important;
    border: 1px solid #355783 !important;
    border-radius: 16px !important;
    padding: 18px !important;
    box-shadow: 0 6px 20px rgba(0,0,0,0.20) !important;
}

[data-testid="stMetric"] * {
    color: #FFFFFF !important;
}

/* Tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #142440 !important;
    border: 1px solid #385477 !important;
    border-radius: 14px !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #101B35 !important;
    border-radius: 12px;
    padding: 5px;
}

.stTabs [data-baseweb="tab"] {
    color: #FFFFFF !important;
}

.stTabs [aria-selected="true"] {
    background: #2456B3 !important;
    border-radius: 9px !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(
        135deg,
        #2456B3,
        #3979D8
    ) !important;
    color: #FFFFFF !important;
    border: 1px solid #5289DD !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: 0.2s ease;
}

.stButton button:hover {
    background: #3979D8 !important;
    border-color: #8DBBFF !important;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #142440 !important;
    color: #FFFFFF !important;
    border: 1px solid #42618B !important;
}

/* Select boxes */
[data-baseweb="select"] * {
    color: #FFFFFF !important;
}

/* Secondary descriptions */
[data-testid="stCaptionContainer"] * {
    color: #C3D1E5 !important;
}

/* Dividers */
hr {
    border-color: #344C70 !important;
    opacity: 0.7;
}

/* Links */
.stApp a {
    color: #82B5FF !important;
}

/* Charts */
.stApp svg text {
    fill: #FFFFFF !important;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #080D1C;
}

::-webkit-scrollbar-thumb {
    background: #42618B;
    border-radius: 10px;
}

/* ===== WHITE CARDS FIX ===== */

/* Streamlit containers and cards */
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] [data-testid="stContainer"],
[data-testid="stMain"] .stAlert {
    background: linear-gradient(
        145deg,
        #172B50,
        #101B35
    ) !important;
    border: 1px solid #385681 !important;
    border-radius: 14px !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #172B50 !important;
    border: 1px solid #42618B !important;
}

/* Tables */
[data-testid="stTable"],
[data-testid="stDataFrame"] {
    background: #142440 !important;
}

/* All text inside dark cards */
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] *,
[data-testid="stMain"] [data-testid="stMetric"] * {
    color: #FFFFFF !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #172B50 !important;
    color: #FFFFFF !important;
}

/* Select dropdown */
[data-baseweb="select"] > div {
    background-color: #172B50 !important;
    border-color: #42618B !important;
}

/* Radio and checkbox labels */
.stRadio label,
.stCheckbox label {
    color: #FFFFFF !important;
}

/* ===== REAL ESTATE CARDS - NAVY THEME ===== */

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1B3155, #10213D) !important;
    border: 1px solid #42618B !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 22px rgba(0,0,0,.25) !important;
}

.metric-label,
.metric-value {
    color: #FFFFFF !important;
}

/* Section headings */
.section-title {
    color: #FFFFFF !important;
}

.section-sub {
    color: #D2DDF0 !important;
}

/* Insight boxes */
.insight {
    background: linear-gradient(135deg, #173B59, #102B45) !important;
    border-left: 4px solid #42B8C5 !important;
    color: #FFFFFF !important;
}

.insight * {
    color: #FFFFFF !important;
}

/* Notes */
.note {
    background: #263653 !important;
    border: 1px solid #526B91 !important;
    color: #FFFFFF !important;
}

.note * {
    color: #FFFFFF !important;
}

/* Muted text */
.small-muted {
    color: #C4D2E7 !important;
}

/* All custom card text */
.metric-card *,
.insight *,
.note * {
    opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

@st.cache_data(show_spinner=False)
def read_uploaded_or_local(file_bytes=None, file_name=None):
    if file_bytes is not None:
        return pd.read_csv(file_bytes)
    for candidate in [DATA_DIR / "raw_sample.csv", ROOT / "raw_sample.csv", DATA_DIR / "realtor-data.csv"]:
        if candidate.exists():
            return pd.read_csv(candidate)
    return None

@st.cache_data(show_spinner="Preparing the USA Real Estate dataset. The first download may take a little while...")
def download_dataset():
    try:
        import kagglehub
        folder = kagglehub.dataset_download("ahmedshahriarsakib/usa-real-estate-dataset")
        csvs = list(Path(folder).glob("*.csv"))
        if not csvs:
            raise FileNotFoundError("No CSV file was found in the downloaded dataset.")
        full = pd.read_csv(csvs[0])
        sample = full.sample(n=min(50000, len(full)), random_state=42).reset_index(drop=True)
        sample.to_csv(DATA_DIR / "raw_sample.csv", index=False)
        return sample, None
    except Exception as exc:
        return None, str(exc)


def prepare_data(raw):
    required = {"price", "bed", "bath", "acre_lot", "house_size", "city", "state", "zip_code", "status"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError("The uploaded file is missing required columns: " + ", ".join(missing))
    df = raw.copy()
    raw_rows = len(df)
    log = [{"step": "Start (raw sample)", "rows_before": len(df), "rows_after": len(df), "rows_removed": 0}]
    before = len(df); df = df.drop_duplicates().reset_index(drop=True)
    log.append({"step": "Drop duplicate rows", "rows_before": before, "rows_after": len(df), "rows_removed": before-len(df)})
    missing_share = df.isna().mean()
    drop_cols = missing_share[missing_share > .5].index.tolist()
    before = len(df); df = df.drop(columns=drop_cols)
    log.append({"step": "Drop columns with >50% missing", "rows_before": before, "rows_after": len(df), "rows_removed": 0})
    for col in ["bed", "bath", "acre_lot", "house_size", "zip_code", "brokered_by", "street"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    if "city" in df.columns: df["city"] = df["city"].fillna("Unknown")
    before = len(df); df = df[df.price.notna() & (df.price >= 1000)].reset_index(drop=True)
    log.append({"step": "Remove missing or < $1,000 prices", "rows_before": before, "rows_after": len(df), "rows_removed": before-len(df)})
    for col, label in [("price", "price"), ("house_size", "house_size")]:
        before = len(df)
        q1, q3 = df[col].quantile(.25), df[col].quantile(.75)
        iqr = q3-q1
        df = df[df[col].between(q1-1.5*iqr, q3+1.5*iqr)].reset_index(drop=True)
        log.append({"step": f"IQR outlier removal: {label}", "rows_before": before, "rows_after": len(df), "rows_removed": before-len(df)})
    df_feat = df.copy()
    df_feat["price_per_sqft"] = df_feat["price"] / df_feat["house_size"].replace(0, np.nan)
    city_counts = df_feat["city"].value_counts()
    city_freq = df_feat["city"].map(city_counts)
    df_feat["urban_rural"] = np.where(city_freq >= city_freq.median(), "urban", "rural")
    df_feat["urban_rural_encoded"] = (df_feat["urban_rural"] == "urban").astype(int)
    # Preserve original labels for display; create encoded copies for modeling.
    df_feat["state_label"] = df_feat["state"].astype(str)
    df_feat["status_label"] = df_feat["status"].astype(str)
    df_feat["state"] = LabelEncoder().fit_transform(df_feat["state_label"])
    df_feat["status_encoded"] = LabelEncoder().fit_transform(df_feat["status_label"])
    return raw_rows, df, df_feat, pd.DataFrame(log), drop_cols


def metric(label, value):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

def money(x):
    return f"${x:,.0f}"

def header(title, subtitle):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)

# Sidebar / data setup
with st.sidebar:
    st.markdown("<div style='font-family:Manrope;font-size:1.2rem;font-weight:800;margin:8px 0 2px'>🏡 REALTY<span style='color:#75d6cf'>INSIGHTS</span></div><div style='color:#a9bad0;font-size:.75rem;margin-bottom:22px'>USA REAL ESTATE • DATA ANALYTICS</div>", unsafe_allow_html=True)
    st.markdown("**PROJECT NAVIGATION**")
    page = st.radio("Navigation", ["Overview", "Dataset & Cleaning", "Exploratory Analysis", "Feature Engineering", "Feature Selection & Model", "Probability & Statistics", "PCA Analysis", "Key Insights"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**DATA SOURCE**")
    uploaded = st.file_uploader("Upload the project CSV (optional)", type=["csv"], help="Upload raw_sample.csv or the original USA Real Estate CSV. If you do not upload one, the app attempts to download the public Kaggle dataset.")
    st.caption("The first launch may need an internet connection to download the public dataset.")

raw = read_uploaded_or_local(uploaded, uploaded.name if uploaded else None) if uploaded else read_uploaded_or_local()
load_error = None
if raw is None:
    raw, load_error = download_dataset()

if raw is None:
    st.markdown('<div class="hero"><div class="eyebrow">DATA ANALYSIS PROJECT</div><h1>USA Real Estate Price Determinants</h1><p>Explore the factors associated with property prices through data cleaning, visualization, statistical testing and PCA.</p></div>', unsafe_allow_html=True)
    st.error("The dataset could not be loaded automatically.")
    st.write("To continue, upload the CSV used in your notebook (`raw_sample.csv` or the original USA Real Estate dataset) using the uploader in the sidebar.")
    with st.expander("Technical details"):
        st.code(load_error or "Dataset not found")
    st.stop()

try:
    raw_rows, df, data, cleaning_log, dropped_columns = prepare_data(raw)
except Exception as exc:
    st.error(f"Could not prepare this dataset: {exc}")
    st.stop()

# Common computed analyses
num_cols = [c for c in ["price", "bed", "bath", "acre_lot", "house_size", "zip_code"] if c in data.columns]
all_features = [c for c in ["bed", "bath", "acre_lot", "house_size", "state", "zip_code", "urban_rural_encoded", "status_encoded", "brokered_by", "street"] if c in data.columns]
selected_features = [c for c in ["bath", "house_size", "zip_code", "state", "bed"] if c in all_features]
train_df, test_df = train_test_split(data[all_features + ["price"]], test_size=.2, random_state=42)
X_train, X_test = train_df[all_features], test_df[all_features]
y_train, y_test = train_df.price, test_df.price
mi_scaler = StandardScaler()
X_train_scaled = mi_scaler.fit_transform(X_train)
selector = SelectKBest(score_func=lambda X, y: mutual_info_regression(X, y, random_state=42), k=min(5, len(all_features))).fit(X_train_scaled, y_train)
lasso = Lasso(alpha=1000.0, random_state=42, max_iter=10000).fit(X_train_scaled, y_train)
selection = pd.DataFrame({"Feature": all_features, "Mutual Information": selector.scores_, "Lasso |coefficient|": np.abs(lasso.coef_)}).sort_values("Mutual Information", ascending=False)
model_all = LinearRegression().fit(X_train, y_train)
model_sel = LinearRegression().fit(X_train[selected_features], y_train)
pred_all = model_all.predict(X_test)
pred_sel = model_sel.predict(X_test[selected_features])
r2_all, r2_sel = r2_score(y_test, pred_all), r2_score(y_test, pred_sel)
rmse_all = np.sqrt(mean_squared_error(y_test, pred_all)); rmse_sel = np.sqrt(mean_squared_error(y_test, pred_sel))
urban_prices = data.loc[data.urban_rural == "urban", "price"]
rural_prices = data.loc[data.urban_rural == "rural", "price"]
t_stat, p_val = stats.ttest_ind(urban_prices, rural_prices, equal_var=False)
price_threshold = data.price.quantile(.70)
prob_high_4 = (data.loc[data.bed >= 4, "price"] >= price_threshold).mean()
prob_high_lt4 = (data.loc[data.bed < 4, "price"] >= price_threshold).mean()
price_sample = data.price.sample(n=min(1000, len(data)), random_state=42)
shapiro_stat, shapiro_p = stats.shapiro(price_sample)
pca_features = [c for c in ["price", "bed", "bath", "acre_lot", "house_size", "price_per_sqft"] if c in data.columns]
pca_frame = data.dropna(subset=pca_features).copy()
pca_frame["price_tier"] = pd.qcut(pca_frame.price, 4, labels=["Low", "Mid-Low", "Mid-High", "High"], duplicates="drop")
pca_scaler = StandardScaler(); pca_scaled = pca_scaler.fit_transform(pca_frame[pca_features])
pca_model = PCA(n_components=2, random_state=42); pca_scores = pca_model.fit_transform(pca_scaled)
pca_frame["PC1"], pca_frame["PC2"] = pca_scores[:,0], pca_scores[:,1]

# Hero
st.markdown(f'<div class="hero"><div class="eyebrow">DATA ANALYSIS • USA REAL ESTATE</div><h1>{"USA Real Estate Price Determinants" if page == "Overview" else page}</h1><p>Understanding what drives property prices through an end-to-end data analysis workflow.</p></div>', unsafe_allow_html=True)

if page == "Overview":
    header("Project at a glance", "A visual companion to the team's Jupyter Notebook, using the same dataset workflow and analysis methods.")
    cols = st.columns(4)
    with cols[0]: metric("Clean properties", f"{len(data):,}")
    with cols[1]: metric("Original sample", f"{raw_rows:,}")
    with cols[2]: metric("Median property price", money(data.price.median()))
    with cols[3]: metric("Features analyzed", str(len(all_features)))
    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Price distribution")
        fig = px.histogram(data, x="price", nbins=45, color_discrete_sequence=["#168b91"], marginal="box", labels={"price":"Property price (USD)"})
        fig.update_layout(template="plotly_white", height=370, bargap=.06)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Project workflow")
        stages = pd.DataFrame({"Stage":["Data acquisition","Cleaning","EDA","Feature engineering","Feature selection","Statistics","PCA"],"Status":["Complete"]*7})
        fig2 = go.Figure(go.Bar(x=[1]*7, y=stages.Stage, orientation="h", marker_color="#168b91", text="✓", textposition="inside"))
        fig2.update_layout(template="plotly_white", height=370, xaxis_visible=False, yaxis=dict(autorange="reversed"), margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig2, use_container_width=True)
    st.markdown('<div class="insight"><b>Main finding:</b> Location and property characteristics are associated with price, while the selected-feature regression model explains only a limited share of price variation. Interpret the model as an analytical baseline, not a precise valuation tool.</div>', unsafe_allow_html=True)
    st.subheader("What this dashboard covers")
    c1,c2,c3 = st.columns(3)
    with c1: st.markdown("**01 · Understand the data**  \nExplore distributions, relationships, missing values and cleaning decisions.")
    with c2: st.markdown("**02 · Test the evidence**  \nReview feature selection, regression metrics, conditional probability and hypothesis tests.")
    with c3: st.markdown("**03 · Discover structure**  \nUse PCA to visualize how property characteristics vary across listings.")

elif page == "Dataset & Cleaning":
    header("Dataset & preprocessing", "Review the input data, the cleaning log and the resulting analysis dataset.")
    c1,c2,c3 = st.columns(3)
    with c1: metric("Raw rows", f"{raw_rows:,}")
    with c2: metric("Clean rows", f"{len(df):,}")
    with c3: metric("Rows removed", f"{raw_rows-len(df):,}")
    st.subheader("Cleaning log")
    st.dataframe(cleaning_log, use_container_width=True, hide_index=True)
    st.subheader("Missing values after cleaning")
    miss = df.isna().sum().sort_values(ascending=False).reset_index(); miss.columns=["Column","Missing values"]
    miss = miss[miss["Missing values"]>0]
    if len(miss): st.plotly_chart(px.bar(miss, x="Column", y="Missing values", color_discrete_sequence=["#e5a63b"]), use_container_width=True)
    else: st.success("No missing values remain in the cleaned dataset.")
    st.subheader("Clean dataset preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.download_button("Download cleaned dataset", df.to_csv(index=False).encode("utf-8"), "clean.csv", "text/csv")
    st.download_button("Download feature-engineered dataset", data.to_csv(index=False).encode("utf-8"), "features.csv", "text/csv")
    st.caption("Cleaning follows the notebook: duplicate removal, dropping columns with more than 50% missingness, median/mode-style filling where applicable, price filtering and IQR filtering for price and house size.")

elif page == "Exploratory Analysis":
    header("Exploratory data analysis", "Investigate price, property size, bedrooms, correlations and geographic variation.")
    a,b = st.columns(2)
    with a:
        st.subheader("Property price distribution")
        fig=px.histogram(data,x="price",nbins=45,marginal="box",color_discrete_sequence=["#168b91"]); fig.update_layout(template="plotly_white",height=380); st.plotly_chart(fig,use_container_width=True)
    with b:
        st.subheader("House size distribution")
        fig=px.histogram(data,x="house_size",nbins=40,marginal="box",color_discrete_sequence=["#4e9b78"]); fig.update_layout(template="plotly_white",height=380); st.plotly_chart(fig,use_container_width=True)
    a,b=st.columns(2)
    with a:
        st.subheader("Bedrooms distribution")
        beds=data[data.bed<=8].copy(); beds["bedrooms"]=beds.bed.round().astype(int)
        fig=px.histogram(beds,x="bedrooms",color_discrete_sequence=["#df8b65"]); fig.update_layout(template="plotly_white",height=340); st.plotly_chart(fig,use_container_width=True)
    with b:
        st.subheader("House size vs. price")
        sample=data.sample(min(4000,len(data)),random_state=42)
        fig=px.scatter(sample,x="house_size",y="price",opacity=.35,color_discrete_sequence=["#4778b8"],trendline="ols"); fig.update_layout(template="plotly_white",height=340); st.plotly_chart(fig,use_container_width=True)
    st.subheader("Correlation heatmap")
    corr=data[[c for c in num_cols if c in data]].corr()
    fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto"); fig.update_layout(template="plotly_white",height=470); st.plotly_chart(fig,use_container_width=True)
    if "state_label" in data:
        state_avg=data.groupby("state_label").price.agg(["mean","count"]).query("count >= 30").sort_values("mean",ascending=False)
        st.subheader("States with highest average prices (minimum 30 listings)")
        fig=px.bar(state_avg.head(10).sort_values("mean"),x="mean",y=state_avg.head(10).sort_values("mean").index,orientation="h",labels={"mean":"Average price (USD)","y":"State"},color_discrete_sequence=["#168b91"]); fig.update_layout(template="plotly_white",height=430); st.plotly_chart(fig,use_container_width=True)
    st.markdown('<div class="insight"><b>Interpretation:</b> Correlation describes association, not causation. The notebook reports a weak positive relationship between house size and price (r ≈ 0.25), and a moderate positive relationship for bathrooms (r ≈ 0.35).</div>',unsafe_allow_html=True)

elif page == "Feature Engineering":
    header("Feature engineering", "New variables and transformations created to support deeper analysis.")
    c1,c2,c3=st.columns(3)
    with c1: metric("Engineered variable","price_per_sqft")
    with c2: metric("Area groups", "Urban / Rural")
    with c3: metric("Encoded categories", "State · Status")
    st.subheader("Price per square foot")
    fig=px.histogram(data,x="price_per_sqft",nbins=45,color_discrete_sequence=["#168b91"]); fig.update_layout(template="plotly_white",height=350); st.plotly_chart(fig,use_container_width=True)
    st.subheader("Urban / rural proxy distribution")
    counts=data.urban_rural.value_counts().rename_axis("Area classification").reset_index(name="Listings")
    fig=px.pie(counts,names="Area classification",values="Listings",hole=.58,color_discrete_sequence=["#168b91","#e5a63b"]); fig.update_layout(template="plotly_white",height=360); st.plotly_chart(fig,use_container_width=True)
    st.markdown('<div class="note"><b>Methodological note:</b> Urban/Rural is a proxy defined from the frequency of listings per city in this dataset (above or below the median city frequency). It is not an official geographic classification.</div>',unsafe_allow_html=True)
    st.subheader("Engineered data preview")
    show=[c for c in ["price","house_size","price_per_sqft","city","urban_rural","state_label","status_label"] if c in data]
    st.dataframe(data[show].head(15),use_container_width=True)

elif page == "Feature Selection & Model":
    header("Feature selection & regression", "Compare Mutual Information and Lasso, then evaluate linear regression on all features versus the selected five.")
    st.subheader("Feature selection scores")
    fig=px.bar(selection.sort_values("Mutual Information"),x="Mutual Information",y="Feature",orientation="h",color="Mutual Information",color_continuous_scale="Tealgrn"); fig.update_layout(template="plotly_white",height=430); st.plotly_chart(fig,use_container_width=True)
    st.dataframe(selection.round(4),use_container_width=True,hide_index=True)
    st.markdown(f'<div class="insight"><b>Selected features:</b> {", ".join(selected_features)}. The notebook uses these five features for the reduced regression model.</div>',unsafe_allow_html=True)
    st.subheader("Regression model comparison")
    comparison=pd.DataFrame({"Model":["Linear Regression · all features","Linear Regression · selected 5"],"Features":[len(all_features),len(selected_features)],"Test RMSE ($)":[rmse_all,rmse_sel],"Test R²":[r2_all,r2_sel]})
    st.dataframe(comparison.style.format({"Test RMSE ($)":"${:,.0f}","Test R²":"{:.4f}"}),use_container_width=True,hide_index=True)
    a,b=st.columns(2)
    with a: metric("R² · all features",f"{r2_all:.4f}")
    with b: metric("R² · selected features",f"{r2_sel:.4f}")
    residuals=y_test-pred_sel
    fig=px.scatter(x=pred_sel,y=residuals,opacity=.35,labels={"x":"Predicted price ($)","y":"Residual (actual − predicted)"},title="Residual plot · selected-feature model"); fig.add_hline(y=0,line_dash="dash",line_color="#d65a5a"); fig.update_layout(template="plotly_white",height=400); st.plotly_chart(fig,use_container_width=True)
    st.markdown('<div class="note"><b>Model limitation:</b> The R² values are relatively low, so the linear regression explains only a limited portion of price variation. Do not present it as a highly accurate property valuation system. The engineered price_per_sqft feature is excluded from predictors because it is derived from the target price (data leakage).</div>',unsafe_allow_html=True)

elif page == "Probability & Statistics":
    header("Probability & statistical testing", "Test group differences, calculate conditional probabilities and examine price normality.")
    st.subheader("Two-sample Welch's t-test · Urban vs Rural")
    a,b,c=st.columns(3)
    with a: metric("Average urban price",money(urban_prices.mean()))
    with b: metric("Average rural price",money(rural_prices.mean()))
    with c: metric("P-value",f"{p_val:.2e}")
    fig=px.box(data,x="urban_rural",y="price",color="urban_rural",color_discrete_sequence=["#168b91","#e5a63b"],labels={"urban_rural":"Area proxy","price":"Price (USD)"}); fig.update_layout(template="plotly_white",height=390,showlegend=False); st.plotly_chart(fig,use_container_width=True)
    if p_val < .05: st.success("Decision: reject H₀ at the 5% significance level. The sample provides evidence of a difference in mean prices between the two proxy groups.")
    else: st.info("Decision: fail to reject H₀ at the 5% significance level.")
    st.caption(f"Welch t-statistic: {t_stat:.4f}. Statistical significance does not by itself establish causation.")
    st.divider()
    st.subheader("Conditional probability · P(High Price | Bedrooms ≥ 4)")
    a,b=st.columns(2)
    with a: metric("High-price threshold · 70th percentile",money(price_threshold))
    with b: metric("P(High price | 4+ bedrooms)",f"{prob_high_4*100:.2f}%")
    prob_df=pd.DataFrame({"Group":["4 or more bedrooms","Fewer than 4 bedrooms"],"Probability of high price (%)":[prob_high_4*100,prob_high_lt4*100]})
    fig=px.bar(prob_df,x="Group",y="Probability of high price (%)",text_auto=".2f",color="Group",color_discrete_sequence=["#168b91","#e5a63b"]); fig.update_layout(template="plotly_white",height=350,showlegend=False); st.plotly_chart(fig,use_container_width=True)
    st.divider()
    st.subheader("Normality test · Shapiro–Wilk")
    a,b=st.columns(2)
    with a: metric("Shapiro statistic",f"{shapiro_stat:.4f}")
    with b: metric("P-value",f"{shapiro_p:.2e}")
    fig=px.histogram(data,x="price",nbins=45,color_discrete_sequence=["#168b91"]); fig.update_layout(template="plotly_white",height=330); st.plotly_chart(fig,use_container_width=True)
    st.info("For the sampled prices, a small Shapiro–Wilk p-value indicates evidence against a normal distribution. The notebook describes the price distribution as right-skewed.")

elif page == "PCA Analysis":
    header("Principal component analysis", "Project six standardized numerical variables into two dimensions to inspect broad patterns.")
    evr=pca_model.explained_variance_ratio_
    a,b,c=st.columns(3)
    with a: metric("PC1 variance",f"{evr[0]*100:.2f}%")
    with b: metric("PC2 variance",f"{evr[1]*100:.2f}%")
    with c: metric("Combined variance",f"{evr.sum()*100:.2f}%")
    sample=pca_frame.sample(min(5000,len(pca_frame)),random_state=42)
    a,b=st.columns(2)
    with a:
        fig=px.scatter(sample,x="PC1",y="PC2",color="urban_rural",opacity=.55,color_discrete_sequence=["#168b91","#e5a63b"],title="PCA · colored by Urban/Rural"); fig.update_layout(template="plotly_white",height=440); st.plotly_chart(fig,use_container_width=True)
    with b:
        fig=px.scatter(sample,x="PC1",y="PC2",color="price_tier",opacity=.55,color_discrete_sequence=["#7895b2","#69a7a1","#e3b65c","#c86e63"],title="PCA · colored by price tier"); fig.update_layout(template="plotly_white",height=440); st.plotly_chart(fig,use_container_width=True)
    loadings=pd.DataFrame(pca_model.components_.T,index=pca_features,columns=["PC1","PC2"]).reset_index(names="Feature")
    st.subheader("Feature loadings")
    fig=px.bar(loadings.melt(id_vars="Feature",var_name="Component",value_name="Loading"),x="Feature",y="Loading",color="Component",barmode="group",color_discrete_sequence=["#168b91","#e5a63b"]); fig.update_layout(template="plotly_white",height=390); st.plotly_chart(fig,use_container_width=True)
    st.dataframe(loadings.round(3),use_container_width=True,hide_index=True)
    st.markdown('<div class="insight"><b>Interpretation:</b> The first two components summarize a substantial share of standardized feature variation. PCA is a dimensionality-reduction visualization; apparent group separation should not be treated as proof of distinct natural clusters.</div>',unsafe_allow_html=True)

elif page == "Key Insights":
    header("Key findings & recommendations", "A concise summary of the main results documented in the analysis.")
    st.subheader("Five takeaways")
    findings=[
        ("Property size and geography matter", "Bathrooms and house size show positive associations with price; average prices vary considerably across states."),
        ("A smaller feature set is simpler, but not necessarily better", f"The selected-feature model has R² = {r2_sel:.4f}, compared with {r2_all:.4f} for all available predictors."),
        ("Urban/rural proxy groups differ in this sample", f"The Welch t-test p-value is {p_val:.2e}; the operational area label is based on listing frequency by city."),
        ("Four-bedroom listings have a higher high-price share", f"P(High Price | bed ≥ 4) = {prob_high_4*100:.2f}% versus {prob_high_lt4*100:.2f}% for fewer than four bedrooms."),
        ("Price is not normally distributed", f"Shapiro–Wilk p-value = {shapiro_p:.2e}, consistent with evidence against normality in the tested sample.")]
    for i,(title,body) in enumerate(findings,1):
        st.markdown(f"**{i:02d} · {title}**  \n{body}")
        st.markdown("---")
    st.subheader("Actionable recommendations")
    st.markdown("- **Buyers:** Compare prices across states and ZIP codes before setting a budget.\n- **Sellers:** Present property size and bathroom count clearly; observed associations do not guarantee a causal price increase.\n- **Investors:** Compare price per square foot within similar areas rather than across unrelated markets.\n- **Analysts:** Consider additional location, property-condition and market variables to improve explanatory power.")
    st.markdown('<div class="note"><b>Project limitations:</b> This analysis uses a 50,000-row random sample (when downloading the full source), an Urban/Rural proxy based on listing frequency, label-encoded categories and baseline linear regression. Findings are descriptive/associational and should not be interpreted as causal conclusions.</div>',unsafe_allow_html=True)

st.markdown("<hr style='border:0;border-top:1px solid #e2e8f0;margin-top:35px'><div style='text-align:center;color:#8190a5;font-size:.78rem'>REALTY INSIGHTS · USA REAL ESTATE PRICE DETERMINANTS · DATA ANALYSIS PROJECT</div>",unsafe_allow_html=True)
