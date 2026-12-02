"""共用：資料載入、session 狀態、統計工具。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

_HERE = Path(__file__).resolve().parent
# 預設讀取「期中報告/報告產出/data」；若 app 旁邊有自己的 data/ 資料夾則優先使用
DATA = next((d for d in (_HERE / "data", _HERE.parents[1] / "報告產出" / "data")
             if (d / "saml_accounts_clean.csv").exists()), _HERE / "data")
TARGET = "Is_suspicious_account"

FACETS = {  # 與報告 p.9 七大面向相同：25 個建模變數
    "① 資金流量": [("n_out", "轉出筆數"), ("n_in", "轉入筆數"), ("amt_out_sum", "轉出總額"), ("amt_in_sum", "轉入總額"),
                 ("passthrough_ratio", "過水比例")],
    "② 金額型態": [("amt_mean", "平均金額"), ("amt_sd", "金額標準差"), ("amt_max", "最大金額"),
                 ("near_threshold_share", "近門檻金額占比")],
    "③ 網路結構": [("n_counterparty_out", "收款對象數"), ("n_counterparty_in", "付款對象數"), ("account_role", "帳戶角色")],
    "④ 支付方式": [("cash_deposit_share", "現金存入占比"), ("cash_withdrawal_share", "現金提領占比"),
                 ("main_payment_type", "主要支付方式")],
    "⑤ 地理與幣別": [("cross_border_share", "跨境占比"), ("foreign_location_share", "涉外銀行占比"),
                  ("currency_mismatch_share", "異幣別占比")],
    "⑥ 時間行為": [("active_days", "活躍天數"), ("tx_per_active_day", "每日交易筆數"), ("night_share", "夜間占比"),
                 ("weekend_share", "週末占比"), ("median_dwell_hours", "資金停留時間")],
    "⑦ 活躍度（控制變數）": [("n_tx", "總交易筆數"), ("activity_band", "活躍度級距")],
}
ID_COL = "account_id"
C_NORMAL, C_SUSP = "#257de0", "#f47230"
GROUP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ORDER_ACTIVITY = ["01) 1-5", "02) 6-20", "03) 21-50", "04) 51-100", "05) 101-500", "06) 501+"]


# ---------------------------------------------------------------- 載入
@st.cache_data(show_spinner="載入帳戶資料 ...")
def load_default() -> pd.DataFrame:
    return pd.read_csv(DATA / "saml_accounts_clean.csv")


@st.cache_data
def load_codebook() -> pd.DataFrame:
    return pd.read_csv(DATA / "codebook.csv")


@st.cache_data
def load_meta() -> dict:
    return json.loads((DATA / "sampling_metadata.json").read_text(encoding="utf-8"))


@st.cache_data
def load_label_info() -> pd.DataFrame:
    return pd.read_csv(DATA / "saml_accounts_label_info.csv").set_index(ID_COL)


@st.cache_data(show_spinner="讀取該帳戶交易 ...")
def load_account_tx(account: int) -> pd.DataFrame:
    f = DATA / "saml_accounts_tx.parquet"
    a = pd.read_parquet(f, filters=[("Sender_account", "==", account)])
    b = pd.read_parquet(f, filters=[("Receiver_account", "==", account)])
    a["方向"], b["方向"] = "轉出", "轉入"
    t = pd.concat([a, b], ignore_index=True)
    t["ts"] = pd.to_datetime(t["Date"].astype(str) + " " + t["Time"].astype(str))
    t["對手帳戶"] = np.where(t["方向"] == "轉出", t["Receiver_account"], t["Sender_account"])
    return t.sort_values("ts")


def init_state() -> None:
    """data_raw：載入的原始資料；data_step1：PART 1 後；data_clean：PART 2 後（最終）。"""
    if "data_raw" not in st.session_state:
        st.session_state.data_raw = load_default()
        st.session_state.data_source = "預設：saml_accounts_clean.csv（158,040 個帳戶）"
    if "codebook" not in st.session_state:
        st.session_state.codebook = build_codebook(st.session_state.data_raw)


def current_df() -> pd.DataFrame:
    for k in ("data_clean", "data_step1", "data_raw"):
        if k in st.session_state:
            return st.session_state[k]
    init_state()
    return st.session_state.data_raw


def current_stage() -> str:
    if "data_clean" in st.session_state:
        return "PART 2 完成（最終清理資料）"
    if "data_step1" in st.session_state:
        return "PART 1 完成（變數已處理）"
    df = st.session_state.get("data_raw")
    if df is not None and "Is_laundering" in df.columns and TARGET not in df.columns:
        return "📄 原始交易資料（V1 對照，12 欄）"
    return "帳戶層級資料（未經 PART 1／2 處理）"


# ---------------------------------------------------------------- 變數型態
def guess_type(s: pd.Series, name: str) -> str:
    if name == ID_COL or name in ("Sender_account", "Receiver_account"):
        return "ID"
    if name == TARGET:
        return "Target (Binary)"
    if pd.api.types.is_numeric_dtype(s):
        if s.dropna().nunique() <= 2:
            return "Categorical (Binary)"
        return "Numeric (Ordinal or Interval or Ratio)"
    return "Categorical (Nominal)"


def build_codebook(df: pd.DataFrame) -> pd.DataFrame:
    base = load_codebook().set_index("variable")
    rows = []
    complete_now = int(df.dropna().shape[0])
    for c in df.columns:
        miss = int(df[c].isna().sum())
        gained = int(df.drop(columns=[c]).dropna().shape[0] - complete_now)
        rows.append({
            "變數": c,
            "中文說明": base["中文說明"].get(c, ""),
            "量尺": base["量尺"].get(c, ""),
            "角色": base["角色"].get(c, ""),
            "型態": guess_type(df[c], c),
            "有效 n": int(df[c].notna().sum()),
            "缺失樣本數": miss,
            "缺失率": miss / len(df),
            "刪除後增加完整樣本數": gained,
            "缺失原因": base["缺失原因"].get(c, "") if isinstance(base["缺失原因"].get(c, ""), str) else "",
            "刪除": False,
        })
    return pd.DataFrame(rows)


def var_lists(df: pd.DataFrame, cb: pd.DataFrame | None = None) -> tuple[list[str], list[str]]:
    """回傳 (數值變數, 類別變數)，依 codebook 型態。"""
    if cb is None:
        cb = st.session_state.get("codebook", build_codebook(df))
    t = cb.set_index("變數")["型態"]
    nums = [c for c in df.columns if t.get(c, "").startswith("Numeric")]
    cats = [c for c in df.columns if t.get(c, "").startswith(("Categorical", "Target"))]
    return nums, cats


# ---------------------------------------------------------------- 統計
def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return float(lo), float(hi)


def summary(x: pd.Series) -> dict:
    x = x.dropna()
    q = x.quantile([0, 0.25, 0.5, 0.75, 1]).tolist()
    return {"n": int(x.size), "mean": x.mean(), "sd": x.std(), "min": q[0], "q1": q[1],
            "median": q[2], "q3": q[3], "max": q[4], "iqr": q[3] - q[1]}


def normality(x: pd.Series) -> dict:
    x = x.dropna()
    out = {"skew": stats.skew(x), "kurtosis": stats.kurtosis(x)}
    if x.size >= 20 and x.nunique() > 2:
        k2, p = stats.normaltest(x)
        out.update({"K2": k2, "p": p})
    else:
        out.update({"K2": np.nan, "p": np.nan})
    return out


def rank_biserial(a: np.ndarray, b: np.ndarray) -> dict:
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = len(a), len(b)
    auc = u / (n1 * n2)
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n2 - 1) * (q2 - auc**2)) / (n1 * n2))
    return {"U": u, "p": p, "r_rb": 2 * auc - 1, "lo": 2 * (auc - 1.96 * se) - 1, "hi": 2 * (auc + 1.96 * se) - 1}


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan


def cramers_v(ct: pd.DataFrame) -> dict:
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    n = ct.values.sum()
    k = min(ct.shape)
    return {"chi2": chi2, "p": p, "dof": dof, "V": np.sqrt(chi2 / (n * (k - 1))) if k > 1 else np.nan, "min_exp": exp.min()}


def effect_label(r: float) -> str:
    r = abs(r)
    return "大" if r >= 0.5 else "中" if r >= 0.3 else "小" if r >= 0.1 else "可忽略"


def fmt_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def top_k(s: pd.Series, k: int = 10) -> pd.Series:
    s = s.astype(str)
    vc = s.value_counts()
    if len(vc) <= k:
        return s
    return s.where(s.isin(set(vc.index[:k])), "其他（合併）")


def model_var_check(df: pd.DataFrame) -> tuple[int, bool]:
    """回傳（報告 25 個建模變數中有幾個在資料裡, 是否有目標變數）。"""
    have = sum(v in df.columns for vs in FACETS.values() for v, _ in vs)
    return have, TARGET in df.columns


def sidebar_status() -> None:
    df = current_df()
    with st.sidebar:
        st.caption("目前使用的資料")
        st.markdown(f"**{current_stage()}**  \n{len(df):,} 列 × {df.shape[1]} 欄")
        have, tgt = model_var_check(df)
        if have == 25 and tgt:
            st.caption("✅ 含報告的 25 個建模變數＋1 個目標（另有 account_id）")
        elif "Is_laundering" in df.columns:
            st.info("📄 目前是原始交易資料（V1 對照，12 欄）。回首頁最上方可改回報告用的 25＋1 帳戶資料。")
        else:
            st.warning(f"⚠️ 目前資料只含報告建模變數 {have}／25 個"
                       + ("" if tgt else "，且沒有目標變數") + "，不是報告用的帳戶層級資料。", icon="⚠️")
        st.caption(st.session_state.get("data_source", ""))


# ---------------------------------------------------------------- 版面樣式（與報告同色系）
CSS = """
<style>
:root{--navy:#1B2A41;--navy2:#2C4770;--orange:#F47230;--blue:#0837E2;--green:#546A2C;--bg2:#F1F4F8;}
.block-container{padding-top:2.2rem;max-width:1400px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#1B2A41 0%,#25395B 100%);}
[data-testid="stSidebar"] *{color:#E8EDF5;}
[data-testid="stSidebar"] [data-testid="stAlert"] *{color:#1B2A41 !important;}
[data-testid="stSidebarNav"] a{border-radius:10px;}
[data-testid="stSidebarNav"] a:hover{background:rgba(255,255,255,.08) !important;}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:rgba(244,114,48,.28) !important;}
[data-testid="stSidebarNav"] a[aria-current="page"] span{color:#FFFFFF !important;font-weight:700;}
[data-testid="stSidebarNavSeparator"]{border-color:rgba(255,255,255,.15);}
h2,h3{color:#1B2A41;}
[data-testid="stMetric"]{background:#FFFFFF;border:1px solid #E3E8EF;border-radius:14px;padding:14px 18px;
  box-shadow:0 2px 8px rgba(27,42,65,.06);}
[data-testid="stMetricValue"]{color:#1B2A41;font-weight:700;font-size:clamp(1.15rem,1.55vw,1.85rem) !important;}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] *{white-space:normal !important;overflow:visible !important;
  text-overflow:clip !important;overflow-wrap:anywhere;line-height:1.25;}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] *{white-space:normal !important;overflow:visible !important;
  text-overflow:clip !important;}
[data-testid="stMetricLabel"] p{color:#5F6B7A;font-weight:600;}
[data-testid="stMetric"]{padding:12px 14px;min-width:0;}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600;}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px;}
[data-testid="stExpander"] details{border-radius:12px;}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden;}
.stTabs [data-baseweb="tab"]{font-weight:600;font-size:1rem;}
.hero{background:linear-gradient(120deg,#1B2A41 0%,#2C4770 100%);border-radius:18px;padding:24px 30px 22px;
  margin:0 0 18px 0;box-shadow:0 6px 18px rgba(27,42,65,.18);}
.hero .tag{display:inline-block;background:#F47230;color:#FFFFFF;border-radius:999px;padding:3px 14px;
  font-size:.82rem;font-weight:700;margin-bottom:10px;letter-spacing:.02em;}
.hero h1{color:#FFFFFF !important;font-size:2rem;line-height:1.25;margin:0 0 6px 0;padding:0;}
.hero p{color:#C9D6EA;margin:0;font-size:1rem;line-height:1.6;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        import plotly.graph_objects as _go
        import plotly.io as _pio
        t = _go.layout.Template(_pio.templates["plotly_white"])
        t.layout.colorway = ["#F47230", "#257DE0", "#546A2C", "#1B2A41", "#8C8C8C", "#E8B04B"]
        t.layout.font = dict(color="#1B2A41")
        _pio.templates["aml"] = t
        _pio.templates.default = "aml"
    except Exception:
        pass


def page_header(title: str, subtitle: str = "", tag: str = "") -> None:
    import html as _h
    tag_html = f'<div class="tag">{_h.escape(tag)}</div>' if tag else ""
    sub_html = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f'<div class="hero">{tag_html}<h1>{_h.escape(title)}</h1>{sub_html}</div>', unsafe_allow_html=True)
