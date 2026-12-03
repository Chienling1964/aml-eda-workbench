import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import page_header, DATA, FACETS, TARGET, build_codebook, current_df, load_default, load_meta, model_var_check

meta = load_meta()
p, s = meta["population"], meta["sampling"]

page_header("🔎 反洗錢帳戶層級 EDA 工作台", "資料：Anti Money Laundering Transaction Data (SAML-D)｜以帳戶為分析單位的分層對照抽樣（可疑帳戶全收＋正常帳戶分層抽樣）", "輔仁大學機器學習期中專案｜第二組")

# ---------------------------------------------------------------- 資料切換（放在最上面）
OPT_ACCT = "🏦 帳戶層級資料（報告用：158,040 個帳戶，25 變數＋目標）"
OPT_RAW = "📄 原始交易資料（V1 對照：10,000 筆交易，原始 12 欄）"
_is_raw = "Is_laundering" in current_df().columns and TARGET not in current_df().columns
with st.container(border=True):
    choice = st.radio("**👉 選擇要分析的資料**（選好後，點左邊任何一頁都會用這份資料）",
                      [OPT_ACCT, OPT_RAW], index=1 if _is_raw else 0)
    if choice == OPT_RAW and not _is_raw:
        df = pd.read_csv(DATA / "saml_10k_raw.csv")
        st.session_state.data_raw = df
        st.session_state.data_source = "原始交易資料：saml_10k_raw.csv（10,000 筆交易，12 欄）"
        st.session_state.codebook = build_codebook(df)
        for k in ("data_step1", "data_clean", "table1", "bivar_all"):
            st.session_state.pop(k, None)
        st.rerun()
    if choice == OPT_ACCT and _is_raw:
        df = load_default()
        st.session_state.data_raw = df
        st.session_state.data_source = "預設：saml_accounts_clean.csv（158,040 個帳戶）"
        st.session_state.codebook = build_codebook(df)
        for k in ("data_step1", "data_clean", "table1", "bivar_all"):
            st.session_state.pop(k, None)
        st.rerun()
    if _is_raw:
        st.info("目前使用：**原始交易資料**（每列＝一筆交易，12 個原始欄位）。用來對照「為什麼要改成帳戶層級」。", icon="📄")
    else:
        st.success("目前使用：**帳戶層級資料**（每列＝一個帳戶，25 個建模變數＋目標），與報告 p.29 之後的分析相同。", icon="🏦")

st.markdown(
    "實務上判斷洗錢，不會只看單筆交易，而是看**一個客戶在一段期間內的所有資金進出**。"
    "SAML-D 沒有客戶 ID，所以本專案以 **帳戶（Sender / Receiver account）** 當作客戶，"
    "把交易彙總成帳戶層級特徵後再做 EDA。"
)

c = st.columns(4)
c[0].metric("母體交易數", f"{p['transactions']:,}")
c[1].metric("母體帳戶數", f"{p['accounts']:,}")
c[2].metric("可疑帳戶（母體）", f"{p['suspicious_accounts']:,}", f"{p['suspicious_account_rate']:.2%}", delta_color="off")
c[3].metric("樣本帳戶", f"{s['total_accounts']:,}", f"可疑占 {s['suspicious_share_in_sample']:.0%}", delta_color="off")

left, right = st.columns([1.1, 1])
with left:
    st.subheader("抽樣設計（方案 B2）")
    st.markdown(f"""
1. **帳戶標籤**：{meta['label_definition']}。
2. **可疑帳戶全部保留**：{s['suspicious_kept']:,} 個。
3. **正常帳戶分層隨機抽樣**：依「交易筆數級距 × 主要支付方式」共 {s['n_strata']} 層，按比例抽 {s['normal_sampled']:,} 個（抽樣比例 {s['normal_sampling_fraction']:.1%}），可疑 : 正常 = 1 : {s['ratio_normal_per_suspicious']}。
4. **帶入抽中帳戶的全部交易**：{meta['transactions_of_sampled_accounts']['rows']:,} 筆，保留完整資金進出軌跡。
5. 亂數種子 {s['seed']}；另用 {s['stability_seeds']} 三個種子重抽檢查穩定性。
""")
    st.info("5% 是人為設定的樣本比例（母體帳戶層級約 0.92%）。之後建模的預測機率需要做先驗校正（King & Zeng, 2001）。")
with right:
    fig = go.Figure(go.Bar(
        x=["母體：交易層級<br>洗錢比例", "母體：帳戶層級<br>可疑比例", "樣本：可疑帳戶比例"],
        y=[p["laundering_tx_rate"], p["suspicious_account_rate"], s["suspicious_share_in_sample"]],
        marker_color=["#8c8c8c", "#8c8c8c", "#f47230"],
        text=[f"{p['laundering_tx_rate']:.3%}", f"{p['suspicious_account_rate']:.2%}", f"{s['suspicious_share_in_sample']:.0%}"],
        textposition="outside", hovertemplate="%{x}<br>%{y:.3%}<extra></extra>"))
    fig.update_layout(height=340, yaxis_tickformat=".0%", yaxis_range=[0, 0.06], margin=dict(t=30, b=10),
                      title="洗錢／可疑比例對照")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("本工作台分析的變數：25 個建模變數＋1 個目標（與報告 p.29–31 相同）")
st.markdown("原始 SAML-D 有 12 個交易層級欄位（時間、帳戶、金額、幣別、地區、支付方式、標籤）。"
            "本工作台載入的是**彙總後的帳戶層級資料**：每列＝一個帳戶，共 25 個建模變數（24 個自變數＋1 個控制變數）"
            "＋1 個目標 `Is_suspicious_account`（另有 `account_id` 只當索引）。")
_have, _tgt = model_var_check(current_df())
if _have == 25 and _tgt:
    st.success("目前載入的資料包含全部 25 個建模變數與目標變數。", icon="✅")
elif "Is_laundering" in current_df().columns:
    st.info("目前使用的是原始交易資料（V1 對照，12 欄）。要看報告的 25＋1 變數，請在頁面最上方改選「帳戶層級資料」。", icon="📄")
else:
    st.warning(f"目前載入的資料只含 {_have}／25 個建模變數"
               + ("" if _tgt else "，且沒有目標變數")
               + "。請按下方「恢復預設資料」，或確認 報告產出\\data\\saml_accounts_clean.csv 存在。", icon="⚠️")
_cols = st.columns(4)
for _k, (_facet, _vars) in enumerate(FACETS.items()):
    with _cols[_k % 4]:
        st.markdown(f"**{_facet}**（{len(_vars)}）")
        st.markdown("\n".join(f"- `{v}` {zh}" for v, zh in _vars))
with _cols[3]:
    st.markdown("**🎯 目標變數**（1）")
    st.markdown(f"- `{TARGET}` 可疑帳戶（曾以任一角色參與洗錢交易＝1）")

st.subheader("為什麼以帳戶為單位？")
st.dataframe(pd.read_csv(DATA / "tx_sampling_comparison.csv"), hide_index=True, use_container_width=True)

st.subheader("使用其他資料")
st.caption("可以上傳自己的 CSV 取代預設資料（例如只取部分帳戶）。上傳後 PART 1、PART 2 的處理會重置。")
up = st.file_uploader("上傳 CSV", type=["csv"])
cols = st.columns(2)
if up is not None and cols[0].button("使用上傳的資料", type="primary"):
    df = pd.read_csv(up)
    st.session_state.data_raw = df
    st.session_state.data_source = f"上傳：{up.name}（{len(df):,} 列）"
    st.session_state.codebook = build_codebook(df)
    for k in ("data_step1", "data_clean", "table1"):
        st.session_state.pop(k, None)
    st.success("已改用上傳的資料。")
if cols[1].button("恢復預設資料"):
    df = load_default()
    st.session_state.data_raw = df
    st.session_state.data_source = "預設：saml_accounts_clean.csv（158,040 個帳戶）"
    st.session_state.codebook = build_codebook(df)
    for k in ("data_step1", "data_clean", "table1"):
        st.session_state.pop(k, None)
    st.success("已恢復預設資料。")

with st.expander("sampling_metadata.json"):
    st.json(meta)
