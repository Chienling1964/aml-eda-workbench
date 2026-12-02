import numpy as np
import pandas as pd
import streamlit as st

from common import page_header, ID_COL, TARGET, var_lists

page_header("🧹 PART 2｜樣本品質處理", "這一段只處理<b>樣本（列）</b>：缺失、重複、離群值。變數的去留請回 PART 1 勾「🗑 刪除」再按【🚀 執行第一步】。", "資料前處理")

base = st.session_state.get("data_step1", st.session_state.data_raw)
if "data_step1" not in st.session_state:
    st.info("尚未執行 PART 1，以下使用帳戶層級資料（25 變數＋目標，尚未處理）。", icon="ℹ️")
nums, cats = var_lists(base)

# ---------------------------------------------------------------- 1. 缺失
st.subheader("① 缺失樣本")
miss = base.isna().sum()
miss = miss[miss > 0]
if miss.empty:
    st.success("沒有任何缺失值。")
    miss_rules = {}
else:
    st.markdown(f"有缺失的列：**{int(base.isna().any(axis=1).sum()):,}**（{base.isna().any(axis=1).mean():.1%}）。"
                "本資料的缺失屬於**結構性缺失**，直接刪列會把只收或只付的帳戶全部刪掉，造成樣本偏差。")
    options = ["保留 NaN（建議）", "補 0", "補中位數", "刪除有缺失的列"]
    miss_rules = {}
    for c, k in miss.items():
        cc = st.columns([2, 1, 3])
        cc[0].markdown(f"**{c}**")
        cc[1].markdown(f"{k:,}（{k / len(base):.1%}）")
        miss_rules[c] = cc[2].selectbox(f"{c} 的處理", options, key=f"miss_{c}", label_visibility="collapsed")
    add_flag = st.checkbox("另外加上缺失指標欄（例如 passthrough_ratio_missing = 1）", value=True)

# ---------------------------------------------------------------- 2. 重複
st.subheader("② 重複列")
dup_rows = int(base.duplicated().sum())
dup_id = int(base[ID_COL].duplicated().sum()) if ID_COL in base else 0
st.markdown(f"完全重複的列：**{dup_rows:,}**；重複的帳戶 ID：**{dup_id:,}**。")
drop_dup = st.checkbox("刪除重複列", value=dup_rows > 0, disabled=dup_rows == 0)

# ---------------------------------------------------------------- 3. 離群值
st.subheader("③ IQR 離群值")
default_out = "amt_max" if "amt_max" in nums else (nums[0] if nums else None)
ocols = st.columns([2, 1, 2])
ovar = ocols[0].selectbox("檢查哪個變數", nums, index=nums.index(default_out) if default_out in nums else 0)
k_iqr = ocols[1].number_input("IQR 倍數", 1.0, 5.0, 1.5, 0.5)
x = base[ovar].dropna()
q1, q3 = x.quantile([0.25, 0.75])
lo, hi = q1 - k_iqr * (q3 - q1), q3 + k_iqr * (q3 - q1)
is_out = (base[ovar] < lo) | (base[ovar] > hi)
oc = st.columns(4)
oc[0].metric("Q1", f"{q1:,.2f}")
oc[1].metric("Q3", f"{q3:,.2f}")
oc[2].metric("上界", f"{hi:,.2f}")
oc[3].metric("離群樣本", f"{int(is_out.sum()):,}", f"{is_out.mean():.1%}", delta_color="off")
if TARGET in base:
    r_in = base.loc[is_out, TARGET].mean() if is_out.any() else np.nan
    st.caption(f"離群樣本中可疑帳戶占 {r_in:.1%}，非離群樣本中占 {base.loc[~is_out, TARGET].mean():.1%}。"
               "離群值往往正是可疑帳戶，刪除會丟掉關鍵訊號。")
out_action = ocols[2].radio("處理方式", ["只標記（新增 is_outlier 欄，建議）", "排除離群樣本", "不處理"], index=0)

# ---------------------------------------------------------------- 執行
if st.button("🚀 執行第二步", type="primary"):
    df = base.copy()
    log = []
    for c, rule in miss_rules.items():
        if add_flag:
            df[f"{c}_missing"] = df[c].isna().astype(int)
        if rule == "補 0":
            df[c] = df[c].fillna(0)
        elif rule == "補中位數":
            df[c] = df[c].fillna(df[c].median())
        elif rule == "刪除有缺失的列":
            n0 = len(df)
            df = df[df[c].notna()]
            log.append(f"{c}：刪除 {n0 - len(df):,} 列")
            continue
        log.append(f"{c}：{rule}")
    if drop_dup and dup_rows:
        n0 = len(df)
        df = df.drop_duplicates()
        log.append(f"刪除重複 {n0 - len(df):,} 列")
    flag = (df[ovar] < lo) | (df[ovar] > hi)
    if out_action.startswith("只標記"):
        df[f"is_outlier_{ovar}"] = flag.astype(int)
        log.append(f"{ovar}：標記 {int(flag.sum()):,} 個離群樣本")
    elif out_action == "排除離群樣本":
        df = df[~flag]
        log.append(f"{ovar}：排除 {int(flag.sum()):,} 個離群樣本")
    st.session_state.data_clean = df
    st.session_state.p2_log = log
    st.session_state.pop("table1", None)
    st.rerun()

if "data_clean" in st.session_state:
    df = st.session_state.data_clean
    st.success("✅ PART 2 已完成：" + "；".join(st.session_state.get("p2_log", [])) +
               f"。最終資料 {len(df):,} 列 × {df.shape[1]} 欄。")
    if TARGET in df:
        st.caption(f"最終資料可疑比例：{df[TARGET].mean():.2%}")
    st.download_button("⬇️ 下載最終清理資料集（CSV）", df.to_csv(index=False).encode("utf-8-sig"),
                       "saml_accounts_final.csv", "text/csv", type="primary")
    st.dataframe(df.head(50), use_container_width=True)
