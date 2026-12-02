import pandas as pd
import streamlit as st

from common import page_header, ID_COL, TARGET, current_df, current_stage, summary, top_k, var_lists

page_header("📑 全域敘述統計（Table 1）", "一次產生全部變數的敘述統計：連續 → 類別 → 目標三區塊，可依是否可疑分組比較並下載。", "探索式分析")
df = current_df()
nums, cats = var_lists(df)
nums = [c for c in nums if not c.startswith("is_outlier") and not c.endswith("_missing")]
cats = [c for c in cats if c not in (ID_COL, TARGET)]
st.caption(f"資料：{current_stage()}（{len(df):,} 列）。依「連續 → 類別 → 目標」三區塊；"
           "類別數多於 10 的變數只列前 10 名，其餘合併為「其他」。")

by_target = st.toggle("依 Is_suspicious_account 分組", value=TARGET in df.columns, disabled=TARGET not in df.columns)
digits = st.select_slider("小數位數", options=[1, 2, 3, 4], value=3)


def build(df: pd.DataFrame) -> pd.DataFrame:
    groups = {"整體": df}
    if by_target:
        groups.update({"正常 (0)": df[df[TARGET] == 0], "可疑 (1)": df[df[TARGET] == 1]})
    rows = []
    for v in nums:
        r = {"區塊": "1. 連續", "變數": v}
        for g, d in groups.items():
            s = summary(d[v])
            r[f"{g}｜n"] = s["n"]
            r[f"{g}｜平均 ± SD"] = f"{s['mean']:,.{digits}f} ± {s['sd']:,.{digits}f}"
            r[f"{g}｜中位數 [Q1, Q3]"] = f"{s['median']:,.{digits}f} [{s['q1']:,.{digits}f}, {s['q3']:,.{digits}f}]"
        rows.append(r)
    for v in cats:
        col = top_k(df[v])
        for lvl in col.value_counts().index:
            r = {"區塊": "2. 類別", "變數": f"{v} = {lvl}"}
            for g, d in groups.items():
                c = col.loc[d.index]
                k = int((c == lvl).sum())
                r[f"{g}｜n"] = k
                r[f"{g}｜平均 ± SD"] = ""
                r[f"{g}｜中位數 [Q1, Q3]"] = f"{k:,}（{k / max(len(c), 1):.1%}）"
            rows.append(r)
    if TARGET in df:
        for lvl in [0, 1]:
            r = {"區塊": "3. 目標", "變數": f"{TARGET} = {lvl}"}
            for g, d in groups.items():
                k = int((d[TARGET] == lvl).sum())
                r[f"{g}｜n"] = k
                r[f"{g}｜平均 ± SD"] = ""
                r[f"{g}｜中位數 [Q1, Q3]"] = f"{k:,}（{k / max(len(d), 1):.1%}）"
            rows.append(r)
    return pd.DataFrame(rows)


if st.button("📑 生成全變數統計表", type="primary"):
    with st.spinner("計算中 ..."):
        st.session_state.table1 = build(df)

if "table1" in st.session_state:
    t = st.session_state.table1
    st.success("✅ 全變數統計表生成成功（連續 → 類別 → 目標 三區塊）")
    with st.expander("🔴 點擊預覽／下載【全變數】敘述統計總表 (Table 1)", expanded=True):
        st.dataframe(t, hide_index=True, use_container_width=True, height=600)
        st.download_button("⬇️ 下載 Table 1（CSV）", t.to_csv(index=False).encode("utf-8-sig"), "table1.csv", "text/csv")
