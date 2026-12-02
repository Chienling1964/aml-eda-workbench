import pandas as pd
import streamlit as st

from common import page_header, build_codebook

TYPES = ["Numeric (Ordinal or Interval or Ratio)", "Categorical (Nominal)", "Categorical (Binary)",
         "Target (Binary)", "ID"]

page_header("📋 PART 1｜Codebook 與變數檢查", "這一段處理<b>變數</b>：確認每個變數的型態與量尺，決定要保留或刪除哪些變數。", "資料前處理")

raw = st.session_state.data_raw
cb = st.session_state.codebook

# 型態轉換造成的缺失：標為 Numeric 但原始值無法轉成數字
def conv_missing(row) -> int:
    c = row["變數"]
    if c not in raw.columns or not row["型態"].startswith("Numeric"):
        return 0
    return int(pd.to_numeric(raw[c], errors="coerce").isna().sum() - raw[c].isna().sum())

cb = cb.copy()
cb["因型態轉換造成的缺失"] = cb.apply(conv_missing, axis=1)
cb["目前缺失"] = cb["缺失樣本數"] + cb["因型態轉換造成的缺失"]

edited = st.data_editor(
    cb[["變數", "中文說明", "型態", "量尺", "角色", "有效 n", "缺失樣本數", "缺失率", "因型態轉換造成的缺失",
        "目前缺失", "刪除後增加完整樣本數", "缺失原因", "刪除"]],
    column_config={
        "型態": st.column_config.SelectboxColumn("型態", options=TYPES, width="large",
                                               help="可修改：數值變數會轉成數字，類別變數會轉成文字"),
        "缺失率": st.column_config.ProgressColumn("缺失率", format="percent", min_value=0, max_value=1),
        "刪除": st.column_config.CheckboxColumn("🗑 刪除", help="勾選後按「執行第一步」刪除這個變數"),
        "中文說明": st.column_config.TextColumn(width="large"),
        "角色": st.column_config.TextColumn(width="large"),
    },
    disabled=["變數", "有效 n", "缺失樣本數", "缺失率", "因型態轉換造成的缺失", "目前缺失", "刪除後增加完整樣本數"],
    hide_index=True, use_container_width=True, height=560, key="cb_editor",
)

c1, c2 = st.columns([1, 3])
run = c1.button("🚀 執行第一步", type="primary")
c2.download_button("下載 codebook.csv", edited.drop(columns=["刪除"]).to_csv(index=False).encode("utf-8-sig"),
                   "codebook.csv", "text/csv")

st.markdown(
    "💡 「缺失樣本數」＋「因型態轉換造成的缺失」＝目前缺失。若某個變數「因型態轉換造成的缺失」特別多，"
    "通常代表型態選錯（其實是類別），或原始資料登打不規範。\n\n"
    "💡 「刪除後增加完整樣本數」＝只刪掉這一個變數，完整樣本數可以多出幾筆。要決定「刪變數 vs 刪樣本」時看這一欄："
    "數字大代表刪掉它就能救回很多樣本；0 代表缺它的樣本同時也缺別的變數。"
)
st.warning("本資料的缺失都是**結構性缺失**（例如只付款的帳戶沒有過水比例），不是登打錯誤；"
           "建議保留變數，到 PART 2 再決定樣本的處理方式。", icon="ℹ️")

if run:
    df = raw.copy()
    drop = edited.loc[edited["刪除"], "變數"].tolist()
    df = df.drop(columns=drop)
    for _, r in edited[~edited["刪除"]].iterrows():
        c = r["變數"]
        if r["型態"].startswith("Numeric"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        elif r["型態"].startswith("Categorical"):
            df[c] = df[c].astype(str).where(df[c].notna())
    st.session_state.data_step1 = df
    st.session_state.pop("data_clean", None)
    st.session_state.pop("table1", None)
    new_cb = build_codebook(df)
    keep = edited[~edited["刪除"]].set_index("變數")
    new_cb["型態"] = new_cb["變數"].map(keep["型態"]).fillna(new_cb["型態"])
    new_cb["中文說明"] = new_cb["變數"].map(keep["中文說明"]).fillna(new_cb["中文說明"])
    st.session_state.codebook = new_cb
    st.session_state.p1_log = drop
    st.rerun()

if "data_step1" in st.session_state:
    drop = st.session_state.get("p1_log", [])
    st.success(f"✅ PART 1 已完成 → 刪除變數：{', '.join(drop) if drop else '無'}；目前 {st.session_state.data_step1.shape[1]} 個變數。"
               "接著看 PART 2：樣本品質處理（若你改了上面的設定，要再按一次【🚀 執行第一步】，PART 2 的紀錄會重置）。")
