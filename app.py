"""
反洗錢帳戶層級 EDA 工作台（第二組）
啟動：streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="AML 帳戶 EDA 工作台", page_icon="🔎", layout="wide")

from common import init_state, inject_css, sidebar_status  # noqa: E402

inject_css()

init_state()

pages = {
    "開始": [st.Page("views/home.py", title="首頁與資料", icon="🏠", default=True)],
    "資料前處理": [
        st.Page("views/part1_codebook.py", title="PART 1｜Codebook 與變數檢查", icon="📋"),
        st.Page("views/part2_quality.py", title="PART 2｜樣本品質處理", icon="🧹"),
    ],
    "探索式分析": [
        st.Page("views/table1.py", title="全域敘述統計 (Table 1)", icon="📑"),
        st.Page("views/univariate.py", title="單一變數視覺化分析", icon="📈"),
        st.Page("views/bivariate.py", title="雙變數關聯分析", icon="🔗"),
        st.Page("views/account.py", title="帳戶交易明細", icon="🧾"),
    ],
}
nav = st.navigation(pages)
sidebar_status()
nav.run()
