import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import page_header, ID_COL, TARGET, load_account_tx, load_default, load_label_info

page_header("🧾 帳戶交易明細", "實務上的觀察方式：把一個帳戶在整段期間的所有轉入／轉出攤開來看。", "探索式分析")

base = load_default()
info = load_label_info()

c1, c2, c3 = st.columns([1, 1, 1.4])
kind = c1.radio("從哪一類帳戶挑選", ["可疑帳戶", "正常帳戶"], horizontal=True)
pool = base.loc[base[TARGET] == (1 if kind == "可疑帳戶" else 0)]
if c2.button("🎲 隨機挑一個"):
    st.session_state.acct = int(pool[ID_COL].sample(1).iloc[0])
if "acct" not in st.session_state:
    st.session_state.acct = int(base.loc[(base[TARGET] == 1) & (base["n_tx"].between(100, 300)), ID_COL].iloc[0])
typed = c3.text_input("或輸入帳戶代號", value=str(st.session_state.acct))
try:
    acct = int(typed)
except ValueError:
    st.error("帳戶代號必須是數字。")
    st.stop()
if acct not in set(base[ID_COL]):
    st.error("這個帳戶不在樣本裡。")
    st.stop()

row = base.set_index(ID_COL).loc[acct]
li = info.loc[acct]
tx = load_account_tx(acct)

lab = "🟠 可疑帳戶" if row[TARGET] == 1 else "🔵 正常帳戶"
st.subheader(f"帳戶 {acct}｜{lab}")
m = st.columns(6)
m[0].metric("交易筆數", f"{int(row['n_tx']):,}")
m[1].metric("轉入／轉出", f"{int(row['n_in'])} / {int(row['n_out'])}")
m[2].metric("轉入總額", f"{row['amt_in_sum']:,.0f}")
m[3].metric("轉出總額", f"{row['amt_out_sum']:,.0f}")
m[4].metric("不同對手（入／出）", f"{int(row['n_counterparty_in'])} / {int(row['n_counterparty_out'])}")
m[5].metric("活躍天數", f"{int(row['active_days'])}")
if row[TARGET] == 1:
    st.caption(f"（描述用，不入模）可疑角色：{li['susp_role']}；洗錢交易 {int(li['n_laund_tx'])} 筆，"
               f"占該帳戶交易 {li['laund_tx_share']:.1%}；主要型態：{li['main_typology']}")

fig = go.Figure()
for d, c, sym in [("轉入", "#257de0", "triangle-up"), ("轉出", "#f47230", "triangle-down")]:
    t = tx[tx["方向"] == d]
    fig.add_scatter(x=t["ts"], y=t["Amount"], mode="markers", name=d,
                    marker=dict(color=c, size=np.where(t["Is_laundering"] == 1, 13, 8), symbol=sym,
                                line=dict(width=np.where(t["Is_laundering"] == 1, 2, 0), color="#191919")),
                    customdata=np.c_[t["對手帳戶"], t["Payment_type"], t["Is_laundering"]],
                    hovertemplate="%{x}<br>金額 %{y:,.2f}<br>對手 %{customdata[0]}<br>%{customdata[1]}<br>洗錢交易=%{customdata[2]}<extra>" + d + "</extra>")
fig.update_layout(height=430, yaxis_type="log", yaxis_title="金額（log）", title="資金進出時間軸（黑框＝標記為洗錢的交易）",
                  legend_orientation="h")
st.plotly_chart(fig, use_container_width=True)

cl, cr = st.columns(2)
with cl:
    st.markdown("**往來最多的對手帳戶**")
    cp = tx.groupby(["對手帳戶", "方向"]).agg(筆數=("Amount", "size"), 金額=("Amount", "sum")).reset_index() \
        .sort_values("筆數", ascending=False).head(15)
    st.dataframe(cp.style.format({"金額": "{:,.0f}"}), hide_index=True, use_container_width=True)
with cr:
    st.markdown("**支付方式與跨境**")
    pt = tx.groupby(["Payment_type", "方向"]).size().unstack(fill_value=0)
    st.dataframe(pt, use_container_width=True)
    st.caption(f"跨境占比 {row['cross_border_share']:.1%}；現金存入占比 {row['cash_deposit_share']:.1%}；"
               f"過水比例 {row['passthrough_ratio']:.2f}" if pd.notna(row["passthrough_ratio"]) else "過水比例：無轉入（結構性缺失）")

with st.expander("全部交易明細"):
    show = tx[["ts", "方向", "對手帳戶", "Amount", "Payment_currency", "Received_currency", "Sender_bank_location",
               "Receiver_bank_location", "Payment_type", "Is_laundering"]]
    st.dataframe(show, hide_index=True, use_container_width=True)
