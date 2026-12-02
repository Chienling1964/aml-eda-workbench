import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

from common import page_header, GROUP_COLORS, ID_COL, TARGET, current_df, fmt_p, normality, summary, top_k, var_lists, wilson

page_header("📈 單一變數視覺化分析", "選一個變數，看分布形狀、Q-Q 圖與常態性；可依類別分組、切換 log1p 尺度。", "探索式分析")
df = current_df()
nums, cats = var_lists(df)
cats = [c for c in cats if c != ID_COL]
all_vars = nums + cats
MAX_POINTS = 4000  # 畫資料點時每組最多抽樣的點數（避免瀏覽器卡住）

c1, c2 = st.columns(2)
var = c1.selectbox("① 請選擇要觀察的變數", all_vars,
                   index=all_vars.index("cross_border_share") if "cross_border_share" in all_vars else 0)
group_opts = ["（不分組）"] + [c for c in cats if c != var and df[c].nunique() <= 12]
default_g = group_opts.index(TARGET) if TARGET in group_opts else 0
grp = c2.selectbox("② 依類別變數分組（選填）", group_opts, index=default_g,
                   help="選一個類別變數，圖表與統計量會依各組分開呈現；類別超過 12 個的變數不列入。")
is_num = var in nums

if is_num:
    st.markdown("**③ 要看哪些圖**")
    g = st.columns(5)
    show_hist = g[0].checkbox("直方圖", True)
    show_qq = g[1].checkbox("Q-Q 圖", True)
    show_violin = g[2].checkbox("小提琴圖", False)
    show_box = g[3].checkbox("盒鬚圖", True)
    show_err = g[4].checkbox("誤差長條圖", True)
    o1, o2, o3 = st.columns([1.3, 1.3, 1])
    err_kind = o1.radio("④ 誤差長條要畫哪一種",
                        ["Mean ± SD（標準差，描述資料離散程度）", "Mean ± SEM（標準誤，描述平均數的抽樣誤差）",
                         "Mean ± 95% CI（平均數的 95% 信賴區間，t 分布）"], index=0)
    pts = o2.radio("⑤ 盒鬚圖／小提琴圖的資料點", ["🔵 全部（抖動顯示每一筆）", "⚠️ 只顯示離群值", "⬜ 不顯示資料點"], index=1,
                   help=f"「全部」時每組最多隨機抽 {MAX_POINTS:,} 點繪製，以免瀏覽器過慢；統計量仍用全部資料。")
    use_log = o3.toggle("log1p 尺度", value=df[var].dropna().skew() > 2,
                        help="右偏嚴重（偏態 > 2）的變數預設開啟，方便看出分布形狀；統計量仍以原始尺度計算。")
else:
    st.caption("③ 類別變數：顯示次數長條圖與占比（Wilson 95% CI）。")

st.divider()

# ---------------------------------------------------------------- 分組資料
if grp == "（不分組）":
    groups = [("全部", df[var])]
else:
    levels = sorted(df[grp].dropna().unique(), key=str)
    groups = [(f"{grp}={lv}", df.loc[df[grp] == lv, var]) for lv in levels]

# ================================================================ 數值變數
if is_num:
    s = summary(df[var])

    def fm(v: float) -> str:
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.4g}"

    m = st.columns(6)
    m[0].metric("有效 n", f"{s['n']:,}")
    m[1].metric("平均值 (Mean)", fm(s['mean']))
    m[2].metric("標準差 (SD)", fm(s['sd']))
    m[3].metric("最小值 (Min)", fm(s['min']))
    m[4].metric("最大值 (Max)", fm(s['max']))
    m[5].metric("四分位距 (IQR)", fm(s['iqr']))

    st.subheader("五數摘要 (Five-Number Summary)")
    rows = []
    for name, x in groups:
        ss = summary(x)
        rows.append({"index": name, "n": ss["n"], "min": ss["min"], "25%": ss["q1"], "50%": ss["median"],
                     "75%": ss["q3"], "max": ss["max"], "mean": ss["mean"], "sd": ss["sd"]})
    st.dataframe(pd.DataFrame(rows).set_index("index").style.format("{:,.4g}").format("{:,}", subset=["n"]), use_container_width=True)

    tf = (lambda v: np.log1p(v.clip(lower=0))) if use_log else (lambda v: v)
    xlab = f"{var}（log1p）" if use_log else var
    colors = {name: GROUP_COLORS[i % len(GROUP_COLORS)] for i, (name, _) in enumerate(groups)}

    if show_hist:
        fig = go.Figure()
        for name, x in groups:
            fig.add_histogram(x=tf(x.dropna()), name=name, marker_color=colors[name], opacity=0.6,
                              histnorm="probability density" if len(groups) > 1 else None, nbinsx=60)
        fig.update_layout(barmode="overlay", title=f"直方圖｜{xlab}", height=380, xaxis_title=xlab,
                          yaxis_title="密度" if len(groups) > 1 else "次數", legend_orientation="h")
        st.plotly_chart(fig, use_container_width=True)

    row_figs = []
    if show_qq:
        fig = go.Figure()
        for name, x in groups:
            v = tf(x.dropna()).to_numpy()
            if v.size > MAX_POINTS:
                v = np.random.default_rng(42).choice(v, MAX_POINTS, replace=False)
            if v.size < 3:
                continue
            (osm, osr), (sl, ic, _) = stats.probplot(v, dist="norm")
            fig.add_scatter(x=osm, y=osr, mode="markers", name=name, marker=dict(size=5, color=colors[name], opacity=0.5))
            fig.add_scatter(x=osm, y=sl * osm + ic, mode="lines", line=dict(color=colors[name], width=2),
                            showlegend=False, hoverinfo="skip")
        fig.update_layout(title=f"Normal Q-Q 圖｜{xlab}", height=420, xaxis_title="理論分位數", yaxis_title="樣本分位數",
                          legend_orientation="h")
        row_figs.append(fig)

    point_mode = "all" if pts.startswith("🔵") else "outliers" if pts.startswith("⚠️") else False

    def dist_fig(kind: str) -> go.Figure:
        fig = go.Figure()
        for name, x in groups:
            v = tf(x.dropna())
            if point_mode == "all" and v.size > MAX_POINTS:
                v = v.sample(MAX_POINTS, random_state=42)
            if kind == "box":
                fig.add_box(y=v, name=name, marker_color=colors[name], boxpoints=point_mode, jitter=0.4, pointpos=0,
                            boxmean=True, marker_size=3)
            else:
                fig.add_violin(y=v, name=name, line_color=colors[name], points=point_mode, jitter=0.4, pointpos=0,
                               box_visible=True, meanline_visible=True, marker_size=3)
        fig.update_layout(title=f"{'盒鬚圖' if kind == 'box' else '小提琴圖'}｜{xlab}", height=420, yaxis_title=xlab,
                          showlegend=False)
        return fig

    if show_box:
        row_figs.append(dist_fig("box"))
    if show_violin:
        row_figs.append(dist_fig("violin"))
    if show_err:
        names, means, errs = [], [], []
        for name, x in groups:
            v = x.dropna()
            n, mu, sd = v.size, v.mean(), v.std()
            if err_kind.startswith("Mean ± SD"):
                e = sd
            elif err_kind.startswith("Mean ± SEM"):
                e = sd / np.sqrt(n)
            else:
                e = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            names.append(name); means.append(mu); errs.append(e)
        fig = go.Figure(go.Bar(x=names, y=means, marker_color=[colors[n] for n in names],
                               error_y=dict(type="data", array=errs, visible=True, color="#333"),
                               hovertemplate="%{x}<br>平均 %{y:,.4g}<extra></extra>"))
        fig.update_layout(title=f"誤差長條圖｜{err_kind.split('（')[0]}（原始尺度）", height=420, yaxis_title=var)
        row_figs.append(fig)

    for i in range(0, len(row_figs), 2):
        cols = st.columns(2)
        for c, f in zip(cols, row_figs[i:i + 2]):
            c.plotly_chart(f, use_container_width=True)

    st.subheader("🔎 常態性指標")
    rows = []
    for name, x in groups:
        nm = normality(x)
        rows.append({"組別": name, "n": int(x.notna().sum()), "偏態 (Skewness)": nm["skew"], "峰態 (Excess Kurtosis)": nm["kurtosis"],
                     "D'Agostino-Pearson K²": nm["K2"], "p 值": fmt_p(nm["p"]),
                     "判讀": "拒絕常態" if (not np.isnan(nm["p"]) and nm["p"] < 0.05) else "無法拒絕常態"})
    st.dataframe(pd.DataFrame(rows).style.format({"偏態 (Skewness)": "{:.3f}", "峰態 (Excess Kurtosis)": "{:.3f}",
                                                 "D'Agostino-Pearson K²": "{:,.1f}"}), hide_index=True, use_container_width=True)
    st.caption("樣本數很大時，常態性檢定幾乎一定顯著；請同時看偏態、峰態與 Q-Q 圖。偏離常態時，雙變數分析以 Mann-Whitney U、Kruskal-Wallis 等無母數方法為主。")

# ================================================================ 類別變數
else:
    col = top_k(df[var])
    vc = col.value_counts()
    n = int(vc.sum())
    tbl = pd.DataFrame({"類別": vc.index, "次數": vc.values})
    tbl["占比"] = tbl["次數"] / n
    ci = [wilson(int(k), n) for k in tbl["次數"]]
    tbl["95% CI 下界"], tbl["95% CI 上界"] = [c[0] for c in ci], [c[1] for c in ci]
    m = st.columns(3)
    m[0].metric("有效 n", f"{n:,}")
    m[1].metric("類別數", f"{df[var].nunique():,}")
    m[2].metric("最多的類別", f"{vc.index[0]}", f"{vc.iloc[0] / n:.1%}", delta_color="off")

    fig = make_subplots(rows=1, cols=2, subplot_titles=("次數", "占比與 Wilson 95% CI"))
    fig.add_bar(x=tbl["類別"], y=tbl["次數"], marker_color=GROUP_COLORS[0], row=1, col=1, showlegend=False)
    fig.add_bar(x=tbl["類別"], y=tbl["占比"], marker_color=GROUP_COLORS[0], row=1, col=2, showlegend=False,
                error_y=dict(type="data", symmetric=False, array=tbl["95% CI 上界"] - tbl["占比"],
                             arrayminus=tbl["占比"] - tbl["95% CI 下界"], color="#333"))
    fig.update_yaxes(tickformat=".0%", row=1, col=2)
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(tbl.style.format({"占比": "{:.2%}", "95% CI 下界": "{:.2%}", "95% CI 上界": "{:.2%}", "次數": "{:,}"}),
                 hide_index=True, use_container_width=True)

    if grp != "（不分組）":
        st.subheader(f"依 {grp} 分組的組成")
        ct = pd.crosstab(col, df[grp], normalize="columns")
        fig = go.Figure()
        for i, lv in enumerate(ct.index):
            fig.add_bar(x=[str(c) for c in ct.columns], y=ct.loc[lv], name=str(lv),
                        marker_color=GROUP_COLORS[i % len(GROUP_COLORS)])
        fig.update_layout(barmode="stack", yaxis_tickformat=".0%", height=420, xaxis_title=grp,
                          title=f"各 {grp} 組內的 {var} 組成（100% 堆疊）")
        st.plotly_chart(fig, use_container_width=True)
    if TARGET in df and var != TARGET:
        st.subheader(f"各 {var} 類別的可疑比例")
        rows = []
        for lv in vc.index:
            msk = col == lv
            k, nn = int(df.loc[msk, TARGET].sum()), int(msk.sum())
            lo, hi = wilson(k, nn)
            rows.append({"類別": lv, "n": nn, "可疑數": k, "可疑比例": k / nn, "lo": lo, "hi": hi})
        r = pd.DataFrame(rows).sort_values("可疑比例")
        fig = go.Figure(go.Bar(y=r["類別"], x=r["可疑比例"], orientation="h", marker_color="#f47230",
                               error_x=dict(type="data", symmetric=False, array=r["hi"] - r["可疑比例"],
                                            arrayminus=r["可疑比例"] - r["lo"], color="#333"),
                               customdata=r[["n", "可疑數"]],
                               hovertemplate="%{y}<br>可疑比例 %{x:.2%}<br>n=%{customdata[0]:,}，可疑 %{customdata[1]:,}<extra></extra>"))
        fig.add_vline(x=df[TARGET].mean(), line_dash="dash", line_color="#8c8c8c",
                      annotation_text=f"整體 {df[TARGET].mean():.1%}")
        fig.update_layout(height=max(300, 45 * len(r) + 120), xaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
