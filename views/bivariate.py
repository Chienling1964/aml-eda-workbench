import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from common import (page_header, GROUP_COLORS, ID_COL, ORDER_ACTIVITY, TARGET, cohens_d, cramers_v, current_df, effect_label,
                    fmt_p, rank_biserial, var_lists)

page_header("🔗 雙變數關聯分析", "所有特徵 vs 目標一鍵檢定與效果量排序；或任選兩個變數，依量尺自動選擇檢定方法。", "探索式分析")
df = current_df()
nums, cats = var_lists(df)
nums = [c for c in nums if not c.startswith("is_outlier") and not c.endswith("_missing")]
cats = [c for c in cats if c != ID_COL]

tab1, tab2 = st.tabs(["① 所有特徵 vs 目標（一鍵）", "② 任選兩個變數"])

# ================================================================ 一鍵
with tab1:
    if TARGET not in df:
        st.warning("目前資料沒有目標變數 Is_suspicious_account。")
    else:
        st.caption("數值特徵：Mann-Whitney U（效果量 rank-biserial r）＋ Welch t 檢定（效果量 Cohen's d）；"
                   "類別特徵：卡方檢定（效果量 Cramér's V）。依效果量絕對值排序。")
        strat = st.selectbox("控制活躍度：只看某個交易筆數級距內的帳戶（選填）",
                             ["（不分層，全部帳戶）"] + [b for b in ORDER_ACTIVITY if "activity_band" in df and b in set(df["activity_band"])])
        d = df if strat.startswith("（") else df[df["activity_band"] == strat]
        n1, n0 = int((d[TARGET] == 1).sum()), int((d[TARGET] == 0).sum())
        st.markdown(f"分析帳戶：可疑 **{n1:,}**、正常 **{n0:,}**")
        if st.button("🚀 計算全部", type="primary"):
            rows = []
            for v in nums:
                a = d.loc[d[TARGET] == 1, v].dropna().to_numpy()
                b = d.loc[d[TARGET] == 0, v].dropna().to_numpy()
                if min(len(a), len(b)) < 5 or np.nanstd(np.r_[a, b]) == 0:
                    continue
                rb = rank_biserial(a, b)
                t, pt = stats.ttest_ind(a, b, equal_var=False)
                rows.append({"變數": v, "類型": "數值", "檢定": "Mann-Whitney U", "中位數（可疑）": np.median(a),
                             "中位數（正常）": np.median(b), "p 值": fmt_p(rb["p"]), "效果量": rb["r_rb"],
                             "效果量指標": "rank-biserial r", "95% CI": f"[{rb['lo']:.3f}, {rb['hi']:.3f}]",
                             "Welch t p": fmt_p(pt), "Cohen's d": cohens_d(a, b), "強度": effect_label(rb["r_rb"]),
                             "白話：可疑較大的機率": f"{(1 + rb['r_rb']) / 2:.0%}"})
            for v in cats:
                if v == TARGET or (strat != "（不分層，全部帳戶）" and v == "activity_band"):
                    continue
                ct = pd.crosstab(d[v].astype(str), d[TARGET])
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                cv = cramers_v(ct)
                rows.append({"變數": v, "類型": "類別", "檢定": "卡方檢定", "p 值": fmt_p(cv["p"]), "效果量": cv["V"],
                             "效果量指標": "Cramér's V", "強度": effect_label(cv["V"]),
                             "95% CI": f"最小期望次數 {cv['min_exp']:.1f}"})
            res = pd.DataFrame(rows).sort_values("效果量", key=np.abs, ascending=False)
            st.session_state.bivar_all = (strat, res)
        if "bivar_all" in st.session_state and st.session_state.bivar_all[0] == strat:
            res = st.session_state.bivar_all[1]
            r = res.sort_values("效果量", key=np.abs)
            fig = go.Figure(go.Bar(y=r["變數"], x=r["效果量"], orientation="h",
                                   marker_color=np.where(r["類型"] == "數值", "#f47230", "#257de0"),
                                   hovertemplate="%{y}<br>效果量 %{x:.3f}<extra></extra>"))
            for xv in (-0.5, -0.3, -0.1, 0.1, 0.3, 0.5):
                fig.add_vline(x=xv, line_color="#e6e6e6")
            fig.update_layout(height=max(420, 26 * len(r)), xaxis_range=[-1, 1],
                              title="效果量排序（橘＝數值 rank-biserial r；藍＝類別 Cramér's V）",
                              xaxis_title="> 0 表示可疑帳戶較高；|r| 0.1 小、0.3 中、0.5 大")
            st.plotly_chart(fig, use_container_width=True)
            disp = res.copy()
            for c in ["中位數（可疑）", "中位數（正常）", "效果量", "Cohen's d"]:
                disp[c] = disp[c].map(lambda v: "" if pd.isna(v) else f"{v:,.3f}")
            disp = disp.astype(object).where(disp.notna(), "")
            st.dataframe(disp, hide_index=True, use_container_width=True)
            st.download_button("⬇️ 下載結果（CSV）", res.to_csv(index=False).encode("utf-8-sig"), "bivariate_vs_target.csv")
            st.info("樣本數很大時 p 值幾乎都 < 0.001；請以**效果量**判斷關聯強弱。統計關聯不等於因果。"
                    "「白話：可疑較大的機率」＝隨機抽一個可疑、一個正常帳戶，可疑那個數值較大的機率（50%＝沒差）。"
                    "選上方的活躍度級距，可以看在相同活躍度下哪些特徵仍有差異。", icon="💡")

# ================================================================ 任選兩變數
with tab2:
    vars_all = nums + cats
    c1, c2 = st.columns(2)
    x = c1.selectbox("變數 X", vars_all, index=vars_all.index("cash_deposit_share") if "cash_deposit_share" in vars_all else 0)
    y = c2.selectbox("變數 Y", vars_all, index=vars_all.index(TARGET) if TARGET in vars_all else 1)
    if x == y:
        st.warning("請選兩個不同的變數。")
        st.stop()
    xn, yn = x in nums, y in nums
    d = df[[x, y]].dropna()
    st.caption(f"有效配對：{len(d):,} 列")

    def interp(effect: float, name: str) -> str:
        return f"效果量 {name} = **{effect:.3f}**（{effect_label(effect)}）。"

    if xn and yn:
        st.subheader("連續 × 連續：Pearson、Spearman、Kendall τ-b")
        pr = stats.pearsonr(d[x], d[y])
        sr = stats.spearmanr(d[x], d[y])
        ds = d.sample(min(len(d), 20_000), random_state=42)
        kt = stats.kendalltau(ds[x], ds[y])
        st.dataframe(pd.DataFrame([
            {"方法": "Pearson r（線性）", "係數": pr.statistic, "p 值": fmt_p(pr.pvalue)},
            {"方法": "Spearman ρ（排名，單調）", "係數": sr.statistic, "p 值": fmt_p(sr.pvalue)},
            {"方法": f"Kendall τ-b（隨機 {len(ds):,} 列）", "係數": kt.statistic, "p 值": fmt_p(kt.pvalue)},
        ]).style.format({"係數": "{:.3f}"}), hide_index=True, use_container_width=True)
        logs = st.toggle("散佈圖使用 log1p", value=True)
        dd = d.sample(min(len(d), 5000), random_state=1)
        f = (lambda s: np.log1p(s.clip(lower=0))) if logs else (lambda s: s)
        color = df.loc[dd.index, TARGET] if TARGET in df else None
        fig = go.Figure()
        if color is not None:
            for t, c, nm in [(0, "#257de0", "正常"), (1, "#f47230", "可疑")]:
                m = color == t
                fig.add_scatter(x=f(dd.loc[m, x]), y=f(dd.loc[m, y]), mode="markers", name=nm,
                                marker=dict(size=5, color=c, opacity=0.5))
        else:
            fig.add_scatter(x=f(dd[x]), y=f(dd[y]), mode="markers", marker=dict(size=5, opacity=0.5))
        fig.update_layout(height=480, xaxis_title=x, yaxis_title=y, title="散佈圖（隨機 5,000 點）")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(interp(sr.statistic, "Spearman ρ") + " 資料右偏時以 Spearman 為主。")
    elif xn != yn:
        num, cat = (x, y) if xn else (y, x)
        levels = sorted(d[cat].unique(), key=str)
        groups = [d.loc[d[cat] == lv, num].to_numpy() for lv in levels]
        if len(levels) == 2:
            st.subheader("連續 × 二元：Welch t 檢定與 Mann-Whitney U")
            a, b = groups[1], groups[0]
            t, pt = stats.ttest_ind(a, b, equal_var=False)
            rb = rank_biserial(a, b)
            st.dataframe(pd.DataFrame([
                {"檢定": "Welch t 檢定（比較平均數）", "統計量": t, "p 值": fmt_p(pt), "效果量": f"Cohen's d = {cohens_d(a, b):.3f}"},
                {"檢定": "Mann-Whitney U（比較分布／中位數）", "統計量": rb["U"], "p 值": fmt_p(rb["p"]),
                 "效果量": f"rank-biserial r = {rb['r_rb']:.3f} [{rb['lo']:.3f}, {rb['hi']:.3f}]"},
            ]).style.format({"統計量": "{:,.2f}"}), hide_index=True, use_container_width=True)
            st.markdown(f"比較方向：{cat} = {levels[1]} 相對於 {levels[0]}。" + interp(rb["r_rb"], "rank-biserial r"))
        else:
            st.subheader("連續 × 多類別：ANOVA 與 Kruskal-Wallis")
            groups = [g for g in groups if len(g) > 1]
            f, pf = stats.f_oneway(*groups)
            h, ph = stats.kruskal(*groups)
            grand = d[num].mean()
            eta = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / ((d[num] - grand) ** 2).sum()
            k, n = len(groups), len(d)
            eps = (h - k + 1) / (n - k)
            st.dataframe(pd.DataFrame([
                {"檢定": "單因子 ANOVA（比較平均數）", "統計量": f, "p 值": fmt_p(pf), "效果量": f"η² = {eta:.3f}"},
                {"檢定": "Kruskal-Wallis（無母數）", "統計量": h, "p 值": fmt_p(ph), "效果量": f"ε² = {eps:.3f}"},
            ]).style.format({"統計量": "{:,.2f}"}), hide_index=True, use_container_width=True)
            st.caption("η²、ε² 參考：0.01 小、0.06 中、0.14 大。")
        logb = st.toggle("盒鬚圖使用 log1p", value=d[num].skew() > 2)
        fig = go.Figure()
        for i, lv in enumerate(levels):
            v = d.loc[d[cat] == lv, num]
            fig.add_box(y=np.log1p(v.clip(lower=0)) if logb else v, name=str(lv), boxpoints=False,
                        marker_color=GROUP_COLORS[i % len(GROUP_COLORS)], boxmean=True)
        fig.update_layout(height=460, yaxis_title=num + ("（log1p）" if logb else ""), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.subheader("類別 × 類別：交叉表、卡方檢定、Cramér's V")
        ct = pd.crosstab(d[x].astype(str), d[y].astype(str))
        cv = cramers_v(ct)
        m = st.columns(4)
        m[0].metric("χ²", f"{cv['chi2']:,.1f}")
        m[1].metric("自由度", cv["dof"])
        m[2].metric("p 值", fmt_p(cv["p"]))
        m[3].metric("Cramér's V", f"{cv['V']:.3f}", effect_label(cv["V"]), delta_color="off")
        if cv["min_exp"] < 5:
            st.warning(f"最小期望次數 {cv['min_exp']:.1f} < 5，卡方近似可能不準，建議合併稀有類別或改用 Fisher 精確檢定。")
        st.markdown("**交叉表（次數）**")
        st.dataframe(ct, use_container_width=True)
        st.markdown("**列百分比**")
        st.dataframe(pd.crosstab(d[x].astype(str), d[y].astype(str), normalize="index").style.format("{:.1%}"),
                     use_container_width=True)
