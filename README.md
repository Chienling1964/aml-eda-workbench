# 反洗錢帳戶層級 EDA 工作台（第二組）

## 安裝與啟動（Windows）

```bash
cd "期中報告\streamlit\app"
pip install -r requirements.txt
streamlit run app.py
```

瀏覽器會自動開啟 http://localhost:8501 。

## 頁面

| 頁面 | 功能 |
|---|---|
| 🏠 首頁與資料 | 抽樣設計說明、母體與樣本比例、交易抽樣 vs 帳戶抽樣對照；可上傳其他 CSV |
| 📋 PART 1｜Codebook 與變數檢查 | 可編輯 codebook（型態、說明、刪除勾選）、缺失率、因型態轉換造成的缺失、刪除後增加完整樣本數；【🚀 執行第一步】；下載 codebook.csv |
| 🧹 PART 2｜樣本品質處理 | 結構性缺失的處理規則、重複列、IQR 離群值（標記／排除）；【🚀 執行第二步】；下載最終清理資料集 |
| 📑 全域敘述統計 (Table 1) | 連續 → 類別 → 目標 三區塊，可依目標分組；類別只列前 10 名；下載 CSV |
| 📈 單一變數視覺化分析 | ①變數 ②分組 ③圖（直方圖、Q-Q、小提琴、盒鬚、誤差長條）④Mean ± SD／SEM／95% CI ⑤資料點；指標卡、五數摘要、D'Agostino-Pearson 常態性；類別變數顯示 Wilson 95% CI |
| 🔗 雙變數關聯分析 | 一鍵計算所有特徵 vs 目標（Mann-Whitney U、Welch t、卡方，含效果量，可依活躍度分層）；任選兩變數自動選方法（Pearson/Spearman/Kendall、t 檢定/MWU、ANOVA/Kruskal-Wallis、卡方/Cramér's V） |
| 🧾 帳戶交易明細 | 單一帳戶的資金進出時間軸、往來對手、支付方式 |

## 資料

程式預設讀取 `期中報告\報告產出\data\`（請保持資料夾結構）。若要把 app 單獨搬走，可在 app 旁建立 `data\` 資料夾並放入下列檔案，程式會優先使用。

- `saml_accounts_clean.csv`：158,040 個帳戶 × 27 欄（分析用）
- `saml_accounts_tx.parquet`：抽中帳戶的全部 4,077,923 筆交易（帳戶明細頁使用）
- `saml_accounts_label_info.csv`：標籤描述欄（洗錢型態等，**不入模**）
- `codebook.csv`、`sampling_metadata.json`、`tx_sampling_comparison.csv`、`population_vs_sample.csv`
