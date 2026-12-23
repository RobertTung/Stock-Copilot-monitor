# 🚀 部署教學（GitHub 版，約 10～15 分鐘）

完成後，GitHub 會自動幫你更新 README（不用開電腦、不用其他網站）：

| 內容 | 更新頻率 |
|---|---|
| 今日操作重點、微台空單避險、關鍵價位、指標燈號、籌碼、持股損益、近期訊號（走勢圖收在最下方「📂 更多資訊」） | 每天台北 **09:00**（美股收盤後）、**23:00**（台股收盤、法人與期貨籌碼公布後）、**23:30**（美股開盤後）；改持股或設定後也會立即更新 |
| 3／5／10／15／20／25／30 年回測、組合最佳化（策略鎖定後只更新數字，收在 README 最下方「🧭 使用中的策略與回測」） | 距上次超過 7 天時自動重跑一次；也可手動執行 |

---

## 要上傳的檔案（共 21 個，全部是程式或文字檔，不需要 Excel）

```
tw-us-monitor/
├─ README.md                      看板（系統會自動覆蓋更新）
├─ requirements.txt               需要安裝的套件
├─ .github/workflows/monitor.yml  自動執行排程（隱藏資料夾，務必確認有上傳）
├─ config/
│   ├─ settings.yaml              所有設定（策略、期貨避險、保證金、MU RSU 歸屬時程…）
│   └─ strategy_selected.json     目前使用的策略組合
├─ data/
│   ├─ transactions.yaml          你的持股與交易紀錄（下單後在這裡記一筆）
│   └─ import/台灣加權指數1998-2026.csv.gz   台股 30 年歷史資料（壓縮檔，程式直接讀，不用打開）
├─ docs/SETUP.md、STRATEGY.md     本說明、策略說明
└─ monitor/（12 個 .py）          主程式
```

第一次執行後系統會自動產生 `docs/img/`（README 的圖）、`data/cache/`、`data/state/`、`backtest_results/`，不用上傳。
其中 `data/cache/`、`backtest_results/` 裡的 `.csv` 是程式自己讀寫的暫存資料，不用理會、也不要用 Excel 開啟後存檔。

## 1. 建立 GitHub「私人」repo 並上傳

1. 登入 GitHub → 右上角 **＋ → New repository** → 名稱 `tw-us-monitor` → 選 **Private**（持股資料不要公開）→ **Create repository**。
2. 上傳檔案（擇一）：
   - **A. 網頁上傳**：repo 頁面 → **Add file → Upload files** → 把解壓後資料夾裡的「所有檔案與資料夾」拖進去 → **Commit changes**。
     ⚠️ `.github` 是隱藏資料夾，常常沒被拖進去。上傳後確認 repo 裡有 `.github/workflows/monitor.yml`；
     沒有的話：**Add file → Create new file**，檔名輸入 `.github/workflows/monitor.yml`，把壓縮檔裡同名檔案的內容貼上 → Commit。
   - **B. 用 git**（會連同隱藏資料夾一起上傳）
     ```bash
     unzip tw-us-monitor.zip && cd tw-us-monitor
     git init && git add . && git commit -m "init"
     git branch -M main
     git remote add origin https://github.com/<你的帳號>/tw-us-monitor.git
     git push -u origin main
     ```
3. repo **Settings → Actions → General → Workflow permissions** → 選 **Read and write permissions** → **Save**。

## 2. 第一次執行

1. 進 **Actions** 分頁，若出現提示請按 **I understand my workflows, go ahead and enable them**。
2. 左側選 **📊 台股美股監測（自動更新 README）** → **Run workflow** → backtest 欄填 `force` → **Run workflow**。
3. 約 10～20 分鐘後完成：下載美股 30 年資料與台股籌碼、重新回測並鎖定策略、產生 README 與圖表。
   （上傳後到第一次跑完之前，README 的圖片會暫時顯示不出來。）
4. （可選）FinMind token：**不設也能正常運作**。台股籌碼用的都是 FinMind 免費資料，不帶 token 每小時可抓 300 次，
   本系統第一次約 11 次、之後每次 3 次；某次抓失敗或只抓到一部分，之後每次執行會自動補抓，三種籌碼補齊前台股策略不會鎖定。
   想更穩定（額度提高到每小時 600 次）：到 <https://finmindtrade.com> 免費註冊並完成 Email 驗證、取得 token →
   repo **Settings → Secrets and variables → Actions → New repository secret**，名稱 `FINMIND_TOKEN`，貼上 token。
   README 最下方「⚙️ 資料來源狀態」連續 2～3 天出現 FinMind 籌碼失敗時，再設也可以。

## 3. 日常使用

1. **看 README**（電腦或手機 GitHub App）：最上面「🚦 今日操作重點」表格＋彩色提示框就是今天要做的事。
   - 🟢 多頭續抱｜🟡 多頭已調節｜🟠 過熱調節／右側轉折｜🔵 空頭摸底中｜🔴 空頭防守｜🚨 黑天鵝
   - **👉 建議動作（預設「續抱模式」）**：持股**高於**模型目標時顯示「⏸️ 續抱（高於模型 X%）」，不催你減碼；只有兩種情況才會叫你下單：
     - **出現賣出訊號**（轉空頭、黑天鵝、高檔調節、右側停損…）：賣出「訊號讓模型目標下降的幅度」，例如右側停損 63%→53% 就賣資金池的 10%，
       但不會賣到低於模型目標；**轉空頭／黑天鵝則直接全數出場**（賣到模型目標）。提示保留 3 個交易日，在 `transactions.yaml` 記錄賣出後就消失。
       MU 只在轉空頭／黑天鵝出場時提示。
     - **低於模型目標**（例如多頭確認回補 100%）：買到目標為止，最多用完該資金池的現金。
     - 想改回「每天都對齊模型目標」：`config/settings.yaml` 的 `action:` 底下加一行 `above_target: align`。
   - **下一步**：彩色提示框最後幾行，每行一個會讓模型目標改變的價位（往上：右側／多頭確認；往下：右側停損、轉空頭、黑天鵝）。
     「買進 22.5%」是**模型目標**往上加 22.5%；後面「👉」才是**依你目前持股**、觸發後要下單的張數／股數，例如
     「👉 **買進 00685L 68 張**（約 NT$ 690,889）」「👉 **賣出 SOXL 59 股、MUU 144 股**（約 US$ 3,421）」「👉 不用買（目標升至 78%，你屆時約 89%）」。
     規則和「建議動作」相同：高於目標不用買、賣出只賣訊號的幅度、轉空頭／黑天鵝全數出場、買進最多用完該資金池現金。
     ETF 價格以「指數漲跌 × 槓桿」估算到觸發價（00685L ×2、SOXL ×3、MUU ×2），所以是預估；觸發後以當天表格的「建議動作」為準。
   - 「🛡️ 微台空單避險」：🟢 不需要空單｜🔴 建立空單 N 口｜🟠 回補｜🔵 維持空單｜🔁 轉倉提醒
   - 「🎯 關鍵價位」：價格由上到下排列，➡️ 是現價；✅ 已達成、⬜ 未達成的條件一目了然；動作欄的「👉」和下一步一樣，是依你目前持股估算的張數／股數。
   - **⏰ 訊號日 vs 操作日**：訊號一律用收盤價確認（訊號日），**下一個交易日**才操作（操作日）；回測也是以操作日收盤價成交。
     - 🇹🇼 00685L：台股 13:30 收盤確認 → 23:00 README 顯示 → 下一個交易日日盤下單。
     - 🇺🇸 SOXL／MUU／MU：美股收盤（台北清晨）確認 → 09:00 README 顯示 → 當天晚上 22:30（夏令 21:30）美股開盤後下單。
     - 「近期模型訊號」表同時列出訊號日與操作日；「今日操作重點」下方的 ⏰ 表格寫明這次該在哪個時段下單。
     - 09:00 更新時台股可能剛開盤、23:00／23:30 更新時美股在盤中：盤中價格只用來估算張數與「⏳ 盤中預警」，不會改變訊號。
   - README 最下方「📂 更多資訊」平常是收起來的，點開才顯示：📈 走勢圖、✍️ 記錄格式、🧭 使用中的策略與回測（🔒 已鎖定＝不會再換策略）、⚙️ 資料來源狀態。
     策略還沒鎖定時（例如台股籌碼還沒補齊），「⚠️ 注意事項」會出現一行提醒；鎖定後提醒自動消失。
2. **下單後記一筆**：打開 `data/transactions.yaml` → 右上角 ✏️ → 在最下面加一行 → **Commit changes**，約 1～3 分鐘 README 自動更新。
   ```yaml
     - 2027-01-05, 00685L, SELL, 207張, 7.70, 1600, 依建議減碼
     - 2027-01-05, SOXL, SELL, 354, 45.10, 0,
     - 2027-03-02, TMF, SHORT, 11口, 31200, 250, 202703
     - 2027-04-15, TMF, COVER, 11口, 33500, 250, 202704
     - 2027-05-02, CASH_TW, DEPOSIT, 100000, 1, 0, 加碼資金
   ```
   - 每行開頭是兩個空白加「- 」，欄位依序：日期, 代號, 動作, 數量, 價格, 手續費, 備註（以半形逗號分隔，備註可省略）。
   - 動作：`BUY` 買進、`SELL` 賣出、`SHORT` 期貨做空、`COVER` 期貨回補、`DEPOSIT`／`WITHDRAW` 現金存入／提出、
     `VEST` RSU／ESPP 入帳、`DIV` 現金股利、`SPLIT` 分割合併。
   - 數量：台股可寫 `207張`（自動 ×1000）或股數；期貨寫口數（`11口`）；現金寫金額、價格填 1。
   - 備註裡請用全形「：」「＃」（半形 `:`、`#` 會被當成格式符號）。寫錯了直接改那一行再 Commit 即可（系統每次都從頭重算）。
3. **現金**：賣出 00685L 的錢與期貨損益自動計入台股資金池 `CASH_TW`；賣出 SOXL／MUU 的錢進 `CASH_US`。
4. **MU RSU**：`config/settings.yaml` 的 `rsu.schedule`（歸屬日: 股數）一到就自動加入持股，不用記；有新的 RSU 直接往下加一行；ESPP 入帳請記一筆 `VEST`。
5. **微台空單**（README 出現 🔴「建立空單 N 口」時）：
   1. 先開期貨帳戶，依 README「啟動時預估」準備保證金（含 8% 緩衝）。
   2. 台股收盤確認後，在接下來的期貨交易時段（夜盤 15:00～隔天 05:00，或下一個交易日日盤 08:45～13:45），
      做空**近月**微台（TMF）N 口 → 記一筆 `SHORT`（備註填合約月份，例如 202703）。
   3. 出現 🟠「回補 N 口」→ 買回平倉 → 記一筆 `COVER`。
   4. 每月第 3 個星期三結算；持有空單時，結算前 2 個交易日會提醒轉倉（回補舊月份＋做空新月份，各記一筆）。
   5. 熟練後改小台：`config/settings.yaml → futures.instrument` 改成 `MTX`（1 口小台＝5 口微台）。

## 4. 調整策略

| 想改什麼 | 改哪裡 |
|---|---|
| 調節比例、左右側比例的預設值、分批數 | `config/settings.yaml` → `action`（有 30 年回測時以 `strategy_selected.json` 的最佳值為準） |
| 期貨避險規則、微台／小台、保證金與手續費 | `config/settings.yaml` → `futures` |
| 自己固定左右側比例（例如 80／20） | `config/strategy_selected.json` 該市場 `combo` 的 `"left_share"` 改成 `0.8`，並把 `"locked"` 改 `true` |
| 黑天鵝門檻、左側分批門檻、停損 | `config/settings.yaml` → `markets.TW/US.thresholds` |
| 回測期間、評分權重（報酬／勝率／風險） | `config/settings.yaml` → `backtest` |
| SOXL／MUU 資金比例 | `config/settings.yaml` → `holdings.SOXL/MUU.sleeve_weight` |
| 建議動作要不要每天對齊模型 | `config/settings.yaml` → `action:` 加 `above_target: align`（每天對齊）；不寫＝`hold`（高於模型續抱，只在賣出訊號／需要買進時提示）；賣出訊號保留天數 `sell_alert_days: 3` |
| 重新最佳化並換組合 | `config/strategy_selected.json` 把該市場 `"locked": true` 改 `false` → Actions → Run workflow，backtest 填 `force` |

在 GitHub 網頁上改完 Commit，系統會自動重算並更新 README。

## 5. 常見問題

- **README 沒更新**：Actions 分頁看是否有紅色 ✗，點進去看紀錄。整點附近 GitHub 排程較忙，可能延遲 5～20 分鐘。
- **想改更新時間？** 編輯 `.github/workflows/monitor.yml` 的 `cron`。GitHub 用 UTC 時間＝台北時間減 8 小時，
  例如台北 09:00 → `"0 1 * * *"`、23:00 → `"0 15 * * *"`、23:30 → `"30 15 * * *"`；只想在交易日更新：台股 23:00 那行最後的 `*` 改 `1-5`（週一～五），美股 09:00 那行改 `2-6`（週二～六，抓前一晚收盤）。
- **走勢圖在哪？什麼時候更新？** 收在 README 最下方「📂 更多資訊 → 📈 走勢圖」。每個市場收盤後才重畫（09:00 畫美股、23:00 畫台股），盤中只更新文字，避免 repo 圖檔越來越大。回測圖與參數掃描圖已取消（舊圖檔會自動刪除）。
  `docs/img` 裡的走勢圖或國旗小圖被刪掉時，README 會暫時破圖，下一次執行會自動重畫；想馬上補：Actions → Run workflow。
- **電腦上國旗變成「TW」「US」字母？** Windows 的表情符號字型沒有國旗，所以 README 的國旗改用 `docs/img/flag_TW.png`、`flag_US.png` 小圖（系統自動產生），電腦、手機都看得到。
- **Yahoo 抓不到資料**：系統會自動改用 FRED／證交所／FinMind／本地快取，README 最下方「資料來源狀態」會標示。
- **台股回測已經有結果了嗎？** 有。已內含你提供的加權指數日K（1998/01/03～2026/12/18，共 7,198 筆，`data/import/`）。
  唯一還沒納入的是台股籌碼（外資、外資台指期未平倉、融資）：第一次執行時自動下載，把籌碼一起比較、重新最佳化並鎖定。
  之後不需要改程式。
- **想自己補歷史資料（例如 Investing.com 下載的 CSV）？** 上傳到 `data/import/` → Commit，系統會自動併入並重算。
  檔名含「加權／TAIEX」「費城半導體／SOX」「SOXL」「MUU」等字會自動辨識，其他請在檔名開頭加代號，例如 `[^SOX] 費半.csv`。
  自備資料優先於線上資料；與既有資料差異過大（中位數 > 3%）會拒絕套用。
- **保證金會自動更新嗎？** 會，每次執行都會抓期交所「保證金一覽表」；抓不到才用 `settings.yaml → futures.contracts` 的數字。
  手續費請依你的期貨商修改 `fee`。
- **為什麼現在不用做空？** 回測顯示台股空頭反彈很猛，太早放空常常空在低點；規則只在「空頭擴大」（出場點再跌 30% 且在月線下）
  才啟動。目前的啟動價位會顯示在 README。
- **私人 repo 的 Actions 免費額度**：每月 2,000 分鐘；每天 3 次、每次約 2～4 分鐘，每月約 180～360 分鐘（回測那次會較久）。
- **本機執行（不需要也可以）**：
  ```bash
  pip install -r requirements.txt
  python -m monitor update          # 抓資料、算訊號、產生 README
  python -m monitor backtest        # 重新回測＋最佳化
  python -m monitor import 檔案.csv  # 匯入自己下載的歷史日K（會先做品質檢查）
  ```

## 6. 更新程式（收到新版時）

新版會打包成一個「一次上傳」壓縮檔，裡面只放**有改過的** `monitor`、`docs` 兩個資料夾（程式與說明文件），不是整個 repo。
上傳只會新增或覆蓋同名檔案，repo 裡其他資料夾和檔案都不會被動到。

1. 解壓縮後打開資料夾，選取 `monitor`、`docs` 兩個資料夾。
2. repo 首頁 → **Add file → Upload files** → 把兩個資料夾**一起拖進去**（同名檔案會直接覆蓋）→ **Commit changes**。
   「choose your files」只能選檔案、不能選資料夾，請用拖的。
3. 上傳後會自動執行一次，約 2～4 分鐘 README 就會更新；需要重新回測時會久一些。

⚠️ **repo 裡的資料夾和檔案一個都不要刪**，也不要先刪掉 `monitor` 再上傳（刪除也會觸發一次執行，那次會失敗）。直接拖進去覆蓋就好。

| 檔案／資料夾 | 內容 | 刪掉會怎樣 |
|---|---|---|
| `.github/workflows/monitor.yml` | 自動排程 | 不會再自動執行，README 停止更新 |
| `requirements.txt` | 執行需要的套件清單 | 每次執行都失敗 |
| `config/settings.yaml` | 你的設定（RSU、手續費、微台／小台等） | 每次執行都失敗 |
| `config/strategy_selected.json` | 系統鎖定的策略 | 鎖定消失，要從頭重選，組合可能改變 |
| `data/transactions.yaml` | 期初持股、現金與買賣紀錄 | 紀錄全部消失，建議會以 0 持股計算 |
| `data/import/` | 你匯入的歷史日K | 少了優先使用的自備資料 |
| `README.md`、`docs/img/`、`data/cache/`、`data/state/`、`backtest_results/` | 系統自動產生（看板、走勢圖、下載的價格與籌碼、回測結果） | 下次會重新產生，但要重新下載籌碼、重跑回測 |

其中 `data/transactions.yaml`、`config/settings.yaml`、`config/strategy_selected.json` 以 GitHub 上的版本為準，也不要拿舊的壓縮檔覆蓋。
