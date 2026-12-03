# 重現 Adaptive-K v2 vs. 傳統濾波器準確率（defense_compare）

本文件說明如何重現投影片與論文中 Adaptive-K v2（Adaptive-FFT-K）和 Kalman、FIR、
Wiener、Gaussian、Savitzky-Golay、randomized smoothing 的準確率比較表。

## 目標數字

數字來自 `inference/2016.10a_165/`，於 2026-04-12 執行，已 commit 在 `fc50260`。
準確率（%）為 SNR 0–18 dB 加權平均，即各 CSV 的 `weighted_avg` 欄位。

| 防禦方法 | CW | EAD-L1 | EAD-EN | FGSM | PGD |
|---|---|---|---|---|---|
| **Adaptive-K v2 (ours)** | **71.3** | **70.8** | **67.5** | 52.0 | **43.4** |
| Adaptive-K (knee only, v1) | 66.6 | 66.2 | 62.2 | 52.2 | 41.8 |
| Spectral-gated | 68.7 | 70.2 | 63.6 | 48.5 | 34.9 |
| Kalman | 65.2 | 62.3 | 60.2 | 46.8 | 36.8 |
| FIR | 62.0 | 57.9 | 57.0 | 46.4 | 38.8 |
| Wiener | 61.6 | 59.1 | 57.4 | 45.6 | 35.3 |
| Savitzky-Golay | 60.3 | 56.7 | 55.7 | 45.6 | 37.6 |
| Gaussian | 60.3 | 57.7 | 53.7 | 46.0 | 34.0 |
| Randomized smoothing | 32.1 | 31.6 | 31.6 | 30.6 | 29.9 |
| No defense | 35.4 | 6.6 | 3.4 | 48.1 | 32.6 |

## 為什麼目前工作目錄的數字對不上

2026-07-05 有一次重跑，用 `--dir_name 2016.10a_165` 覆蓋了 run 165，且**沒有 commit**。
程式碼從 4 月到現在沒有改過，差異只來自參數：

| 項目 | 4 月（目標數字） | 7 月（覆蓋） | 影響 |
|---|---|---|---|
| `--ead_initial_const` | 0.001（預設） | 0.01 | EAD-L1 / EAD-EN 全部方法 |
| `--ead_beta` | 0.001（預設） | 0.01 | EAD-L1 / EAD-EN 全部方法 |
| 濾波器校準檔 | commit 版本 | 重新校準 | Kalman / FIR / Wiener / Gaussian / SG |

例如 Adaptive-K v2 的 EAD-L1 從 70.8 變成 64.1；CW 參數沒變，所以 CW 仍是 71.3。

`--ta_box` **沒有影響**：`util/defense_compare.py` 不讀 `ta_box`，所有攻擊都寫死使用
minmax 正規化（`iq_to_ta_input_minmax` / `ta_output_to_iq_minmax`）。

## 步驟

### 0. 環境

```bash
cd adversarial-rf
source venv/bin/activate
```

需要 `./checkpoint/2016.10a_AWN.pkl` 與 `./data/RML2016.10a_dict.pkl`。
RTX 5060 Ti 需要 torch cu128 版本，舊的 cu124 版本在 GPU 上會靜默失敗。

### 1. 備份 7 月結果，並把 run 165 還原成 4 月版本

不需要 `git revert`：commit 是正確的，被覆蓋的是尚未 commit 的工作目錄。

```bash
# 保留 7 月重跑的結果（可選）
cp -r inference/2016.10a_165 inference/2016.10a_165_jul_rerun

# 還原成 commit 的 4 月版本
git restore inference/2016.10a_165/
```

只想讀數字、不想動工作目錄的話，可以直接讀 git 裡的版本：

```bash
git show HEAD:inference/2016.10a_165/result/defense_compare/defense_compare_eadl1.csv
```

### 2. 取出 4 月的濾波器校準檔

`--calibration_path` 指向一個 JSON，存放 5 個傳統濾波器在每個 SNR（-20 到 18 dB）的參數：

| 濾波器 | 參數 |
|---|---|
| Kalman | `process_noise`, `meas_noise` |
| Wiener | `noise`, `filter_len` |
| Savitzky-Golay | `window_length`, `polyorder` |
| Gaussian | `sigma` |
| FIR | `cutoff`, `numtaps` |

它只影響這 5 個 baseline，不影響 Adaptive-K、no defense 與 randomized smoothing。

```bash
git show HEAD:inference/2016.10a_165/result/calibration_params.json \
  > checkpoint/calibration_params_apr.json
```

**一定要明確傳入 `--calibration_path`。** 不傳的話，`main.py` 會自動抓
`inference/*/result/calibration_params.json` 排序最後的一份，可能拿到錯的版本。

### 3. 執行 defense_compare

```bash
python main.py --mode defense_compare --dataset 2016.10a --ckpt_path ./checkpoint \
  --cw_c 1.0 --cw_steps 100 --cw_lr 0.001 \
  --ead_kappa 0 --ead_lr 0.01 --ead_max_iterations 100 \
  --ead_binary_search_steps 9 --ead_initial_const 0.001 --ead_beta 0.001 \
  --max_per_cell 200 \
  --calibration_path checkpoint/calibration_params_apr.json \
  --dir_name 2016.10a_slides_rerun \
  --skip_confmat --skip_budget
```

| 參數 | 說明 |
|---|---|
| `--dir_name` | **必加**。預設資料夾編號是 `inference/` 底下的項目數量，可能撞到既有的 run 而覆蓋它 |
| `--max_per_cell 200` | 每個 (SNR, 調變) 最多 200 筆 |
| `--skip_confmat --skip_budget` | 只產生準確率表，主表約 30 分鐘 |
| `--attack_list cw,eadl1,...` | 只跑部分攻擊（可選） |

Seed 固定為 2022（`main.py` 預設），測試集與論文相同。

### 4. 讀取結果

輸出在 `inference/2016.10a_slides_rerun/result/defense_compare/`，
每個攻擊一個 `defense_compare_<attack>.csv`，最後一欄 `weighted_avg` 就是上表的數字。

```bash
python - <<'EOF'
import pandas as pd
d = 'inference/2016.10a_slides_rerun/result/defense_compare'
rows = {}
for a in ['cw', 'eadl1', 'eaden', 'fgsm', 'pgd']:
    df = pd.read_csv(f'{d}/defense_compare_{a}.csv').set_index('defense')
    rows[a] = (df['weighted_avg'] * 100).round(1)
print(pd.DataFrame(rows).to_string())
EOF
```

GPU 與 torch 版本在 4 月之後有變動，重跑結果可能和上表有小數點後的差異，
但不應該差到幾個百分點。差很多時，先檢查 EAD 參數與校準檔。

### 5. 重新產生論文圖

`paper/scripts/generate_figures.py` 從 `inference/2016.10a_165/result/defense_compare/` 讀資料。
完成步驟 1 的還原後再重新產生，圖才會和 `paper/latex/main.tex` 的文字（EAD-L1 70.8%）一致：

```bash
python paper/scripts/generate_figures.py
```

## 從頭重新校準（可選）

要產生新的校準檔，而不是用 4 月的版本：

```bash
python main.py --mode calibrate_defenses --dataset 2016.10a --ckpt_path ./checkpoint \
  --max_per_cell 200 --dir_name 2016.10a_calib_new
```

它對每個濾波器、每個 SNR 做網格搜尋，用 CW 攻擊評估，選分數最高的參數：
分數 = 0.5 × 乾淨準確率 + 0.5 × CW 攻擊下的準確率。結果寫到
`inference/2016.10a_calib_new/result/calibration_params.json`，再把這個路徑傳給步驟 3 的
`--calibration_path`。

### 已知問題：校準使用測試集

`main.py` 的 `calibrate_defenses` 分支把 `Signals_test` 傳給 `run_calibration_sweep`，
雖然函式說明寫的是 validation samples。也就是說，baseline 的參數是在測試集上、
用 CW 攻擊調出來的，再拿同一份測試集評估。

- 這只會讓 baseline 變強，所以「Adaptive-K v2 勝過最佳傳統濾波器」的結論偏保守。
- 審稿人仍可能質疑 baseline 做了 test-set tuning。比較乾淨的做法是改在驗證集上校準，
  並在論文中寫明校準用的資料與目標函數。
