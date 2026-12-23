# 基於深度學習（CNN）的影像識別分類 — 貓狗分類

## 一、專案簡介

本專案使用卷積神經網路（Convolutional Neural Network, CNN）對貓與狗的照片進行二元分類。
實作流程參考 CSDN 部落客「嵌入式碼農札記」的文章（從零開始設計實現一款基於深度學習的圖像識別演算法），以 Python、OpenCV 與 TensorFlow 完成資料前處理、模型訓練、評估與單張圖片識別。

| 項目 | 內容 |
|---|---|
| 任務 | 影像二元分類（Cat / Dog） |
| 方法 | 自建 CNN（4 層卷積 + 5 層全連接） |
| 使用工具 | Python、OpenCV、TensorFlow / Keras、pandas、scikit-learn、matplotlib |
| 程式碼 | [影像識別.ipynb](影像識別.ipynb) |

## 二、資料集

使用 `PetImages` 貓狗照片資料集，每個類別一個資料夾：

| 類別 | 標籤 | 原始張數 | 可用張數 |
|---|---|---|---|
| Cat | 0 | 12,499 | 12,498（1 張圖檔損壞，已排除） |
| Dog | 1 | 12,499 | 12,499 |
| 合計 | | 24,998 | 24,997 |

資料以分層抽樣切分為訓練集 / 驗證集 / 測試集 = 80% / 10% / 10%（19,997 / 2,500 / 2,500 張），各集合中貓狗比例一致。

## 三、方法與流程

### 1. 資料前處理
- **清理**：以 OpenCV 讀取每張圖片，無法讀取或損壞的圖片直接排除。
- **重新命名**：輸出檔名為 `類別編號-序號.jpg`（例如 `0-15.jpg` 為第 15 張貓圖），標籤可直接由檔名取得。
- **尺寸統一**：CNN 的輸入尺寸必須固定，因此所有圖片統一縮放為 200×200 像素，存放於 `processed/`。原始資料夾 `PetImages/` 不做任何更動。
- **正規化**：像素值除以 255，縮放到 0～1 之間。

### 2. 建立標籤檔
將每張圖片的路徑與標籤寫入 `train.csv`，並以 one-hot encoding 產生 `label_0`、`label_1` 欄位，作為模型的訓練標籤。

### 3. 資料增強
僅對訓練集進行隨機水平翻轉、旋轉（±10%）與縮放（±10%），增加資料多樣性以降低過擬合。

### 4. 模型架構

| 區塊 | 組成 | 輸出尺寸 |
|---|---|---|
| 輸入 | 200×200 RGB 影像 | 200×200×3 |
| 卷積區塊 1 | Conv 3×3（64, ReLU）→ MaxPool 2×2 → BatchNorm → Dropout 0.25 | 99×99×64 |
| 卷積區塊 2 | Conv 3×3（64, ReLU）→ MaxPool 2×2 → BatchNorm → Dropout 0.25 | 48×48×64 |
| 卷積區塊 3 | Conv 3×3（64, ReLU）→ MaxPool 2×2 → BatchNorm | 23×23×64 |
| 卷積區塊 4 | Conv 3×3（32, ReLU）→ MaxPool 2×2 → BatchNorm | 10×10×32 |
| 展平 | Flatten | 3,200 |
| 全連接 1 | Dense 256（ReLU）→ BatchNorm → Dropout 0.5 | 256 |
| 全連接 2～4 | Dense 128 → 64 → 32（ReLU，前兩層接 Dropout 0.5） | 32 |
| 輸出層 | Dense 2（Softmax） | 2 |

總參數量：958,786。

### 5. 訓練設定

| 設定 | 值 |
|---|---|
| 損失函數 | Categorical Cross-Entropy |
| 最佳化器 | Adam（初始學習率 0.001） |
| Batch size | 32 |
| 最大 Epoch | 30 |
| Early Stopping | 驗證損失連續 6 個 epoch 未改善即停止，並還原最佳權重 |
| 學習率調整 | 驗證損失連續 3 個 epoch 未改善，學習率減半 |
| 類別權重 | 依各類別樣本數自動計算，避免類別數量不平衡造成偏差 |
| 模型保存 | 保存驗證準確率最高的模型至 `model/best_model.keras` |

### 6. 評估與識別
- 以測試集計算準確率、Precision、Recall、F1-score，並繪製混淆矩陣。
- `predict_value()` 可識別單張圖片；當最高預測機率低於門檻值（預設 0.6）時，輸出「recognise fail」，避免信心不足的錯誤判斷。

## 四、實驗結果

| 指標 | 數值 |
|---|---|
| 測試集準確率（Accuracy） | 94.84% |
| 測試集損失（Loss） | 0.1426 |
| 訓練 Epoch 數 | 30（達到上限，未觸發 Early Stopping） |

### 分類報告（測試集 2,500 張）

| 類別 | Precision | Recall | F1-score | 張數 |
|---|---|---|---|---|
| Cat | 0.9288 | 0.9712 | 0.9496 | 1,250 |
| Dog | 0.9698 | 0.9256 | 0.9472 | 1,250 |
| Macro avg | 0.9493 | 0.9484 | 0.9484 | 2,500 |

### 混淆矩陣

| 實際 \ 預測 | Cat | Dog |
|---|---|---|
| **Cat** | 1,214 | 36 |
| **Dog** | 93 | 1,157 |

### 結果分析
- **整體表現**：測試集準確率 94.84%，貓與狗的 F1-score 都在 0.95 左右，兩類表現接近。
- **錯誤類型**：主要錯誤是把狗誤判成貓（93 張），比把貓誤判成狗（36 張）多，因此 Dog 的 Recall（0.9256）較低、Cat 的 Recall（0.9712）較高。
- **訓練曲線**：訓練與驗證的 Loss 一起從約 0.7 下降到約 0.17，Accuracy 一起上升到約 0.93～0.94，兩條曲線差距小，沒有明顯過擬合。前 15 個 epoch 驗證曲線波動較大，之後趨於穩定。
- **改進方向**：第 30 個 epoch 時驗證 Loss 仍略有下降，增加訓練 epoch 數可能可以再提升準確率。
- **單張識別示範**：從測試集抽出的 6 張圖片全部辨識正確，預測機率介於 0.90～1.00。

詳細的訓練曲線與混淆矩陣圖請見 notebook 第 6、7 節的輸出。

## 五、與參考文章的差異

| 項目 | 參考文章 | 本專案 |
|---|---|---|
| TensorFlow 版本 | 1.x（`tf.placeholder`、`tf.Session`） | 2.x（`tf.keras`）。1.x 的 API 已移除，改寫為等價的 Keras 寫法，模型層數與結構相同 |
| 資料前處理 | 直接改名、覆蓋原圖並刪除原資料夾 | 處理結果另存於 `processed/`，保留原始資料 |
| 分類數 | 5 類 | 2 類（Cat / Dog） |
| 中文路徑 | 未處理 | Windows 上 `cv2.imread` 無法讀取中文路徑，改用 `np.fromfile` + `cv2.imdecode` 讀寫 |
| 低信心判斷 | 判斷寫在 `return` 之後，實際不會執行 | 修正為先判斷門檻值再回傳結果 |
| 攝影機即時識別 | 有 | 移除，僅保留單張圖片識別 |
| 訓練輔助 | 固定 100 個 epoch | 加入資料增強、Early Stopping、學習率調整、類別權重 |

## 六、執行方式

### 環境
- Anaconda（Python 3.13）
- 主要套件：`tensorflow 2.22`、`opencv-python 5.1`、`tensorboard`、`pandas`、`scikit-learn`、`matplotlib`

安裝套件：
```bash
pip install tensorflow opencv-python tensorboard
```

> Windows 原生 TensorFlow（2.11 版以後）不支援 GPU，本專案以 CPU 訓練，每個 epoch 約需 6 分鐘。

### 步驟
1. 將資料集放在 `PetImages/Cat`、`PetImages/Dog`。
2. 以 VS Code 或 Jupyter 開啟 `影像識別.ipynb`，kernel 選擇 Anaconda 的 Python。
3. 依序執行所有儲存格：前處理 → 產生 CSV → 建立模型 → 訓練 → 評估 → 識別。
4. 識別自己的圖片：
   ```python
   predict_value("image", r"C:\path\to\your_image.jpg")
   ```

## 七、專案結構

```
影像識別分類/
├── PetImages/            原始資料集（Cat、Dog）
├── processed/            前處理後的 200×200 圖片
├── model/
│   └── best_model.keras  訓練完成的最佳模型
├── train.csv             圖片路徑與標籤
├── 影像識別.ipynb         主程式
└── README.md
```

## 八、參考資料

- 嵌入式碼農札記，CSDN 原創文章（基於深度學習的圖像識別演算法實作）：https://blog.csdn.net/qq_37037348/article/details/125029992
- TensorFlow 官方文件：https://www.tensorflow.org/
- OpenCV 官方文件：https://opencv.org/
