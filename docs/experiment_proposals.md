# 実験提案: uhd-EEGデータセットを使った新規分析

このドキュメントでは、既存の研究成果を踏まえた上で、新たな示唆を得るための3つの実験アイデアを提案します。

## 背景

既存の論文では以下が証明済み：
- 5色単語の高精度デコーディング（90%以上）
- データ量に応じた精度向上（スケーリング則）
- 電極配置非依存モデルの実現
- Gmail制御のリアルタイムBCIデモ

これらの「巨人の肩」に乗り、**実用化や脳科学的理解に示唆を与える小規模実験**を提案します。

---

## 📈 進捗状況（最終更新: 2026-04-07）

### ✅ 完了したこと

#### 1. 環境構築とデータ準備
- [x] リポジトリのクローン完了
- [x] uv環境のセットアップ完了
- [x] データダウンロード完了（sub-1のみ、558MB）
  - 被験者1の2セッション分（20230511: minimally overt、20230529: overt + covert）
- [x] 前処理完了（`bids/extract_from_bids.py`）
  - 491トライアル（100 + 54 + 37 + 100 + 100 + 50 + 50）
  - BIDSフォーマット → numpy配列（.npy）に変換

#### 2. 提案3: UMAP可視化の実装と実行 🎉
- [x] `umap-learn` パッケージの追加
- [x] `plot_figures/analyze_semantic_space.py` スクリプトの作成
- [x] 実行完了（2026-04-07）

**結果:**
- データ: 100トライアル（minimally overt、キャリブレーション用）
- 次元削減: 368,640次元（128ch × 2,880samples）→ 2次元
- 出力: `docs/semantic_space_umap.png`

**主な発見:**

| 観察 | 意味 |
|------|------|
| Orange ↔ Violet の距離: 0.458 | ほぼ重なっている |
| Green ↔ Orange の距離: 0.479 | 非常に近い |
| Magenta ↔ Yellow の距離: 1.449 | やや近い、他と分離 |
| Green ↔ Yellow の距離: 4.527 | 最も遠い（視覚的類似性と逆） |

**解釈:**
1. **Green, Orange, Violet** が脳波パターンで重なる
   - 小声での発話時、これら3色の脳活動は似ている
   - AIモデルが混同しやすい可能性
2. **Yellow と Magenta** は独自のクラスタを形成
   - 他の色と明確に区別される脳波パターン
3. **視覚的類似性と脳波パターンは一致しない**
   - Green（緑）と Yellow（黄）は視覚的に似ているが、脳波では最も遠い

---

### 🔜 次のステップ（優先順位順）

#### ステップ1: 他の発話条件での検証（推奨）
**目的:** 発話条件（overt, covert）で脳波パターンが変わるか確認

**実行方法:**
```bash
# Overt（通常発話）での可視化
uv run python -c "
from plot_figures.analyze_semantic_space import visualize_semantic_space
visualize_semantic_space(subject='subject1', date='20230529', session='backup_calibrated_1')
"

# Covert（無声）での可視化
uv run python -c "
from plot_figures.analyze_semantic_space import visualize_semantic_space
visualize_semantic_space(subject='subject1', date='20230529', session='backup_calibrated_2')
"
```

**期待される示唆:**
- 声の大きさで脳波パターンが変わるか？
- Covert（無声）でも同じクラスタリングが見られるか？
- 条件間で一貫性があれば、脳の内部表現を反映している証拠

#### ステップ2: 提案1の実装（時間的重要性マップ）
**前提条件:** Integrated Gradientsの結果が必要
- まず `plot_figures/plot_contribution.py` を実行してIGスコアを生成
- その後、時系列方向の重要度を可視化

**所要時間:** 2〜3時間（モデル学習済みの場合）

#### ステップ3: 提案2の実装（3電極チャレンジ）
**前提条件:** モデルの再学習が必要
- 計算コスト高（数時間〜1日）
- GPU推奨（M3 MacのMPSでも可）

**所要時間:** 1日程度

---

### 🤔 追加の分析アイデア（オプション）

基づいて提案3の結果に基づいて、以下の追加分析も可能：

1. **時間ウィンドウの影響**
   - 現在: 全11秒間のデータを使用
   - 試すこと: 最初の3秒だけ、中間の3秒だけ、など
   - 期待: どの時間帯が最も識別に重要か特定

2. **電極サブセットでのクラスタリング**
   - 現在: 全128電極を使用
   - 試すこと: 前頭部のみ、側頭部のみ、など
   - 期待: どの脳領域が色の識別に重要か特定

3. **トライアル平均化の効果**
   - 現在: 各トライアルを個別にプロット
   - 試すこと: 同じ色の複数トライアルを平均化
   - 期待: ノイズを減らしてクラスタがより明確に

---

## 🎯 提案1: 時間的重要性マップ（どのタイミングで脳が決めているか）

### 仮説
人が色を言う時、脳は発話の「準備期」「発話期」「終了期」のどこで最も重要な判断をしているのか？

### 背景
- 既存研究では「どの電極が重要か」は分析済み（Integrated Gradients）
- しかし「いつ重要な処理が起きているか」の時系列分析は未実施

### アプローチ

1. 既存の `plot_figures/plot_contribution.py` を活用
2. Integrated Gradientsの時系列方向の重要度を可視化
3. 5つの色それぞれで、重要な時間帯のヒートマップを作成

```python
# 例: 各色の時系列重要度プロット
import numpy as np
import matplotlib.pyplot as plt

# Integrated Gradientsから時系列重要度を取得
# shape: (n_trials, 128_channels, 320_timepoints)
ig_scores = load_integrated_gradients()

# 時間軸で平均して各時点の重要度を計算
temporal_importance = ig_scores.mean(axis=1)  # (n_trials, 320)

# 色ごとに平均
colors = ['green', 'magenta', 'orange', 'violet', 'yellow']
for color_idx, color_name in enumerate(colors):
    color_importance = temporal_importance[labels == color_idx].mean(axis=0)
    plt.plot(color_importance, label=color_name)

plt.xlabel('Time (samples at 256Hz)')
plt.ylabel('Average Importance')
plt.title('Temporal Importance by Color Word')
plt.legend()
plt.savefig('temporal_importance_map.png', dpi=300)
```

### 期待される示唆

- **色ごとに判断タイミングが異なる場合**: 脳の語彙処理に単語特有の時間構造がある
- **共通のピークがある場合**: 音声デコーディングの「最適な切り出しウィンドウ」が特定できる
- **実用的価値**: リアルタイムBCIの遅延を最小化できる時間帯を特定

---

## 🎯 提案2: 3電極チャレンジ（ウェアラブル化への示唆）

### 仮説
128電極→3電極（耳裏2つ + 額1つ）にダウンサンプリングしても、意外と精度が保たれるのでは？

### 背景
- 実用的なBCIは「128電極の準備は非現実的」
- 論文では電極密度削減の実験（show_montage_decimation.py）があるが、精度評価は未実施
- ウェアラブルデバイスは通常3〜8電極程度

### アプローチ

1. `uhd_eeg/models/CNN/EEGNet.py` の `EEGNet_with_mask` を活用
2. 特定の3電極のみを使用するマスクを作成
3. 精度の変化を定量化

```python
import numpy as np
from uhd_eeg.models.CNN.EEGNet import EEGNet_with_mask

# 耳裏と前額部の電極インデックスを特定（要確認）
# 例: 左耳裏、右耳裏、前額中央
target_channels = [10, 25, 63]  # 実際の電極配置から決定

# マスク作成（128次元のうち3つのみ1、残りは0）
mask = np.zeros(128)
mask[target_channels] = 1

# モデル学習時にマスクを適用
model = EEGNet_with_mask(args, T=dataset.window_eegnet, mask=mask)

# ベースライン（128電極）との精度比較
# - 128電極: ~94% (既存結果)
# - 3電極: ?% (新規測定)
```

### 実験バリエーション

| 電極数 | 配置例 | 仮説精度 |
|--------|--------|----------|
| 128    | 全電極 | 94% (既知) |
| 32     | 左半球均等配置 | 85%? |
| 8      | 耳周辺 + 前頭部 | 70%? |
| 3      | 両耳裏 + 前額 | 50%? |

### 期待される示唆

- **最小電極数での性能限界**を定量化
- ウェアラブルBCIの実現可能性を評価
- コスト・利便性と精度のトレードオフを明確化

---

## 🎯 提案3: 脳波の意味空間マッピング（UMAP可視化）

### 仮説
「green」と「yellow」は視覚的に似ているが、脳波パターンも似ているのか？
逆に「magenta」は視覚的に独特だが、脳波も離れているか？

### 背景
- 既存研究は「分類精度」にフォーカス
- しかし「5色の脳波が意味空間でどう配置されているか」は未可視化
- もし色の意味的類似性（視覚的・言語的）が脳波パターンに反映されていれば、脳の概念表現の証拠になる

### アプローチ

新しいスクリプト `plot_figures/analyze_semantic_space.py` を作成：

```python
"""
脳波データの意味空間可視化

UMAPを使って128ch×320samplesの高次元データを2次元に圧縮し、
5つの色単語が脳波空間でどう配置されているかを可視化する。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from plot_figures.src.load_ephys import load_ephys

def visualize_semantic_space(subject="sub-1", date="20230511", task_idx=1):
    """
    脳波の意味空間を可視化

    Args:
        subject: 被験者ID
        date: 実験日
        task_idx: タスクインデックス
    """
    # データ読み込み
    eegs, table = load_ephys(date, task_idx, subject, "eeg")

    # 形状確認: (n_trials, 128_channels, 320_timepoints)
    print(f"Data shape: {eegs.shape}")

    # 2次元に平坦化: (n_trials, 128*320)
    eegs_flat = eegs.reshape(len(eegs), -1)

    # UMAP次元削減
    print("Running UMAP dimensionality reduction...")
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        metric='euclidean',
        random_state=42
    )
    embedding = reducer.fit_transform(eegs_flat)

    # 可視化
    colors_dict = {
        0: 'green',
        1: 'magenta',
        2: 'orange',
        3: 'violet',
        4: 'yellow'
    }

    plt.figure(figsize=(12, 10))
    for label, color in colors_dict.items():
        idx = table['label'] == label
        plt.scatter(
            embedding[idx, 0],
            embedding[idx, 1],
            c=color,
            label=color,
            alpha=0.6,
            s=50,
            edgecolors='black',
            linewidth=0.5
        )

    plt.xlabel('UMAP Dimension 1', fontsize=12)
    plt.ylabel('UMAP Dimension 2', fontsize=12)
    plt.title('Brain Signal Semantic Space (5 Color Words)', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('docs/semantic_space_umap.png', dpi=300, bbox_inches='tight')
    print("Saved: docs/semantic_space_umap.png")

    # クラスタ間距離の計算
    print("\n=== Cluster Centers and Distances ===")
    for label1, color1 in colors_dict.items():
        center1 = embedding[table['label'] == label1].mean(axis=0)
        for label2, color2 in colors_dict.items():
            if label1 < label2:
                center2 = embedding[table['label'] == label2].mean(axis=0)
                dist = np.linalg.norm(center1 - center2)
                print(f"{color1} <-> {color2}: {dist:.3f}")

if __name__ == "__main__":
    visualize_semantic_space()
```

### 実行方法

```bash
uv run python plot_figures/analyze_semantic_space.py
```

### 期待される結果パターン

**パターンA: 意味的グルーピングあり**
- `green` と `yellow` が近い（視覚的類似性）
- `violet` と `magenta` が近い（色相的類似性）
- → 脳は色の概念的カテゴリを形成している

**パターンB: 音韻的グルーピング**
- 音節数や音素が似ている色が近い
- → 脳波は言語的特徴を強く反映

**パターンC: ランダム分布**
- 5色がバラバラに分布
- → 個々のトライアルのノイズが大きく、意味空間は抽出できない

### 期待される示唆

- 脳の語彙・概念表現の構造を可視化
- 高次元脳波データの解釈可能性向上
- 新しい色単語を追加した時の「脳波空間での配置」を予測可能に

---

## 🚀 実装の優先順位

### まず始めるべき実験
**提案3: 意味空間マッピング**
- 理由: 新規スクリプト1つで完結、視覚的に面白い
- 所要時間: 1〜2時間（データダウンロード込み）
- 必要なもの: UMAP (`pip install umap-learn`)

### 次に取り組む実験
**提案1: 時間的重要性マップ**
- 理由: 既存のplot_contribution.pyを拡張するだけ
- 所要時間: 2〜3時間
- 必要なもの: Integrated Gradientsの結果（既存パイプラインで生成）

### 最も本格的な実験
**提案2: 3電極チャレンジ**
- 理由: モデル再学習が必要で計算コスト高
- 所要時間: 数時間〜1日（学習時間次第）
- 必要なもの: GPU推奨（M3 MacのMPSでも可）

---

## 📂 データ構造の理解

実験を始める前に、データの構造を理解しておきましょう。

### 2つのデータディレクトリ

データダウンロードと前処理を実行すると、2つのディレクトリが作成されます：

#### 1️⃣ `data/sub-1/ses-YYYYMMDD/` - 元データ（生データ）

**これは何？**
OpenNeuroからダウンロードした**BIDSフォーマットの元データ**

**主なファイル:**

| ファイル | 意味 |
|---------|------|
| `*.edf` | 連続した脳波記録（数分間の長い記録）<br>例: `sub-1_ses-20230511_task-minimallyovert_acq-calibration_run-01_eeg.edf` |
| `*_events.tsv` | いつ、何の単語を話したかのタイムスタンプ |
| `*_channels.tsv` | 139チャンネルの情報（名前、種類） |
| `electrodes.tsv` | 電極の3D位置（頭のどこに付けたか） |

**特徴:**
- BIDSフォーマット（脳科学の標準形式）
- 1つのEDFファイル = 数分間の連続記録
- まだトライアルごとに分割されていない

#### 2️⃣ `data/subject1/YYYYMMDD/` - 処理後データ

**これは何？**
`bids/extract_from_bids.py` で処理した後の**機械学習用データ**

**ディレクトリ構造:**

```
data/subject1/20230511/
├── eeg_margin_before_preproc/
│   ├── 20230511_backup_calibrated_1/  ← 学習用データ（キャリブレーション）
│   │   ├── 0.npy   ← トライアル0（1回目の発話）
│   │   ├── 1.npy   ← トライアル1（2回目の発話）
│   │   └── ... (合計100個)
│   ├── 20230511_backup_online_1/      ← テスト用データ1
│   └── 20230511_backup_online_2/      ← テスト用データ2
├── word_list_backup_calibrated_1.csv  ← ラベル（どの色か）
├── word_list_backup_online_1.csv
├── word_list_backup_online_2.csv
└── metadata.json                       ← セッション情報
```

**各ファイルの意味:**

| ファイル | 形状 | 内容 |
|---------|------|------|
| `0.npy` | `(139, 2880)` | 1回の発話（約11秒）の脳波データ |
| `word_list_*.csv` | 1列の数字 | 0=green, 1=magenta, 2=orange, 3=violet, 4=yellow |
| `metadata.json` | JSON | タスクやセッションの情報 |

**特徴:**
- **1ファイル = 1トライアル**（1回の発話）
- numpy形式で読み込みやすい
- **機械学習ですぐ使える形式**

### データの中身

1つの`.npy`ファイルには以下が含まれます：

```
形状: (139チャンネル, 2880サンプル)
     = (139個のセンサー, 約11.25秒間の記録)
```

**139チャンネルの内訳:**

| チャンネル | 数 | 内容 |
|-----------|---|------|
| 0-127 | 128 | 脳波センサー（EEG） |
| 128-129 | 2 | ディスプレイ信号 |
| 130-131 | 2 | マイク（音声） |
| 132-133 | 2 | 眼電図（EOG）目の動き |
| 134-135 | 2 | 筋電図（EMG）上唇 |
| 136-137 | 2 | 筋電図（EMG）下唇 |
| 138 | 1 | トリガー信号（いつ話したか） |

**時間サンプリング:**
- サンプリングレート: **256 Hz**（1秒間に256回測定）
- 総サンプル数: 2880
- 記録時間: 約11.25秒

**データ値:**
- 単位: ボルト（V）
- 実際の値: マイクロボルト（μV）単位の小さな電圧
- 例: EEGは通常 -200 〜 +200 μV程度

### データ処理の流れ

```
【ステップ1】ダウンロード
data/sub-1/ses-20230511/        (元データ: BIDSフォーマット)
    ↓
【ステップ2】トライアル切り出し
uv run python bids/extract_from_bids.py
    ↓
data/subject1/20230511/         (処理後: numpy配列)
    ↓
【ステップ3】前処理（これから実行）
uv run python plot_figures/make_preproc_files.py
    ↓
data/subject1/20230511/eeg_after_preproc/  (機械学習用データ)
```

**実験で使うのは？**
- **提案3（UMAP可視化）**: `data/subject1/20230511/eeg_margin_before_preproc/` のデータ
- **提案1, 2（モデル学習）**: 前処理後の `eeg_after_preproc/` のデータ

---

## 環境セットアップ

### 1. リポジトリのクローン

```bash
git clone https://github.com/arayabrain/uhd-gmail-public.git
cd uhd-gmail-public
```

### 2. 依存関係のインストール

```bash
# uvを使った環境構築（推奨）
brew install uv
uv sync

# または従来のpip
pip install -r requirements.txt
pip install umap-learn  # 提案3用
```

### 3. データダウンロード

```bash
# OpenNeuro CLIのインストール
brew install deno
deno install -Agf jsr:@openneuro/cli

# データセットダウンロード（sub-1のみ、約2GB）
openneuro download ds007591 data --include "sub-1/*"
```

### 4. 前処理実行

```bash
# BIDSファイルからnumpy配列に変換
uv run python bids/extract_from_bids.py
```

### 5. M3 Mac用の設定変更（重要）

`plot_figures/src/load_ephys.py` の20行目を以下に変更：

```python
# 変更前
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 変更後（M3 MacのGPU対応）
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
```

---

## 予想される成果

### 学術的価値
- 脳波ベースBCIの時間的・空間的最適化に関する新知見
- ウェアラブルBCIの実現可能性評価
- 脳の語彙表現に関する神経科学的示唆

### 実用的価値
- リアルタイムBCIの遅延削減
- 低コスト・高利便性BCIデバイスの設計指針
- ユーザー体験向上のための最適化戦略

---

## 参考文献

1. Sato et al. (2024). "Delineating neural contributions to electroencephalogram-based speech decoding." bioRxiv.
2. Inoue et al. (2026). "Large-scale training data enhances silent speech decoding with around-ear EEG." IOP Science.
3. Dataset: OpenNeuro ds007591 - https://openneuro.org/datasets/ds007591

---

**作成日**: 2026-04-03
**更新日**: 2026-04-03
