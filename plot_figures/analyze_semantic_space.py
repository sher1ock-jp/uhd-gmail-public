"""
脳波データの意味空間可視化

UMAPを使って128ch×2880samplesの高次元データを2次元に圧縮し、
5つの色単語が脳波空間でどう配置されているかを可視化する。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import umap
from pathlib import Path
from natsort import natsorted

matplotlib.use('Agg')  # バックエンド設定

# 色の定義
COLORS_DICT = {
    0: 'green',
    1: 'magenta',
    2: 'orange',
    3: 'violet',
    4: 'yellow'
}


def load_trial_data(subject="subject1", date="20230511", session="backup_calibrated_1"):
    """
    トライアルデータを読み込む

    Args:
        subject: 被験者ID
        date: 実験日
        session: セッション名

    Returns:
        eegs: (n_trials, 139, 2880) の配列
        labels: (n_trials,) のラベル配列
    """
    data_root = Path("data")

    # numpy配列のパスを取得
    npy_dir = data_root / subject / date / "eeg_margin_before_preproc" / f"{date}_{session}"
    npy_paths = natsorted(npy_dir.glob("*.npy"))

    # ラベル読み込み
    label_path = data_root / subject / date / f"word_list_{session}.csv"
    labels = pd.read_csv(label_path, header=None).values.flatten()

    # データ読み込み
    print(f"📁 Loading data from: {npy_dir}")
    print(f"   Found {len(npy_paths)} trials")

    eegs = np.stack([np.load(str(path)) for path in npy_paths])

    print(f"✅ Loaded data shape: {eegs.shape}")
    print(f"   Labels shape: {labels.shape}")

    return eegs, labels


def visualize_semantic_space(subject="subject1", date="20230511", session="backup_calibrated_1"):
    """
    脳波の意味空間を可視化

    Args:
        subject: 被験者ID
        date: 実験日
        session: セッション名
    """
    print("=" * 60)
    print("🧠 脳波データの意味空間可視化")
    print("=" * 60)

    # データ読み込み
    eegs, labels = load_trial_data(subject, date, session)

    # EEGチャンネルのみ抽出（最初の128チャンネル）
    eeg_only = eegs[:, :128, :]  # (n_trials, 128, 2880)

    # 2次元に平坦化: (n_trials, 128*2880)
    print("\n📊 Flattening data...")
    eegs_flat = eeg_only.reshape(len(eeg_only), -1)
    print(f"   Flattened shape: {eegs_flat.shape}")
    print(f"   ({eegs_flat.shape[0]} trials × {eegs_flat.shape[1]} features)")

    # UMAP次元削減
    print("\n🔄 Running UMAP dimensionality reduction...")
    print("   (This may take 1-2 minutes...)")

    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        metric='euclidean',
        random_state=42,
        verbose=True
    )
    embedding = reducer.fit_transform(eegs_flat)

    print(f"✅ UMAP completed! Embedding shape: {embedding.shape}")

    # 可視化
    print("\n🎨 Creating visualization...")

    fig, ax = plt.subplots(figsize=(12, 10))

    for label, color_name in COLORS_DICT.items():
        idx = labels == label
        n_samples = idx.sum()

        ax.scatter(
            embedding[idx, 0],
            embedding[idx, 1],
            c=color_name,
            label=f"{color_name} (n={n_samples})",
            alpha=0.6,
            s=50,
            edgecolors='black',
            linewidth=0.5
        )

    # セッション名から条件を判定（タイトル用）
    if 'calibrated_1' in session:
        if date == '20230511':
            condition_label = 'Minimally Overt (小声)'
        else:
            condition_label = 'Overt (普通の声)'
    elif 'calibrated_2' in session:
        condition_label = 'Covert (無声)'
    else:
        condition_label = 'Unknown'

    ax.set_xlabel('UMAP Dimension 1', fontsize=12)
    ax.set_ylabel('UMAP Dimension 2', fontsize=12)
    ax.set_title(f'Brain Signal Semantic Space - {condition_label}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(alpha=0.3)

    plt.tight_layout()

    # 保存（ファイル名に条件を含める）
    # セッション名から条件を判定
    if 'calibrated_1' in session:
        if date == '20230511':
            condition = 'minimally_overt'
        else:
            condition = 'overt'
    elif 'calibrated_2' in session:
        condition = 'covert'
    else:
        condition = 'unknown'

    output_path = Path(f'docs/semantic_space_umap_{condition}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")

    # クラスタ間距離の計算
    print("\n" + "=" * 60)
    print("📏 Cluster Centers and Distances")
    print("=" * 60)

    centers = {}
    for label, color_name in COLORS_DICT.items():
        center = embedding[labels == label].mean(axis=0)
        centers[color_name] = center
        print(f"{color_name:8s}: center at ({center[0]:7.3f}, {center[1]:7.3f})")

    print("\n距離マトリックス:")
    print("-" * 60)

    color_names = list(COLORS_DICT.values())
    for i, color1 in enumerate(color_names):
        for j, color2 in enumerate(color_names):
            if i < j:
                dist = np.linalg.norm(centers[color1] - centers[color2])
                print(f"{color1:8s} <-> {color2:8s}: {dist:7.3f}")

    print("\n" + "=" * 60)
    print("✅ 完了！")
    print("=" * 60)
    print(f"\n結果: {output_path}")
    print("\n【解釈のヒント】")
    print("- クラスタが明確に分離 → 色ごとに脳波パターンが異なる")
    print("- 特定の色が近い → 脳の処理が似ている可能性")
    print("- ランダムに散らばる → ノイズが大きい、またはより高次の特徴が必要")


if __name__ == "__main__":
    # デフォルトパラメータで実行
    visualize_semantic_space(
        subject="subject1",
        date="20230511",
        session="backup_calibrated_1"
    )
