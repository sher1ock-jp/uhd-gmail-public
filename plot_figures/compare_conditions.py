"""
3つの発話条件（Overt, Minimally Overt, Covert）でUMAP可視化を実行し、
結果を比較する。
"""

from analyze_semantic_space import visualize_semantic_space

print("=" * 70)
print("🔬 3つの発話条件での脳波パターン比較")
print("=" * 70)
print()

# 条件1: Minimally Overt（小声）
print("\n" + "=" * 70)
print("📊 条件1: Minimally Overt（小声）")
print("=" * 70)
visualize_semantic_space(
    subject='subject1',
    date='20230511',
    session='backup_calibrated_1'
)

# 条件2: Overt（普通の声）
print("\n" + "=" * 70)
print("📊 条件2: Overt（普通の声）")
print("=" * 70)
visualize_semantic_space(
    subject='subject1',
    date='20230529',
    session='backup_calibrated_1'
)

# 条件3: Covert（無声）
print("\n" + "=" * 70)
print("📊 条件3: Covert（無声）")
print("=" * 70)
visualize_semantic_space(
    subject='subject1',
    date='20230529',
    session='backup_calibrated_2'
)

print("\n" + "=" * 70)
print("✅ 全ての条件での分析が完了しました！")
print("=" * 70)
print("\n📁 生成されたファイル:")
print("  - docs/semantic_space_umap_minimally_overt.png")
print("  - docs/semantic_space_umap_overt.png")
print("  - docs/semantic_space_umap_covert.png")
print("\n🔍 3つのグラフを比較して、条件間での違いを確認してください。")
