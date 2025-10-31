# Self-Organizing Map (SOM) Analysis Package

高速で安定したSOM（自己組織化マップ）の実装パッケージです。

## 特徴

- **高速で安定したSOM実装**: ベクトル化された演算により最適化
- **複数の特徴量重要度計算手法**: 5つの異なる手法で特徴量を評価
- **包括的な可視化機能**: コードプロット、マッピングプロット、重要度プロット
- **使いやすいAPI**: シンプルで直感的なインターフェース
- **パフォーマンスと信頼性の最適化**: 本番環境に対応

## インストール

```bash
pip install -r requirements.txt
```

## 必要なライブラリ

- numpy >= 1.20.0
- matplotlib >= 3.3.0
- scikit-learn >= 0.24.0

## 使い方

### 基本的な使用例

```python
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from som import SOM, FeatureImportance, SOMVisualizer

# データの読み込みと正規化
iris = load_iris()
X = StandardScaler().fit_transform(iris.data)
y = iris.target

# SOMの作成とトレーニング
som = SOM(grid=(10, 10), input_dim=4, random_state=42)
som.fit(X, n_iterations=1000)

# 予測
bmus = som.predict(X)

# 特徴量重要度の計算
fi = FeatureImportance(som)
importances = fi.calculate_all(X, y)
fi.print_rankings(importances, iris.feature_names)

# 可視化
viz = SOMVisualizer(som)
viz.plot_all(X, y, iris.feature_names, iris.target_names)
```

### サンプルスクリプトの実行

```bash
python example_iris.py
```

## パッケージ構成

```
SOM/
├── som/
│   ├── __init__.py          # パッケージ初期化
│   ├── som_core.py          # SOMコアクラス
│   ├── feature_importance.py # 特徴量重要度計算
│   ├── visualization.py      # 可視化機能
│   └── utils.py             # ユーティリティ関数
├── example_iris.py          # サンプルスクリプト
├── requirements.txt         # 依存ライブラリ
└── README.md               # このファイル
```

## 主要クラス

### SOM

自己組織化マップのコア実装

**主なパラメータ:**
- `grid`: SOMグリッドの次元 (rows, cols)
- `input_dim`: 入力データの次元
- `topology`: グリッドトポロジー ('hexagonal' または 'rectangular')
- `neighborhood`: 近傍関数 ('gaussian' または 'bubble')
- `learning_rate`: 初期学習率
- `sigma`: 初期近傍半径
- `random_state`: 再現性のための乱数シード

**主なメソッド:**
- `fit(X, n_iterations)`: SOMのトレーニング
- `predict(X)`: 各サンプルのBMU（最適マッチユニット）を返す
- `quantization_error(X)`: 量子化誤差を計算
- `topographic_error(X)`: トポロジー誤差を計算

### FeatureImportance

特徴量重要度を複数の手法で計算

**計算手法:**
- `variance`: SOMノード間の分散に基づく
- `range`: ノード間の範囲（最大-最小）に基づく
- `gradient`: 空間的勾配に基づく
- `class_separation`: クラス分離能力に基づく（ラベル必要）
- `quantization`: 量子化誤差への寄与に基づく

**主なメソッド:**
- `calculate_all(data, labels)`: すべての重要度指標を計算
- `print_rankings(importances, feature_names)`: ランキングを表示

### SOMVisualizer

包括的な可視化機能

**可視化タイプ:**
- `plot_codes`: ノード間の特徴量分布を表示
- `plot_mapping`: サンプルのマッピング分布を表示
- `plot_importance`: 特徴量重要度の比較を表示
- `plot_all`: すべての可視化を一度に生成

## パラメータチューニング

### グリッドサイズ

- 小さなデータセット（100-1000サンプル）: 10x10 または 15x15
- 中規模データセット（1000-10000サンプル）: 20x20 または 30x30
- 大規模データセット（10000+サンプル）: 50x50 以上

### トレーニング反復回数

- 最小: 100回（高速テスト用）
- 推奨: 1000回（ほとんどのケース）
- 高精度: 5000-10000回（大規模または複雑なデータ）

### トポロジー

- **hexagonal**（六角形）: より自然な近傍関係、推奨
- **rectangular**（矩形）: シンプルな格子構造

### 近傍関数

- **gaussian**（ガウス）: 滑らかな学習、推奨
- **bubble**（バブル）: シャープな境界

## 出力例

トレーニングの進捗:
```
Training SOM with 10x10 grid (hexagonal topology)...
Iteration    0/1000 - QE: 1.2345, TE: 0.1234
Iteration  100/1000 - QE: 0.8765, TE: 0.0876
...
```

特徴量重要度ランキング:
```
FEATURE IMPORTANCE RANKINGS
================================================================================

VARIANCE:
  1. Sepal Length                  - Score: 0.2876
  2. Sepal Width                   - Score: 0.2543
  ...
```

## 可視化出力

実行後、`./outputs/`ディレクトリに以下の画像が生成されます:

- `codes_plot.png`: 特徴量分布のコードプロット
- `mapping_plot.png`: サンプルマッピングプロット
- `variable_importance.png`: 特徴量重要度の比較

## ライセンス

このパッケージはオープンソースです。

## 作者

Claude

## バージョン

1.0.0
