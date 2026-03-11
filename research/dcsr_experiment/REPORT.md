# DCSR (Dynamic Critical Spectral Regularization) 実験レポート

---

## 1. 研究目的と背景

### 1.1 論文の理論

本実験は、Tatsukawa & Teramae (2025) による論文 "The cortical critical power law balances energy and information in an optimal fashion" (PNAS, Vol. 122, No. 21, e2418218122) に基づく。

この論文の中核的主張は、大脳皮質のニューロン集団の共分散行列の固有値スペクトルが **べき乗則** (power law) に従うというものである。具体的には、固有値を大きい順に並べたとき、n番目の固有値は以下のように振る舞う:

$$\lambda_n \propto n^{-\alpha}$$

ここで、臨界指数 (critical exponent) `alpha_c` は内在的次元数 D と以下の関係にある:

$$\alpha_c = 1 + \frac{2}{D}$$

D は表現の **内在的次元数** (intrinsic dimensionality) であり、TwoNN推定器 (Facco et al. 2017) によって推定される。

この臨界指数 `alpha_c` は、以下の意味で最適なバランスを実現する:
- **`alpha > alpha_c` の場合**: Fisher情報量が単調に減少する (underfitting spectral structure)。スペクトルが急峻すぎて情報が失われる。
- **`alpha < alpha_c` の場合**: Fisher情報量は一定値を保つが微分不可能 (nondifferentiable) となる。スペクトルが緩やかすぎてエネルギー効率が悪い。
- **`alpha = alpha_c` のとき**: エネルギー消費とFisher情報量の最適なトレードオフ点となる。

この理論は Stringer et al. (2019) による視覚野ニューロンの実測データとも整合しており、生物学的皮質ニューロンがこの臨界スペクトルを示すことが確認されている。

### 1.2 DCSR の着想

DCSR (Dynamic Critical Spectral Regularization) は、上記の理論を深層学習の正則化に応用する新しいアプローチである。

**基本アイデア**: ニューラルネットワークの隠れ層表現の共分散固有値スペクトルを、理論的に最適な臨界べき乗則スペクトルに近づける正則化損失を課す。

既存の表現正則化手法との主な違い:
- **DeCov** (Cogswell et al. 2015): 共分散行列の非対角成分を単純にゼロに近づける。特定のスペクトル構造は狙わない。
- **VICReg** (Bardes et al. 2022): 分散・不変性・共分散の3つの項で正則化する。やはり特定のスペクトル構造を指定しない。
- **DCSR**: 情報理論的に最適な特定のべき乗則構造をターゲットとする。理論的に根拠のあるスペクトル形状を明示的に強制する。

### 1.3 本実験の目的

本実験の目的は以下の3点である:

1. **PoC (Proof of Concept)**: DCSR が ViT + CIFAR-100 の設定で有効に機能するかを実証する
2. **既存正則化手法との比較**: DeCov, CovReg, Label Smoothing, DropPath, Spectral Norm, Mixup, CutMix, Weight Decay との体系的な比較を行う
3. **最適ハイパーパラメータの探索**: gamma, top_k, warmup epochs のアブレーション研究を実施する

---

## 2. アルゴリズム詳細

### 2.1 DCSRLoss の完全仕様

`DCSRLoss` モジュール (`src/dcsr_loss.py`, 201行) は以下の4ステップで構成される。

#### Step 1: TwoNN 内在的次元推定

入力: `H` (形状 `(B, N)`) -- バッチサイズ B, 特徴次元 N の隠れ層表現

```python
# ペアワイズ L2 距離の計算
dists = torch.cdist(H, H)                 # (B, B)
dists.fill_diagonal_(float("inf"))         # 自己距離を除外
sorted_dists, _ = dists.sort(dim=1)
r1 = sorted_dists[:, 0]                   # 最近傍距離
r2 = sorted_dists[:, 1]                   # 第2近傍距離

# MLE による内在的次元推定
mu = r2 / (r1 + eps)
D_batch = 1.0 / torch.log(mu).mean()
D_batch = D_batch.detach().clamp(min=1.0, max=float(N))
```

EMA によるスムージング:
```python
D_ema = beta * D_ema + (1 - beta) * D_batch   # beta = 0.99
```

**重要**: `D_batch` は計算グラフから切り離される (`detach`)。次元推定は勾配を伝播させず、純粋にモニタリングとターゲット計算に使用される。

#### Step 2: 臨界指数の計算

```python
alpha_c = 1.0 + 2.0 / D_ema.detach()
```

`alpha_c` も勾配が流れない定数として扱われる。

#### Step 3: 共分散行列の固有値分解

```python
# 特徴の中心化
H_bar = H - H.mean(dim=0, keepdim=True)

# 標本共分散行列
Sigma = (1.0 / (B - 1)) * H_bar.T @ H_bar        # (N, N)
Sigma = Sigma + 1e-5 * torch.eye(N)                # 数値安定化

# 固有値分解 (MPS デバイスの場合は CPU にフォールバック)
if Sigma.device.type == "mps":
    eigenvalues, _ = torch.linalg.eigh(Sigma.cpu())
    eigenvalues = eigenvalues.to(device)
else:
    eigenvalues, _ = torch.linalg.eigh(Sigma)

# 降順にソートし、最小値をクランプ
eigenvalues = eigenvalues.flip(0)
eigenvalues = torch.clamp(eigenvalues, min=1e-8)
```

#### Step 4: スペクトル正則化損失

```python
K = min(N, top_k)                              # デフォルト top_k = 128
top_eigs = eigenvalues[:K]
n = torch.arange(1, K + 1, device=device, dtype=dtype)

# ターゲットスペクトル: log(lambda_n) = log(lambda_1) - alpha_c * log(n)
log_eigs = torch.log(top_eigs)
log_lambda1 = log_eigs[0]
target = log_lambda1 - alpha_c * torch.log(n)

# MSE 損失
L_spectral = ((log_eigs - target) ** 2).mean()
loss = gamma * L_spectral
```

返り値は辞書形式:
```python
{
    "loss": loss,                    # gamma * L_spectral (勾配あり)
    "d_batch": d_batch,              # バッチ次元推定値
    "d_ema": d_ema.detach().clone(), # EMA スムージング済み次元
    "alpha_c": alpha_c,              # 臨界指数
    "l_spectral": l_spectral,        # 生のスペクトル損失
    "eigenvalues": top_eigs,         # Top-K 固有値 (ログ用)
}
```

エッジケース処理:
- `B < 3`: 共分散行列が有意義でないため、zero loss を返す
- 全ゼロ入力: zero loss を返す

### 2.2 比較手法の仕様

#### DeCov (Cogswell et al. 2015)

`src/decov_loss.py` (74行) に実装。共分散行列の非対角成分の Frobenius ノルムを正則化する。

```python
cov = (1/(B-1)) * H_bar.T @ H_bar
off_diag = cov * (1 - I)
L_decov = 0.5 * ||off_diag||_F^2 / N
loss = gamma * L_decov
```

#### CovReg -- VICReg 共分散項 (Bardes et al. 2022)

`src/covreg_loss.py` (72行) に実装。VICReg の共分散正則化項のみを抽出。

```python
cov = (1/(B-1)) * H_bar.T @ H_bar
off_diag = cov * (1 - I)
L_covreg = (1/N) * sum(off_diag^2)
loss = gamma * L_covreg
```

DeCov との違いは正規化係数 (`0.5/N` vs `1/N`) と二乗和の扱いのみ。

#### Label Smoothing

PyTorch の `F.cross_entropy` に組み込みの `label_smoothing` パラメータを使用。ワンホットラベルを `(1-epsilon) * one_hot + epsilon / num_classes` でスムージングする。

#### DropPath (Stochastic Depth)

timm の `vit_tiny_patch16_224` モデル生成時に `drop_path_rate` パラメータで指定。各 Transformer ブロックでランダムにスキップ接続のみを適用する。

#### Spectral Norm (Miyato et al. 2018)

`src/spectral_norm.py` (37行) に実装。全ての `nn.Linear` 層にスペクトル正規化を適用し、重み行列のスペクトルノルムを1に制約する。分類ヘッド (`model.head`) はスキップ可能。

```python
for name, module in model.named_modules():
    if isinstance(module, nn.Linear) and name != "head":
        torch.nn.utils.spectral_norm(module)
```

#### Mixup (Zhang et al. 2018)

`src/data_aug.py` に実装。バッチ内のサンプル対を線形補間する。

```python
lam = Beta(alpha, alpha).sample()
mixed = lam * images + (1 - lam) * images[perm]
loss = lam * CE(logits, labels_a) + (1 - lam) * CE(logits, labels_b)
```

#### CutMix (Yun et al. 2019)

`src/data_aug.py` に実装。矩形領域を切り取って別のサンプルから貼り付ける。

```python
lam = Beta(alpha, alpha).sample()
cut_ratio = sqrt(1 - lam)
# ランダムな矩形領域を決定し、ペアのサンプルから領域をコピー
# lam は実際の面積比に再調整
```

#### Weight Decay

AdamW オプティマイザの `weight_decay` パラメータで制御。デフォルトは `1e-4`。

---

## 3. 実験設定

### 3.1 共通設定

| パラメータ | 値 |
|---|---|
| モデル | ViT-tiny (`vit_tiny_patch16_224`, timm) |
| データセット | CIFAR-100 (224x224 にリサイズ) |
| 訓練変換 | Resize(224) -> RandomCrop(224, pad=4) -> RandomHFlip -> Normalize |
| 検証変換 | Resize(224) -> Normalize |
| CIFAR-100 平均 | (0.5071, 0.4867, 0.4408) |
| CIFAR-100 標準偏差 | (0.2675, 0.2565, 0.2761) |
| オプティマイザ | AdamW (lr=1e-3, weight_decay=1e-4) |
| スケジューラ | CosineAnnealingLR (T_max=epochs) |
| バッチサイズ | 128 |
| ランダムシード | 42 |
| デバイス | MPS (Apple Silicon) |

### 3.2 Feature Hook

最終 Transformer ブロック (`model.blocks[-1]`) にフォワードフックを登録し、CLS トークンの隠れ表現を抽出する。

```python
def hook_fn(_module, _input, output):
    # output shape: (B, seq_len, dim)
    features["hidden"] = output[:, 0, :]  # CLS token -> (B, 192)
```

ViT-tiny の場合、`embed_dim = 192` であるため、隠れ表現の形状は `(B, 192)` となる。

### 3.3 比較条件 (13 configurations)

ベースライン比較実験では以下の13条件を使用した:

| # | Config 名 | 手法 | 主要パラメータ |
|---|---|---|---|
| 1 | `baseline_ce` | CrossEntropy のみ | wd=1e-4 |
| 2 | `label_smooth_0.1` | Label Smoothing | epsilon=0.1 |
| 3 | `droppath_0.1` | DropPath | rate=0.1 |
| 4 | `spectral_norm` | Spectral Normalization | skip_head=True |
| 5 | `wd_0.01` | Weight Decay (強) | wd=0.01 |
| 6 | `wd_0.05` | Weight Decay (最強) | wd=0.05 |
| 7 | `decov_0.05` | DeCov | gamma=0.05 |
| 8 | `covreg_0.04` | CovReg (VICReg) | gamma=0.04 |
| 9 | `mixup_0.2` | Mixup | alpha=0.2 |
| 10 | `cutmix_1.0` | CutMix | alpha=1.0 |
| 11 | `dcsr_0.05` | DCSR | gamma=0.05, top_k=128 |
| 12 | `dcsr_ls` | DCSR + Label Smoothing | gamma=0.05, epsilon=0.1 |
| 13 | `dcsr_droppath` | DCSR + DropPath | gamma=0.05, rate=0.1 |

---

## 4. 実験結果

### 4.1 アブレーション研究 (各2エポック, 9条件)

DCSR のハイパーパラメータ (gamma, top_k, warmup) の最適値を探索するために、簡易アブレーション研究を実施した。各条件2エポックずつ訓練し、最良の検証精度を記録した。

| Config | gamma | top_k | warmup | Best Val Acc (%) | Val Loss |
|---|---|---|---|---|---|
| `gamma_0.05` | 0.05 | 128 | 0 | **21.88** | 3.2131 |
| `gamma_0.01` | 0.01 | 128 | 0 | 21.68 | 3.2462 |
| `gamma_0.05_warmup3` | 0.05 | 128 | 3 | 21.29 | 3.2520 |
| `gamma_0.005` | 0.005 | 128 | 0 | 21.26 | 3.2296 |
| `gamma_0.01_topk64` | 0.01 | 64 | 0 | 21.07 | 3.2517 |
| `gamma_0.01_warmup3` | 0.01 | 128 | 3 | 20.82 | 3.2922 |
| `gamma_0.01_topk32` | 0.01 | 32 | 0 | 20.51 | 3.2747 |
| `gamma_0.001` | 0.001 | 128 | 0 | 20.19 | 3.2890 |
| `baseline` (no DCSR) | - | - | - | 17.80 | 3.4082 |

**アブレーションの知見**:

1. **gamma**: gamma を増やすほど精度が向上する傾向。`gamma=0.05` が最良 (21.88%)。ベースライン (17.80%) に対して +4.08% の改善。
2. **top_k**: `top_k=128` (全固有値) が最良。`top_k=32` や `top_k=64` に減らすと精度がわずかに低下。
3. **warmup**: warmup を適用すると、同じ gamma でも精度がやや低下。短期訓練 (2エポック) では warmup の恩恵が十分に発揮されない可能性がある。
4. **最適設定**: `gamma=0.05, top_k=128, warmup=0` を以降の比較実験で採用。

### 4.2 ベースライン比較 (各10エポック)

アブレーションで特定した最適 DCSR 設定 (`gamma=0.05`) を用い、各種正則化手法と10エポックで比較した。

#### エポック別 検証精度 (%) の推移

以下に主要条件のエポック別推移を示す。

**baseline_ce** (CrossEntropy のみ):
```
Epoch:  1     2     3     4     5     6     7     8     9    10
Acc:  12.5  15.9  20.3  21.3  26.2  28.6  33.2  34.6  36.9  37.7
```

**label_smooth_0.1**:
```
Epoch:  1     2     3     4     5     6     7     8     9    10
Acc:  13.1  17.1  21.1  23.7  28.2  30.0  36.2  36.9  39.1  40.9
```

**decov_0.05**:
```
Epoch:  1     2     3     4     5     6     7     8     9    10
Acc:  15.6  23.2  28.9  33.5  36.9  41.4  45.7  48.3  49.6  51.1
```

**dcsr_0.05**:
```
Epoch:  1     2     3     4     5     6     7     8     9    10
Acc:  15.8  20.8  23.4  28.0  31.8  35.2  38.9  41.7  43.5  44.9
```

#### 最終結果サマリー (Best Val Acc 降順)

| 順位 | Config | 手法 | Best Val Acc (%) | 備考 |
|---|---|---|---|---|
| 1 | `decov_0.05` | DeCov | **51.1** | 最良 |
| 2 | `covreg_0.04` | CovReg (VICReg) | **50.59** | DeCov に匹敵 |
| 3 | `dcsr_droppath` | DCSR + DropPath | **46.88** | DCSR 組合せ最良 |
| 4 | `dcsr_ls` | DCSR + Label Smoothing | 45.52 | |
| 5 | `dcsr_0.05` | DCSR 単体 | 44.9 | baseline +7.2% |
| 6 | `label_smooth_0.1` | Label Smoothing | 40.9 | baseline +3.2% |
| 7 | `droppath_0.1` | DropPath | 40.14 | baseline +2.4% |
| 8 | `baseline_ce` | ベースライン | 37.7 | 基準 |
| 9 | `mixup_0.2` | Mixup | 37.03 | 効果なし |
| 10 | `spectral_norm` | Spectral Norm | 35.64 | (7エポック時点) |

注: `wd_0.01`, `wd_0.05`, `cutmix_1.0` は実行未完了。`spectral_norm` は7エポック時点の値。

### 4.3 主要な発見

1. **DeCov/CovReg が最高性能**: DeCov (51.1%) と CovReg (50.59%) がDCSR (44.9%) を大きく上回った。両手法とも共分散行列の非対角成分を直接ゼロに近づける手法であり、10エポックの短期訓練では最も効果的な表現正則化であった。

2. **DCSR はベースラインを大幅に改善**: DCSR 単体 (44.9%) はベースライン (37.7%) に対して **+7.2%** の改善を達成。正則化としての有効性は確認された。

3. **DCSR + DropPath が DCSR 組合せ最良**: DCSR + DropPath (46.88%) は DCSR 単体 (44.9%) に対して +2.0% の追加改善を達成。DropPath のブロックレベル正則化と DCSR のスペクトル正則化が補完的に機能する。

4. **DCSR + Label Smoothing も改善**: DCSR + LS (45.52%) も DCSR 単体に対して +0.6% の改善を示した。

5. **Mixup は効果なし**: Mixup (37.03%) はベースライン (37.7%) をわずかに下回った。ViT-tiny + CIFAR-100 の設定ではMixupの恩恵が小さい可能性がある。

6. **Label Smoothing 単体で +3.2%**: Label Smoothing (40.9%) はシンプルながら安定した改善を示した。

7. **DropPath 単体で +2.4%**: DropPath (40.14%) も一定の改善効果があった。

### 4.4 考察

#### DeCov/CovReg が DCSR を上回った理由

DeCov/CovReg が DCSR を上回った主な要因として、以下が考えられる:

1. **損失スケールの違い**: DeCov の `gamma=0.05` と DCSR の `gamma=0.05` は、同じ数値でも損失の実効的なスケールが大きく異なる。DeCov は共分散の非対角成分の二乗和を直接ペナルティとするため、勾配の大きさが DCSR とは異なる。DCSR のスペクトル損失 (log空間でのMSE) は相対的に小さな勾配しか生まない可能性があり、同じ gamma でも正則化強度が弱くなりうる。

2. **ターゲットの直接性**: DeCov は「特徴間の相関をゼロにする」という直接的なターゲットを持つ。一方、DCSR は「固有値スペクトルをべき乗則に従わせる」という間接的なターゲットであり、相関除去は副次効果としてのみ実現される。短期訓練では直接的な手法が有利な可能性がある。

3. **gamma のさらなる調整余地**: アブレーションでは `gamma=0.05` が最良であったが、`gamma=0.1` や `gamma=0.2` といったより大きな値を試す余地がある。損失スケールの正規化を行い、DeCov と公平な比較をすべきである。

#### DCSR の理論的優位性

DCSR の理論的根拠 (情報理論的最適性) は、以下の条件で発揮される可能性がある:

- **長期訓練** (30-100エポック): べき乗則構造が安定的に形成されるには時間がかかる可能性
- **大規模モデル** (ViT-small, ViT-base): 高次元表現空間ではスペクトル構造の効果がより顕著になりうる
- **汎化性能**: DCSR はスペクトルの形状を理論的最適点に導くため、過学習が問題となる長期訓練やデータが少ない場合に有利となりうる

#### 計算コスト

- **DeCov**: 共分散行列の計算のみ。O(BN^2) で固有値分解は不要。
- **CovReg**: DeCov と同等のコスト。
- **DCSR**: 共分散行列の計算 O(BN^2) に加えて固有値分解 O(N^3) とペアワイズ距離計算 O(B^2 N) が必要。特にMPSデバイスでは `torch.linalg.eigh` が未対応のためCPUフォールバックが必要で、追加のデバイス間データ転送コストが発生する。

---

## 5. 再現手順

### 5.1 環境構築

```bash
pip install torch>=2.0.0 torchvision>=0.15.0 timm>=0.9.0 tensorboard matplotlib numpy tqdm
```

`requirements.txt` の内容:
```
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
wandb
tensorboard
matplotlib
numpy
tqdm
```

注: `wandb` は任意。TensorBoard ログは標準で出力される。

### 5.2 ファイル構成

```
dcsr_experiment/
├── REPORT.md                  # 本レポート
├── CURRENT_TASK.md            # タスク定義
├── requirements.txt           # 依存パッケージ
├── src/
│   ├── __init__.py            # パッケージ初期化 (13行)
│   ├── dcsr_loss.py           # DCSRLoss モジュール (201行)
│   ├── decov_loss.py          # DeCovLoss モジュール (74行)
│   ├── covreg_loss.py         # CovRegLoss モジュール (72行)
│   ├── spectral_norm.py       # apply_spectral_norm ユーティリティ (37行)
│   └── data_aug.py            # mixup_data, cutmix_data (96行)
├── tests/
│   ├── __init__.py
│   ├── test_dcsr_dry_run.py   # DCSR 単体テスト (10テスト)
│   └── test_baseline_losses.py # ベースライン手法テスト (19テスト)
├── train.py                   # メイン訓練スクリプト (~567行)
├── run_ablation.py            # アブレーション実行スクリプト (~195行)
├── run_baselines.py           # ベースライン比較実行スクリプト (~260行)
├── data/
│   └── cifar-100-python/      # CIFAR-100 データ (自動ダウンロード)
└── outputs/
    ├── ablation_quick/        # アブレーション結果
    │   ├── ablation_results.json
    │   └── <config_name>/     # 各条件のモデル・ログ
    ├── baselines/             # ベースライン比較結果
    │   └── <config_name>/
    ├── longer_baseline/       # 10エポック ベースライン
    └── longer_dcsr_best/      # 10エポック DCSR (最適設定)
```

### 5.3 実行コマンド

#### テストの実行

```bash
cd dcsr_experiment
python3 -m pytest tests/ -v -p no:dash
```

全29テスト (DCSR 10テスト + ベースライン 19テスト) がパスすることを確認する。

#### 単一訓練実行の例

```bash
# ベースライン (CrossEntropy のみ)
python3 train.py --epochs 10 --output_dir ./outputs/baseline

# DCSR (最適設定)
python3 train.py --use_dcsr --dcsr_gamma 0.05 --epochs 10 --output_dir ./outputs/dcsr

# DeCov
python3 train.py --use_decov --decov_gamma 0.05 --epochs 10 --output_dir ./outputs/decov

# CovReg
python3 train.py --use_covreg --covreg_gamma 0.04 --epochs 10 --output_dir ./outputs/covreg

# Label Smoothing
python3 train.py --use_label_smoothing --label_smoothing 0.1 --epochs 10 --output_dir ./outputs/ls

# DropPath
python3 train.py --drop_path_rate 0.1 --epochs 10 --output_dir ./outputs/droppath

# Spectral Norm
python3 train.py --use_spectral_norm --epochs 10 --output_dir ./outputs/specnorm

# Mixup
python3 train.py --use_mixup --mixup_alpha 0.2 --epochs 10 --output_dir ./outputs/mixup

# CutMix
python3 train.py --use_cutmix --cutmix_alpha 1.0 --epochs 10 --output_dir ./outputs/cutmix

# Weight Decay (強)
python3 train.py --weight_decay 0.01 --epochs 10 --output_dir ./outputs/wd_0.01

# DCSR + Label Smoothing
python3 train.py --use_dcsr --dcsr_gamma 0.05 --use_label_smoothing --label_smoothing 0.1 \
    --epochs 10 --output_dir ./outputs/dcsr_ls

# DCSR + DropPath
python3 train.py --use_dcsr --dcsr_gamma 0.05 --drop_path_rate 0.1 \
    --epochs 10 --output_dir ./outputs/dcsr_droppath
```

#### バッチ実行

```bash
# アブレーション (2エポック, 9条件)
python3 run_ablation.py --quick

# ベースライン比較 (10エポック, 13条件)
python3 run_baselines.py --epochs 10

# 短縮版ベースライン比較 (2エポック)
python3 run_baselines.py --quick

# 途中から再開 (完了済みの条件をスキップ)
python3 run_baselines.py --epochs 10 --skip baseline_ce,decov_0.05
```

#### TensorBoard でのモニタリング

```bash
tensorboard --logdir ./outputs/baselines
```

ログに記録される指標:
- `train/loss`, `train/accuracy`: 訓練損失と精度
- `val/loss`, `val/accuracy`: 検証損失と精度
- `lr`: 学習率
- `dcsr/d_batch`, `dcsr/d_ema`: TwoNN 次元推定値
- `dcsr/alpha_c`: 臨界指数
- `dcsr/l_spectral`: スペクトル損失 (生の値)
- `dcsr/effective_gamma`: warmup 適用後の実効 gamma
- `decov/l_decov`: DeCov 損失値
- `covreg/l_covreg`: CovReg 損失値

### 5.4 MPS (Apple Silicon) の注意点

1. **`torch.linalg.eigh` のMPS未対応**: `eigh` (実対称行列の固有値分解) はMPSバックエンドでサポートされていない。`dcsr_loss.py` では自動的にCPUにフォールバックして計算し、結果をMPSデバイスに戻す実装が含まれている。

2. **`pin_memory=True` はCUDAのみ**: DataLoader の `pin_memory` はCUDA環境でのみ効果があるため、MPS環境では自動的にFalseとなるよう実装されている。

3. **訓練時間の目安**: MPS (Apple Silicon, M2 Ultra 相当) で ViT-tiny + CIFAR-100 (batch_size=128) の場合、1エポックあたり約5.5分。10エポックで約55分。13条件全体では約12時間を要する。

### 5.5 出力ファイル

各訓練実行で以下のファイルが生成される:

- `best_model.pt`: 検証精度が最良のエポックのモデル重み
- `final_model.pt`: 最終エポックのモデル重み
- `tensorboard/events.out.tfevents.*`: TensorBoard イベントログ
- `spectrum_epoch_NNN.png`: (DCSR のみ) 固有値スペクトルの log-log プロット

---

## 6. 今後の課題

### 6.1 DCSR のハイパーパラメータ最適化

DCSR の `gamma` パラメータについて、DeCov/CovReg と公平な比較を行うために、損失スケールの正規化が必要である。具体的には:

- DCSR の `L_spectral` と DeCov の `L_decov` の典型的な値域を揃える正規化
- `gamma=0.1, 0.2, 0.5` といった、より大きな gamma 値の探索
- 損失値ベースの adaptive gamma スケジューリング

### 6.2 長期訓練での比較

本実験は10エポックという短期間の訓練であった。DCSR の理論的優位性 (情報理論的最適スペクトル) が発揮されるには、より長い訓練が必要な可能性がある:

- 30エポック、50エポック、100エポックでの比較
- 過学習が発生し始めるタイミングでの各手法の挙動比較
- 学習曲線のプラトー後の汎化性能の比較

### 6.3 大規模モデルでの検証

ViT-tiny (embed_dim=192) は小規模なモデルであり、スペクトル構造の効果が限定的な可能性がある:

- ViT-small (embed_dim=384): 次元数が増えることでスペクトル損失の効果が増大しうる
- ViT-base (embed_dim=768): 大規模モデルでの有効性検証
- DeiT, Swin Transformer など他のアーキテクチャでの検証

### 6.4 手法の組み合わせ

- **DCSR + DeCov**: DCSR でべき乗則構造を強制しつつ、DeCov で追加の脱相関を行う。理論的には両方向からの正則化が相乗効果を生む可能性がある。
- **DCSR + CutMix**: データ拡張との組み合わせ効果の検証。
- **DCSR + Weight Decay (強)**: L2 正則化との相互作用の調査。

### 6.5 LLM (言語モデル) への適用

DCSR の理論的基盤は入力データのモダリティに依存しない。言語モデルの Transformer ブロックの隠れ表現に対しても適用可能であり、以下の検証が有望である:

- GPT-2/NanoGPT の隠れ層に対する DCSR 適用
- 事前学習時の正則化としての効果
- ファインチューニング時の正則化としての効果

### 6.6 スケーラビリティの検証

- マルチGPU環境 (H100) での訓練時間とメモリ使用量の評価
- 大バッチサイズでの TwoNN 推定の安定性
- 固有値分解の計算コストの最適化 (ランダム化SVD等の近似手法の検討)

---

## 7. 参考文献

1. Tatsukawa, T. & Teramae, J. (2025). The cortical critical power law balances energy and information in an optimal fashion. *PNAS*, 122(21), e2418218122. https://doi.org/10.1073/pnas.2418218122

2. Cogswell, M., Ahmed, F., Girshick, R., Zitnick, L. & Batra, D. (2015). Reducing Overfitting in Deep Networks by Decorrelating Representations. *arXiv:1511.06068*.

3. Bardes, A., Ponce, J. & LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. *ICLR 2022*. arXiv:2105.04906.

4. Miyato, T., Kataoka, T., Koyama, M. & Yoshida, Y. (2018). Spectral Normalization for Generative Adversarial Networks. *ICLR 2018*. arXiv:1802.05957.

5. Steiner, B., Kolesnikov, A., Zhai, X., Wightman, R., Uszkoreit, J. & Beyer, L. (2022). How to Train Your ViT? Data, Augmentation, and Regularization in Vision Transformers. *TMLR 2022*. arXiv:2106.10270.

6. Zhang, H., Cisse, M., Dauphin, Y.N. & Lopez-Paz, D. (2018). mixup: Beyond Empirical Risk Minimization. *ICLR 2018*. arXiv:1710.09412.

7. Yun, S., Han, D., Oh, S.J., Chun, S., Choe, J. & Yoo, Y. (2019). CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features. *ICCV 2019*.

8. Stringer, C., Pachitariu, M., Steinmetz, N., Reddy, C.B., Carandini, M. & Harris, K.D. (2019). High-dimensional geometry of population responses in visual cortex. *Nature*, 571, 361-365.

9. Facco, E., d'Errico, M., Rodriguez, A. & Laio, A. (2017). Estimating the intrinsic dimension of datasets by a minimal neighborhood information. *Scientific Reports*, 7, 12140.

---

*本レポートは DCSR PoC 実験 (task_id: dcsr-poc-001) の結果をまとめたものである。再現に必要な全てのコード、設定、実行手順を含んでいる。*
