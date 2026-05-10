# AvenueFusion

AvenueFusion 是一个公共场所视频异常检测与风险预警课程项目，基于 CUHK Avenue Dataset，把自编码器、图像分类、目标检测、分割、序列模型和融合评估放在同一个可复用流程中。当前结果基于已修复的 Avenue ground truth：帧级标签、mask 和 box 均重新从原始 `.mat` 的 `volLabel` / mask 数据生成。

## Dataset

CUHK Avenue 是视频异常检测数据集：

- `training_videos` 主要是正常视频，用于 official mode 的无监督训练。
- `testing_videos` 包含正常与异常行为。
- ground truth `.mat` 提供异常帧、异常区域 mask/box 等标注。

项目不会默认下载数据或模型权重。请在 `config.yaml` 中设置本地数据路径：

```yaml
paths:
  data_root: "/ABSOLUTE/PATH/TO/AvenueDataset"
```

## Ground Truth Fix

早期版本的 GT 解析把部分 2D mask 或占位 box 误当成有效异常框，导致标签数量被放大、mask 为空、box 退化为 `(0,0,0,0)`。这会直接破坏 CNN、序列模型和融合训练，使 AUC 接近随机或难以解释。

当前修复后的规则：

- 原始 `.mat` 中的 `volLabel` / mask 是唯一可信来源。
- mask 非空则 `label=1`，mask 为空则 `label=0`。
- box 从 mask connected components 重新生成，不保存空 box 或非法几何框。
- `frame_idx` 保持 0-based，并与 `outputs/metadata/frames.csv` 完整对齐。

修复后检查结果：

- `label=1` 帧数：3712。
- 原始 `volLabel` 非零 mask 帧数：3712。
- `frames.csv` 与 `frame_labels.csv` 对齐：15324 / 15324。
- 非法 box：0。
- `label=1` 但 mask 为空：0。

## Course Task Mapping

| 课程任务 | AvenueFusion 实现 | 主要输出 |
|---|---|---|
| 自编码器 | `ResidualAutoEncoder`、`PatchAutoEncoder`、`LSTM Autoencoder` | `ae_scores.csv`, `patch_ae_scores.csv`, `lstm_ae_scores.csv` |
| 图像分类 | `Frame Classifier` 小型 CNN | `classifier_probs.csv`, `frame_classifier_metrics.json` |
| 目标检测 | YOLO 可选 / HOG / motion contour fallback | detection columns in `frame_features.csv` |
| 语义/运动分割 | YOLO segmentation if available / hybrid motion fallback | `segmentation_features.csv`, `segmentation/preview/` |
| 序列模型 | `TemporalFusionNet` BiLSTM + attention | `temporal_probs.csv` |

当前离线 fallback 模式执行的是前景/运动区域分割，用于提取异常运动区域特征；如果提供本地 YOLO segmentation 权重并安装 `ultralytics`，可以切换为实例分割模式。不要把 fallback 结果描述为严格语义分割。

## Two Evaluation Modes

`official_mode`：只用官方 training frames 训练无监督模型，在 testing videos 上评价，报告 frame-level ROC AUC、PR AUC、F1 和 IoU 阈值 0.2 到 0.8 的 spatial accuracy。

`coursework_mode`：使用测试视频 ground truth 按完整 `video_id` 划分 `aux_train / aux_val / holdout_eval`，用于训练分类器、序列模型和融合。这个模式用于课程展示，不能和官方论文 benchmark 直接比较。

## Workflow

```bash
python main.py audit --config config.yaml
python main.py scan --config config.yaml
python main.py prepare --config config.yaml
python main.py preview-gt --config config.yaml
python main.py train-ae --config config.yaml
python main.py train-patch-ae --config config.yaml
python main.py tune-segmentation --config config.yaml
python main.py train-frame --config config.yaml --force-train
python main.py extract-features --config config.yaml
python main.py compare-scores --config config.yaml --force
python main.py train-seq --config config.yaml --force-train
python main.py train-lstm-ae --config config.yaml --force-train
python main.py fuse --config config.yaml --force
python main.py eval-official --config config.yaml
python main.py eval-coursework --config config.yaml
python main.py demo --config config.yaml
python main.py summarize --config config.yaml
```

增量优化时优先运行：

```bash
python main.py audit --config config.yaml
python main.py tune-segmentation --config config.yaml
python main.py train-frame --config config.yaml --force-train
python main.py extract-features --config config.yaml
python main.py compare-scores --config config.yaml --force
python main.py train-seq --config config.yaml --force-train
python main.py fuse --config config.yaml --force
python main.py eval-coursework --config config.yaml
python main.py summarize --config config.yaml
```

## Cache Behavior

默认 `runtime.cache: true`。脚本会优先复用已有中间文件：

- `audit` 只检查状态并输出建议。
- `train-frame` 如果已有 checkpoint 和 `classifier_probs.csv`，默认跳过；用 `--force-train` 重训。
- `extract-features` 如果 `frame_features.csv` 已包含必需列，默认跳过；用 `--force` 重算。
- `train-seq` 如果已有 checkpoint 和 `temporal_probs.csv`，默认跳过；用 `--force` 重训。
- `train-lstm-ae` 如果已有 checkpoint 和 `lstm_ae_scores.csv`，默认跳过；用 `--force` 重训。
- `fuse` 如果已有融合结果，默认跳过；用 `--force` 重算。

## Important Outputs

| 文件 | 含义 |
|---|---|
| `outputs/reports/project_state_audit.md` | 当前项目状态、缺失文件、建议跳过/重跑步骤 |
| `outputs/features/frame_features.csv` | 每帧综合特征，包含 AE、检测、分割、光流、分类器等 |
| `outputs/features/segmentation_features.csv` | hybrid motion segmentation 调参后的特征 |
| `outputs/features/classifier_probs.csv` | 图像分类器每帧异常概率 |
| `outputs/features/temporal_probs.csv` | TemporalFusionNet 每帧时序异常概率 |
| `outputs/features/lstm_ae_scores.csv` | LSTM Autoencoder 序列重构异常分数 |
| `outputs/features/fused_scores.csv` | `full_fusion_score`、`selective_fusion_score`、风险等级 |
| `outputs/reports/fusion_feature_report.csv` | aux_val 上特征 AUC、方向、选择结果、权重 |
| `outputs/reports/official_frame_metrics.json` | official mode 帧级指标 |
| `outputs/reports/official_spatial_accuracy.csv` | official-style spatial accuracy |
| `outputs/reports/coursework_metrics.json` | coursework holdout 指标 |
| `outputs/reports/final_summary.md` | 最终模型参数、路径、结果和结论 |
| `outputs/demo/` | 风险曲线、overlay 帧、关键帧展示 |

## Current Results

当前结果请以 `outputs/reports/final_summary.md` 为准。本轮 GT 修复后重新训练/评价的关键结果：

- Frame Classifier holdout ROC AUC 约 0.901。
- TemporalFusionNet holdout ROC AUC 约 0.903。
- LSTM Autoencoder holdout ROC AUC 约 0.722。
- Patch AE holdout ROC AUC 约 0.831。
- Full fusion holdout ROC AUC 约 0.903。
- Selective fusion holdout ROC AUC 约 0.880，F1 约 0.630。
- Official frame ROC AUC 约 0.880，使用 selective fusion score。

这些结果不能和 Avenue 论文 benchmark 直接比较，因为 coursework mode 使用 testing videos 内部的 video-level split 训练监督分支；official mode 和 coursework mode 在训练协议上不同。

## Result Interpretation

普通整帧 AE 对小目标和行为异常不敏感，容易被背景稀释。Avenue 中很多异常依赖时序，例如奔跑、逆行、抛物和异常轨迹，因此分割/运动/光流和序列模型很重要。

如果 official AUC 不高，需要如实说明：本项目重点是课程多模块系统和可解释流程，不声称复现论文级 benchmark。`coursework_mode` 的监督结果也不能和 official benchmark 直接比较。

## Limitations

- 当前 offline segmentation fallback 是前景/运动分割，不是严格语义分割。
- Avenue 的异常存在视频间分布漂移，aux_val 上选出的特征方向可能在 holdout 上变弱。
- 单帧 AE 对行为异常不敏感。
- 单帧 CNN 虽已明显改善，但对纯行为异常仍有限。
- HOG / motion fallback 的目标检测质量低于本地 YOLO。

## Next Steps

- 安装 `ultralytics` 并使用本地 YOLO segmentation 权重。
- 训练 classifier / sequence model 时使用 video-level split，并保留 early stopping。
- 使用更强 backbone 或本地预训练权重。
- 引入更稳定的光流、轨迹、姿态估计或实例级时序特征。
