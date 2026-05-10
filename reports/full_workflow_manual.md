# AvenueFusion 项目报告

## 1. 项目目标

本项目做的是视频异常检测：输入 CUHK Avenue 数据集中的监控视频，判断每一帧是否异常，并尽量给出异常区域。简单说，就是让模型看视频，给每一帧一个“风险分数”，分数越高越可能异常。

项目里包含了课程要求的几类方法：自编码器、图像分类、目标检测、分割、序列模型，最后再把多路结果融合成最终判断。

## 2. 数据和任务

使用的数据集是 CUHK Avenue。训练视频主要是正常行为，测试视频包含异常行为。数据集中还提供 `.mat` 格式的 ground truth，用来标出哪些帧异常、异常区域在哪里。

本项目有两种评价方式：

| 模式 | 说明 |
|---|---|
| official evaluation | 更接近官方 benchmark，用测试集整体评价最终异常分数 |
| coursework evaluation | 按视频划分 `aux_train / aux_val / holdout_eval`，用于课程实验和调参 |

## 3. 整体工作流程

整个流程可以按下面顺序理解：

1. 扫描数据集，确认视频、`.mat` 标注和输出目录是否存在。
2. 从视频中抽帧，把每一帧保存成图片。
3. 解析 `.mat` 标注，生成每帧的正常/异常标签、异常 mask 和 bbox。
4. 先检查 ground truth 可视化，确认标注没有错位。
5. 训练自编码器，用“重构误差”发现看起来不像正常样本的帧。
6. 训练帧分类器，直接判断单帧是否异常。
7. 提取光流、分割面积、检测框、自编码器误差等多种特征。
8. 训练时序模型，让模型看连续多帧，而不是只看单帧。
9. 融合多路分数，得到最终异常风险分数。
10. 做 official 和 coursework 两种评价，并生成图表和 demo。

对应命令如下：

```bash
cd AvenueFusion
python main.py scan --config config.yaml
python main.py prepare --config config.yaml
python main.py preview-gt --config config.yaml
python main.py train-ae --config config.yaml
python main.py train-frame --config config.yaml
python main.py extract-features --config config.yaml
python main.py train-seq --config config.yaml
python main.py eval-official --config config.yaml
python main.py eval-coursework --config config.yaml
python main.py demo --config config.yaml --video_id 01
```

## 4. 每一步具体做了什么

### 4.1 数据准备

先运行 `scan` 检查 Avenue 数据集结构，然后运行 `prepare` 抽帧和生成标注文件。输出主要在：

| 输出 | 作用 |
|---|---|
| `outputs/frames/train/` | 训练视频抽出来的帧 |
| `outputs/frames/test/` | 测试视频抽出来的帧 |
| `outputs/metadata/frames.csv` | 所有帧的总表 |
| `outputs/annotations/frame_labels.csv` | 每帧正常/异常标签 |
| `outputs/annotations/frame_boxes.csv` | 异常区域框 |
| `outputs/annotations/gt_masks_png/` | 每帧 ground truth mask |

这里最重要的是：后面所有模型都依赖这些帧和标签。

### 4.2 Ground Truth 修复

项目中曾经发现旧的 ground truth 解析有问题：一些无效占位框和 mask 被误当成异常，导致标签不可靠。修复后只相信 `.mat` 里的真实 mask：mask 非空就是异常，mask 为空就是正常。

修复后的结果：

| 检查项 | 结果 |
|---|---:|
| 异常帧数量 | 3712 |
| 原始 volLabel 非空 mask 帧数 | 3712 |
| frames 与 labels 对齐数量 | 15324 / 15324 |
| 缺失标签 | 0 |
| 非法 bbox | 0 |
| label=1 但 mask 为空 | 0 |

这一步很关键，因为标签错了，后面的 CNN 分类器会学偏，AUC 会接近随机。

### 4.3 自编码器分支

自编码器只学习正常帧的样子。测试时，如果某一帧重构不好，说明它可能不像正常行为，就给更高异常分数。

本项目用了三类自编码器相关方法：

| 方法 | 作用 |
|---|---|
| ResidualAutoEncoder | 看整帧重构误差 |
| PatchAutoEncoder | 看局部 patch 的异常误差 |
| LSTM Autoencoder | 看连续帧特征是否符合正常时序 |

建议插入图：`../assets/images/autoencoder_loss.png`

![自编码器训练损失](../assets/images/autoencoder_loss.png)

这张图显示自编码器训练过程中的 loss 变化。正常情况下 loss 逐步下降，说明模型在学习正常帧的重构规律。

建议插入图：`../assets/images/patch_autoencoder_loss.png`

![Patch 自编码器训练损失](../assets/images/patch_autoencoder_loss.png)

这张图显示 Patch AutoEncoder 的训练情况。Patch AE 更关注局部区域，所以对小范围异常更敏感。

### 4.4 帧级 CNN 分类器

帧分类器直接输入图片，输出这一帧异常的概率。它使用修复后的标签重新训练，所以效果明显提升。

建议插入图：`../assets/images/frame_classifier_loss.png`

![帧分类器训练损失](../assets/images/frame_classifier_loss.png)

这张图看训练是否收敛。

建议插入图：`../assets/images/frame_classifier_roc.png`

![帧分类器 ROC](../assets/images/frame_classifier_roc.png)

这张图看分类器区分正常和异常帧的能力。曲线越靠左上角越好，AUC 越高越好。

### 4.5 检测、分割和光流特征

异常不只体现在整帧分类分数上，也体现在目标位置、区域形状和运动强度上。因此项目额外提取 detection、分割和 optical flow 特征，并写入 `outputs/features/frame_features.csv`，供时序模型和融合模型使用。

#### 4.5.1 detection 体现在哪里

detection 主要提供 box 级信息，也就是“目标大概在哪里、目标有几个、目标框多大”。对应特征包括：

| 列名 | 含义 |
|---|---|
| `person_count` | 人物或人物候选数 |
| `total_box_count` | 检测框总数 |
| `mean_box_area_ratio` | 平均检测框面积比例 |
| `max_box_area_ratio` | 最大检测框面积比例 |
| `gt_box_count` | 标注异常框数量，用于评估和对齐标注 |

Demo 图里的红色框可以理解为 detection/localization 的 bbox 结果：它把模型认为可疑的目标或区域用矩形框出来。严格说，代码里红框画的是 `_pred_boxes`，这些框可能来自检测器，也可能来自自编码器残差 mask 转成的外接框，所以它表示的是“预测异常框/定位框”，不是语义分割。

建议插入图：`../assets/images/demo_key_frames.png`

![Demo 关键帧红框示例](../assets/images/demo_key_frames.png)

这张图中各颜色含义如下：

| 颜色/文字 | 含义 |
|---|---|
| `risk=...` | 当前帧最终异常风险分数 |
| 红色框 | 预测异常框或检测框，表示可疑目标/区域的大致位置 |
| 绿色半透明区域 | 分割 mask 覆盖区域，表示前景/运动区域 |
| 黄色轮廓 | 分割 mask 的边界，强调绿色区域的形状 |

所以，红框回答“可疑目标大概在哪里”，绿色区域和黄色轮廓回答“分割出的区域具体覆盖哪里”。如果要直观展示语义分割结果，就应该放 `outputs/segmentation/preview/` 或 demo 图中的绿色 mask/黄色轮廓，而不是只看红框。

#### 4.5.2 语义分割/运动分割体现在哪里

分割输出的是 mask，比 box 更细。当前本地结果没有使用真正的 YOLO segmentation 权重，而是使用 motion fallback，所以更准确地说是“前景/运动区域分割”。它仍然可以作为分割分支，用来提取区域级异常特征。

| 特征 | 说明 |
|---|---|
| `foreground_area_ratio` | 前景区域占整帧比例 |
| `seg_mask_area_ratio` | 分割 mask 面积占整帧比例 |
| `person_mask_area_ratio` | 人物或候选目标 mask 面积比例 |
| `largest_mask_area_ratio` | 最大 mask 区域面积比例 |
| `seg_mask_count` | 分割出的 mask 数量 |
| `motion_area_ratio` | 运动区域占整帧比例 |
| `largest_component_area_ratio` | 最大连通运动区域面积比例 |
| `component_count` | 连通运动区域数量 |
| `mask_bbox_area_ratio` | mask 外接框面积比例 |
| `mask_centroid_x` / `mask_centroid_y` | mask 中心点位置 |
| `masked_reconstruction_error` | mask 区域内的自编码器重建误差 |
| `background_reconstruction_error` | 背景区域重建误差 |
| `masked_flow_mag_mean` | mask 区域内平均光流强度 |
| `masked_flow_mag_95p` | mask 区域内较高分位光流强度 |

建议插入图：`../assets/images/segmentation_preview_01_000000.jpg`

![分割/运动区域预览](../assets/images/segmentation_preview_01_000000.jpg)

#### 4.5.3 三者关系

简单来说：detection 是矩形框，分割是像素 mask，光流是运动强度。红框适合展示目标检测/定位；绿色 mask 和黄色轮廓适合展示分割；`flow_mag_mean`、`masked_flow_mag_mean` 等特征用来描述这些区域是否存在异常运动。

### 4.6 时序模型

单帧 CNN 只能看一张图，但 Avenue 里的异常经常和动作过程有关，所以又训练了 TemporalFusionNet。它使用连续多帧特征，学习“这一段行为是否异常”。

最终选择：

| 项目 | 结果 |
|---|---|
| 最佳序列长度 | 16 |
| 目标模式 | current_frame |

建议插入图：`../assets/images/temporal_fusion_loss.png`

![时序模型训练损失](../assets/images/temporal_fusion_loss.png)

建议插入图：`../assets/images/temporal_fusion_roc.png`

![时序模型 ROC](../assets/images/temporal_fusion_roc.png)

这两张图分别说明时序模型是否收敛，以及它对异常帧的区分能力。

### 4.7 分数融合

最后把 CNN、时序模型、自编码器、光流、分割等分数合起来，得到最终风险分数。

本项目有两种融合：

| 融合方式 | 说明 |
|---|---|
| full fusion | 尽量使用完整多模块结果，展示系统完整性 |
| selective fusion | 只选择验证集上更稳的强特征，结果更适合展示 |

建议插入图：`../assets/images/fusion_roc.png`

![融合 ROC](../assets/images/fusion_roc.png)

这张图展示融合结果的整体异常检测能力。

建议插入图：`../assets/images/fusion_score_distribution.png`

![融合分数分布](../assets/images/fusion_score_distribution.png)

这张图看正常帧和异常帧的风险分数是否拉开。如果两类分布分得越开，说明模型越容易判断。

## 5. 实验结果

### 5.1 Official 评价

最终使用 `selective_fusion_score` 做 official frame-level 评价：

| 指标 | 结果 |
|---|---:|
| ROC AUC | 0.8800 |
| PR AUC | 0.7134 |
| Accuracy | 0.7010 |
| Precision | 0.4432 |
| Recall | 0.9149 |
| F1 | 0.5972 |

这个结果说明：模型召回率比较高，也就是多数异常帧能被找出来；但 precision 不算特别高，说明也会把一部分正常帧误报成异常。

建议插入图：`../assets/images/official_roc.png`

![Official ROC](../assets/images/official_roc.png)

### 5.2 Coursework Holdout 评价

| 方法 | ROC AUC | PR AUC | Accuracy | F1 |
|---|---:|---:|---:|---:|
| Frame Classifier | 0.9009 | 0.6659 | 0.8551 | 0.5494 |
| Sequence Model | 0.9026 | 0.6082 | 0.8627 | 0.6644 |
| LSTM Autoencoder | 0.7221 | 0.3885 | 0.7900 | 0.2680 |
| Patch AE | 0.8307 | 0.4886 | 0.8034 | 0.0000 |
| Full Fusion | 0.9030 | 0.6719 | 0.7227 | 0.5713 |
| Selective Fusion | 0.8802 | 0.6168 | 0.8142 | 0.6300 |

从 AUC 看，CNN、时序模型和 full fusion 都比较强；从 F1 看，selective fusion 和 sequence model 更稳。报告展示时可以重点说：最终系统不是只靠一个模型，而是把图像、运动、重构误差和时序信息一起用。

建议插入图：`../assets/images/coursework_roc.png`

![Coursework ROC](../assets/images/coursework_roc.png)

建议插入图：`../assets/images/coursework_confusion_matrix.png`

![Coursework 混淆矩阵](../assets/images/coursework_confusion_matrix.png)

混淆矩阵用来说明模型预测对了多少正常帧、异常帧，以及误报和漏报有多少。

### 5.3 Demo 展示

Demo 用一段测试视频展示模型输出。建议报告或答辩重点放这几张：

| 图像 | 说明 |
|---|---|
| `../assets/images/demo_risk_curve.png` | 视频每一帧的异常风险曲线 |
| `../assets/images/demo_key_frames.png` | 关键帧示例，展示模型认为风险较高的位置 |
| [demo_overlay_video.mp4](../assets/videos/demo_overlay_video.mp4) | 叠加结果视频，适合答辩播放 |

![Demo 风险曲线](../assets/images/demo_risk_curve.png)

风险曲线的横轴是帧序号，纵轴是异常分数。分数升高的地方表示模型认为这段视频更可能异常。

![Demo 关键帧](../assets/images/demo_key_frames.png)

关键帧图可以直观看到模型挑出来的代表画面，适合放在报告结尾做结果展示。

## 6. 图像放置建议

如果最终报告转成 Word 或 PPT，建议按下面顺序插图：

1. 数据/标注检查：插入 `outputs/sanity_gt/` 中 2 到 3 张图，说明 ground truth mask 和 bbox 是否对齐。
2. 自编码器训练：插入 `outputs/plots/autoencoder_loss.png`。
3. CNN 分类器：插入 `outputs/plots/frame_classifier_loss.png` 和 `outputs/plots/frame_classifier_roc.png`。
4. 时序模型：插入 `outputs/plots/temporal_fusion_loss.png` 和 `outputs/plots/temporal_fusion_roc.png`。
5. 融合结果：插入 `outputs/plots/fusion_roc.png` 和 `outputs/plots/fusion_score_distribution.png`。
6. 最终评价：插入 `outputs/plots/coursework_confusion_matrix.png` 或 `outputs/plots/coursework_roc.png`。
7. Demo 展示：插入 `outputs/demo/demo_risk_curve.png` 和 `outputs/demo/demo_key_frames.png`。

### 6.1 图像逐个说明

`outputs/plots/` 里的图建议这样理解：

| 图像 | 说明 | 报告中怎么用 |
|---|---|---|
| `autoencoder_loss.png` | ResidualAutoEncoder 的训练损失曲线 | 说明自编码器训练是否收敛 |
| `patch_autoencoder_loss.png` | Patch AutoEncoder 的训练损失曲线 | 说明局部重构模型是否收敛 |
| `lstm_ae_loss.png` | LSTM Autoencoder 的训练损失曲线 | 说明时序重构模型训练过程 |
| `frame_classifier_loss.png` | CNN 帧分类器训练损失 | 说明分类器训练过程 |
| `frame_classifier_roc.png` | CNN 帧分类器 ROC 曲线 | 说明单帧分类能力 |
| `frame_classifier_confusion_matrix.png` | CNN 帧分类器混淆矩阵 | 说明 CNN 的误报和漏报 |
| `temporal_fusion_loss.png` | TemporalFusionNet 训练损失 | 说明时序模型训练过程 |
| `temporal_fusion_roc.png` | TemporalFusionNet ROC 曲线 | 说明连续帧建模效果 |
| `fusion_roc.png` | 融合模型 ROC 曲线 | 说明最终融合分数的区分能力 |
| `fusion_score_distribution.png` | 正常/异常帧融合分数分布 | 说明两类样本分数是否分开 |
| `official_roc.png` | official 模式 ROC 曲线 | 用于最终官方评价展示 |
| `coursework_roc.png` | coursework holdout ROC 曲线 | 用于课程划分下的结果展示 |
| `coursework_confusion_matrix.png` | coursework holdout 混淆矩阵 | 说明最终模型预测对错数量 |
| `regularity_score_curve.png` | 视频帧级规律性/异常分数曲线 | 说明异常分数随时间变化 |

`outputs/demo/` 里的图和视频建议这样用：

| 图像/视频 | 说明 | 报告中怎么用 |
|---|---|---|
| `demo_risk_curve.png` | demo 视频每一帧的异常风险分数 | 展示异常片段对应分数升高 |
| `demo_key_frames.png` | demo 中挑出的关键帧 | 展示模型输出的直观画面 |
| `demo_overlay_video.mp4` | 叠加可视化结果的视频 | 答辩时播放，比静态图更直观 |
| `demo_overlay_frames/` | overlay 视频拆出来的逐帧图片 | 需要补充细节图时从这里挑几张 |

其他图片目录不用每张都放进报告，按类别挑代表图即可：

| 目录 | 说明 | 建议 |
|---|---|---|
| `outputs/sanity_gt/` | ground truth 检查图 | 选 2 到 3 张，证明标注和画面对齐 |
| `outputs/segmentation/preview/` | 分割/运动区域预览图 | 选 2 到 3 张，展示运动区域提取效果 |
| `outputs/localization/pred_masks/` | 模型预测的异常 mask | 如果要强调定位能力，可以选几张 |
| `outputs/frames/` | 原始抽帧结果 | 一般不用放，除非介绍数据预处理 |

## 7. 结果怎么展示更清楚

报告中建议按“从单模型到融合”的方式展示：

1. 先说 CNN 和时序模型是主力，AUC 都在 0.90 左右。
2. 再说 Patch AE、光流等特征提供额外信息，帮助发现局部异常和运动异常。
3. 最后说融合模型把多路证据合成一个风险分数，既能输出曲线，也能用于视频可视化。

答辩时可以这样说：

> 我们先把视频抽成帧，并修复 ground truth。然后分别训练自编码器、CNN 分类器和时序模型，同时提取光流、分割等辅助特征。最后把这些分数融合成每帧的异常风险分数。结果上，CNN 和时序模型的 AUC 接近 0.90，融合结果也保持在较高水平，demo 中可以看到异常片段对应风险曲线明显升高。

## 8. 局限性

当前项目还有几个不足：

| 问题 | 影响 |
|---|---|
| 本地没有 YOLO segmentation 权重 | 分割分支只能用运动 fallback，语义信息不够强 |
| 单帧 CNN 不理解完整动作 | 对“行为过程异常”的情况可能不够敏感 |
| Avenue 异常区域有时很小 | 容易出现误报或漏报 |
| 不同视频差异较大 | 验证集和 holdout 上的表现会有波动 |

## 9. 结论

本项目完成了从数据准备、标注修复、模型训练、特征提取、时序建模、分数融合到结果展示的完整流程。结果说明，单帧 CNN 和时序模型是最有效的两个分支，自编码器和光流特征能补充局部异常和运动异常信息。最终系统可以输出每帧异常风险分数、ROC 曲线、混淆矩阵和 demo 可视化，能够比较完整地展示视频异常检测流程。
