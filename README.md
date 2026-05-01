# Ferrofluid Video Analyzer / 磁流体液滴视频分析软件原型

本工程用于俯视视频中黑色磁流体液滴在白色背景下的边界识别、编号、质心跟踪、形态参数计算、速度估计、轮廓叠加视频导出和光流矢量视频导出。适用于磁流体液滴在电磁线圈阵列或外磁场驱动下的移动、分裂与融合实验。

> 示例视频参数经检查约为：1280×720，约 30 fps，约 9.37 s，281 帧。

---

## 1. 安装与启动



```bash
conda create -n ferrofluid_video python=3.10 -y
conda activate ferrofluid_video
pip install -r requirements.txt
python run_app.py
```

也可以不用 UI，直接命令行分析：

> 增强版高浓度一句话代码，在视频视角、曝光不稳定的情况下，不建议不依靠UI界面盲目使用
```bash
python -m ferrofluid_analyzer.cli your_video.mp4 --output output/test --frame-step 1 --mm-per-px 0.02
```

其中 `--mm-per-px` 是比例尺标定后的毫米/像素值；如果不确定可以先设为 0，此时所有长度、面积和速度只输出像素单位。

---

## 2. 推荐操作流程

### 2.0 打开VS code，进入配套环境
>建议使用新的 conda 环境：
- Vs code打开 "ferrofluid_video_analyzer" folder
- Click `run_app.py` and open the file (not run it)
- select the interpreter and environment (down right, or `Ctril + Shift + P`-> `python: select interpreter` -> the created env (ferrofluid_video))
- Terminal(Top left) -> New terminal -> Launch profild (Downright) -> command prompt


### 2.1 导入视频与基础几何处理

启动 `python run_app.py` 后，点击 **“导入视频”**。软件会读取第一帧并显示预览。左侧参数可以调整：

- **旋转角度/找平**：用于视频找平。预览图中有绿色网格和中心辅助线，可观察线圈阵列、载玻片边缘、比例尺等是否水平。
- **裁切 x/y/宽/高**：只分析有效实验区域，避免边缘文字、夹具、反光区域干扰识别。
- **放大倍率**：主要用于小液滴显示和轮廓识别调试。

每次修改参数后，点击 **“刷新预览”**。

### 2.2 比例尺设置：参考 ImageJ 逻辑

推荐实验拍摄时在画面中放置清晰比例尺，例如 10 mm 标尺或已知直径圆点。UI 中提供了初步比例尺标定按钮：

1. 在左侧输入比例尺真实长度，例如 `10` mm。
2. 点击 **“ImageJ式比例尺：点击两点”**。
3. 在预览图中点击比例尺两端。
4. 软件会得到 `mm_per_px`，用于换算 `mm`、`mm²`、`mm/s`。

注意：当前版本的 UI 点击标定基于预览图坐标，若预览图被窗口缩放，会有少量误差。严谨论文数据建议使用命令行参数 `--mm-per-px` 或在后续版本中加入原图坐标映射式标定。你也可以用 ImageJ 先独立测得 `mm_per_px` 后填入配置文件。

### 2.3 图像增强与阈值识别

磁流体通常为黑色，背景为白色，本软件默认采用“黑色目标反相阈值”的逻辑。可调参数包括：

- **亮度/曝光**：整体加亮或变暗。
- **对比度**：增强黑白差异。
- **Gamma**：改善过曝或暗部细节。
- **阈值方法**：
  - `otsu`：推荐默认；自动寻找黑白分割阈值。
  - `manual`：复杂光照下可手动给定阈值。
  - `adaptive`：背景不均匀时可尝试。
- **开运算/闭运算**：去除小噪点、填补液滴内部小孔洞。
- **最小面积**：过滤灰尘、小气泡、噪声点。

预览图中红色轮廓为当前识别结果。如果识别出很多噪点，增大最小面积或开运算；如果一个液滴被切碎，适当增大闭运算或调节阈值。

---

## 3. 是否必须导出静态图片？

不必须。软件默认直接逐帧读取视频并分析，不强制导出每一帧图片，因此不会显著增加数据体积。

只有在以下情况建议勾选 **“同时导出静态帧”**：

- 需要人工逐帧检查识别效果；
- 需要挑选某些关键帧作为论文或报告图片；
- 需要把图片数据交给其他深度学习或图像分析软件。

若只是常规统计分析，建议保持不勾选。

---

## 4. 输出内容

点击 **“开始完整分析”** 后，输出文件夹中会生成：

```text
output_folder/
├── droplet_measurements.csv          # 每帧每个液滴的参数表
├── overlay_contours.mp4              # 轮廓、编号、质心叠加视频
├── overlay_flow_vectors.mp4          # 速度矢量箭头叠加视频
├── plot_droplet_count.png            # 液滴数量-时间图
├── plot_area_by_track.png            # 面积-时间图
├── plot_equiv_diameter_by_track.png  # 等效直径-时间图
├── plot_aspect_ratio_by_track.png    # 长径比-时间图
├── plot_centroid_speed_by_track.png  # 质心速度-时间图
├── plot_flow_speed_by_track.png      # 光流平均速度-时间图
└── analysis_config.json              # 本次分析参数备份
```

如果勾选导出静态帧，还会生成：

```text
frames/          # 处理后的静态帧
overlay_frames/  # 叠加轮廓后的静态帧
```

---

## 5. CSV 参数说明

`droplet_measurements.csv` 中每一行对应“某一帧中的某一个液滴”。核心列包括：

| 列名 | 含义 |
|---|---|
| `frame` | 原始视频帧序号 |
| `time_s` | 对应时间，按 frame/FPS 计算并保留两位小数 |
| `component_id_in_frame` | 当前帧内按位置排序的液滴编号 |
| `track_id` | 跨帧跟踪编号 |
| `centroid_x_px`, `centroid_y_px` | 质心像素坐标 |
| `area_px2`, `area_mm2` | 投影面积 |
| `perimeter_px`, `perimeter_mm` | 周长 |
| `equiv_diameter_px`, `equiv_diameter_mm` | 等效圆直径 |
| `major_axis_px`, `minor_axis_px` | 椭圆拟合长轴、短轴 |
| `aspect_ratio` | 长径比 |
| `circularity` | 圆度，越接近 1 越圆 |
| `solidity` | 凸包实心度，用于判断边界凹陷/拉丝 |
| `extent` | 外接矩形填充率 |
| `eccentricity` | 偏心率，用于表征拉长程度 |
| `ellipticity_area_ratio` | 实际面积/拟合椭圆面积 |
| `orientation_deg` | 椭圆主方向角 |
| `bbox_x/y/w/h_px` | 外接矩形 |
| `equiv_sphere_volume_mm3_approx` | 基于等效直径的球体体积近似，仅供参考 |
| `split_from_track_ids` | 当前液滴可能由哪些前序 track 分裂而来 |
| `merged_from_track_ids` | 当前液滴可能由哪些前序 track 合并而来 |
| `centroid_speed_px_s`, `centroid_speed_mm_s` | 质心速度 |
| `flow_mean_speed_px_s`, `flow_median_speed_px_s`, `flow_p90_speed_px_s` | 光流速度统计 |
| `flow_mean_vx_px_s`, `flow_mean_vy_px_s` | 区域平均速度矢量分量 |

### 关于“体积”的重要说明

俯视 2D 视频不能直接精确得到三维体积。软件默认严谨输出的是**投影面积**。`equiv_sphere_volume_mm3_approx` 是把液滴等效为球体后的粗略估算，只适合做趋势参考，不建议直接作为论文中的真实体积。如果液滴厚度近似恒定，可自行用 `volume = area × thickness` 建立更合理的体积估计列。

---

## 6. 速度如何计算更合适？

磁流体是连续流体，单纯跟踪质心只能描述“整体液滴移动速度”，不能反映内部不同区域的运动差异。因此本软件同时提供两类速度：

### 6.1 质心速度

对同一个 `track_id`，比较相邻分析帧的质心位移：

```text
speed = distance(centroid_t, centroid_t-1) / Δt
```

优点是稳定、简单，适合描述液滴整体平移、分裂后子液滴迁移速度。缺点是不能反映液滴内部流动、边界拉伸和局部速度差异。

### 6.2 光流速度场

软件使用 Farneback dense optical flow 估计相邻帧之间像素级运动，并只在磁流体掩膜区域内统计速度。输出包括：

- 每个液滴区域内的平均速度；
- 中位速度；
- 90 分位速度；
- 平均速度矢量 `vx, vy`；
- 带颜色映射的箭头视频。

箭头方向表示局部运动方向，箭头颜色表示速度大小，箭头长度按同一视频内的速度尺度自适应，使不同帧之间具有连续可比性。

对于论文级分析，建议：用质心速度描述宏观迁移，用光流速度的均值/中位数/90分位描述内部运动强度，并在典型分裂或融合时刻展示矢量图。

---

## 7. 分裂与融合识别逻辑

当前版本采用“相邻帧掩膜重叠”的启发式逻辑：

- 一个前序液滴在下一帧与多个当前液滴重叠：标记为可能分裂；
- 多个前序液滴在下一帧与一个当前液滴重叠：标记为可能融合。

这适合普通视频的初步事件标记。如果后续要做高质量论文统计，建议进一步加入：

- Kalman filter 或匈牙利匹配增强跟踪；
- 分裂/融合事件的人工校正界面；
- 形态拓扑变化判据，例如面积守恒、接触颈宽、最小距离等。

---

## 8. 后续扩展接口

`ferrofluid_analyzer/plugins.py` 预留了插件接口。后续可以加入：

- 接触线长度、液滴颈缩宽度；
- 分裂临界时刻自动识别；
- 融合时间、融合速度、振荡衰减时间；
- 磁场/线圈电流同步输入；
- 线圈阵列坐标系标定；
- 机器学习分割模型，例如 U-Net/Segment Anything 微调；
- 多视频批处理与实验参数表自动汇总。

---

## 9. 实验拍摄建议

为了让识别更加稳定，建议：

1. 背景尽量均匀白色，避免强反光和阴影。
2. 磁流体颜色应明显深于背景。
3. 相机固定，尽量垂直俯视；使用水平标尺或线圈阵列边缘辅助找平。
4. 比例尺应位于同一成像平面，避免透视误差。
5. 液滴运动速度较快时提高拍摄 FPS，避免相邻帧位移过大导致光流失败。
6. 若线圈发热导致背景亮度缓慢变化，优先使用 `adaptive` 阈值或提前做光照均匀化。

---

## 10. 常见问题

### Q1：为什么液滴轮廓识别不完整？

通常是阈值过严、光照不均、闭运算太小或液滴边界反光。可尝试增加对比度、改用 adaptive 阈值、增大闭运算。

### Q2：为什么出现很多小液滴噪声？

增大 `min_area_px`，或增加开运算。也可以裁切掉文字、夹具和画面边缘。

### Q3：为什么速度箭头乱跳？

可能是 FPS 太低、相邻帧位移过大、画面反光或液滴纹理不足。可尝试降低分析帧间隔到 1、提高原始拍摄帧率、减少曝光变化，并适当增大箭头网格。

### Q4：分裂/融合后 ID 一定准确吗？

不一定。当前版本以自动化初步统计为目标。对于复杂分裂/融合，建议结合导出视频人工核查关键时刻。
