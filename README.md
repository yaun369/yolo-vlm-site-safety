<div align="center">

<img src="docs/images/banner.jpg" alt="建筑工地安全实时监控：YOLO 端侧检测，云端 VLM 复核" width="100%">

# yolo-vlm-site-safety

**端侧 YOLO 逐帧实时检测 · 云端 VLM 二次复核 · 开箱即用的工地安全监控 Demo**

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Ultralytics YOLO26n](https://img.shields.io/badge/Ultralytics-YOLO26n-0B23A9)
![Ultralytics VLM](https://img.shields.io/badge/Ultralytics-VLM-00B4D8)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)

</div>

YOLO 负责快，VLM 负责准。端侧小模型盯住每一帧，只有连续 3 帧都检出违规的画面才上传云端 VLM 复核：VLM 在同一位置确认违规才告警，看到安全帽、焊接面罩、手套就判为误报并过滤。

<div align="center">
<img src="docs/images/dashboard.gif" alt="建筑 AI 安全监控中心大屏" width="100%">
</div>

<table>
<tr>
<td align="center"><b>10 MB</b><br><sub>端侧 PPE 模型，13 个类别</sub></td>
<td align="center"><b>0.51%</b><br><sub>上传 VLM 的帧占比</sub></td>
<td align="center"><b>~10 FPS</b><br><sub>每路画面，单帧推理 50–70 ms</sub></td>
<td align="center"><b>~2 s</b><br><sub>一次云端复核往返</sub></td>
<td align="center"><b>$0.10</b><br><sub>云端训练 YOLO26n 约 11 分钟</sub></td>
</tr>
</table>

## 三路摄像头，逐帧实时检测

仓库自带 3 段工地视频，模拟 3 路监控摄像头。下面是 `ppe.torchscript` 在本机直接跑出来的检测结果：

<table>
<tr>
<th>CAM-01 钢构打磨区</th>
<th>CAM-02 厂房焊接区</th>
<th>CAM-03 施工区域</th>
</tr>
<tr>
<td><img src="docs/images/cam01-grinding.gif" alt="CAM-01 钢构打磨区检测"></td>
<td><img src="docs/images/cam02-welding.gif" alt="CAM-02 厂房焊接区检测"></td>
<td><img src="docs/images/cam03-construction.gif" alt="CAM-03 施工区域检测"></td>
</tr>
<tr>
<td><sub>左侧工人未戴安全帽，被标为红色 <code>no_helmet</code>；焊工的 <code>welding_mask</code> 和 <code>gloves</code> 判为合规</sub></td>
<td><sub>焊接面罩把头部整个遮住，专门新增的 <code>welding_mask</code> 类别避免误报 <code>no_helmet</code></sub></td>
<td><sub>多人场景，安全帽、反光背心、手套同时检测</sub></td>
</tr>
</table>

## 工作原理

```mermaid
flowchart LR
    A["📹 3 路视频流"] --> B["端侧 YOLO26n<br/>逐帧检测"]
    B --> C{"同一路连续 3 帧<br/>检出 no_helmet / no_gloves？"}
    C -->|"否"| B
    C -->|"是，且距上次送检 ≥ 8 s"| D["☁️ 上传这一帧<br/>Ultralytics VLM"]
    D --> E{"VLM 在同一位置<br/>看到了什么？"}
    E -->|"违规目标"| F["🚨 确认违规 · 告警"]
    E -->|"防护装备"| G["✅ YOLO 误报 · 过滤"]
    E -->|"都没有"| H["❔ 未核实 · 不告警"]
```

- **端侧 YOLO**：每路摄像头一个线程，读帧、推理、画框、MJPEG 推流。推理跟不上时丢帧，画面始终和真实时间同步。
- **触发规则**：连续 3 帧检出才送检，过滤单帧抖动；同一路两次送检至少间隔 8 秒，控制 API 调用量。
- **云端 VLM**：不是笼统地问"有没有问题"，而是按违规类型给出一组开放词汇类别，例如 `no_helmet` 会让 VLM 同时找 `person without helmet`、`helmet`、`welding mask`。
- **位置匹配**：用"交集 / 较小框面积"代替 IoU。YOLO 只框头部、VLM 框住整个人时，头部框完全落在人体框里，重叠度就是 1。重叠度 ≥ 0.4 视为同一位置；违规目标和防护装备都检出时按安全优先，判为确认违规。

## 复核效果

**误报被过滤**：CAM-03 里工人背对镜头，YOLO 以 0.57 报出 `no_helmet`，VLM 在同一位置检出 `helmet`，不推送。

<img src="docs/images/11-false-alarm.jpg" alt="CAM-03 误报被 VLM 过滤" width="100%">

**真实违规被确认**：CAM-01 左侧工人既没戴安全帽也没戴手套，VLM 在同一位置检出 `person without helmet` 和 `bare hand`，触发告警。右侧戴焊接面罩、戴手套的焊工，两个模型都判为合规。

<img src="docs/images/12-confirmed.jpg" alt="CAM-01 违规被 VLM 确认" width="100%">

<table>
<tr>
<td width="45%"><img src="docs/images/14-review-cards.jpg" alt="复核记录卡片"></td>
<td>

监控大屏右侧按时间列出每一次复核：

- YOLO 与 VLM 的检测结果并排展示
- 写明送检提示词、判定依据和耗时
- 标签显示 **确认违规 · 已告警** 或 **VLM 判定误报 · 已过滤**

一次运行的统计：端侧推理 1,974 帧，只上传了 10 帧（0.51%），其中 6 次确认违规告警，3 次被 VLM 过滤为误报。

VLM 单次推理约 350 ms，加上 1080p 图片上传和返回，一次复核约 2–2.5 秒。对已经连续 3 帧确认的疑似违规，多等两秒换一个更可靠的结论是划算的。

</td>
</tr>
</table>

<img src="docs/images/13-stats.jpg" alt="运行统计" width="100%">

## 快速开始

需要 Python 3.12 和 ffmpeg。

```bash
git clone https://github.com/yaun369/yolo-vlm-site-safety.git
cd yolo-vlm-site-safety
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

cp .env.example .env                             # 填入 ULTRALYTICS_API_KEY；不配置也能跑，只是不做 VLM 复核
.venv/bin/python app.py                          # 打开 http://127.0.0.1:8000
```

首次启动会用 ffmpeg 把 4K 源视频转成 1080p 代理，存到 `.cache/`。

### 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--vlm-model` | `vlm-4b` | 可换 `vlm-2b` |
| `--conf` | 0.4 | YOLO 置信度阈值 |
| `--confirm-frames` | 3 | 连续多少帧检出才送检 |
| `--cooldown` | 8 | 同一路摄像头两次送检的最小间隔（秒），控制 API 调用量 |
| `--cams` | 全部 | 只开部分摄像头，如 `CAM-01,CAM-02` |

### 页面操作

- 点击下方小画面，或按数字键 `1` `2` `3`，切换主画面
- 点击复核卡片里的图片，查看整帧对比；按 `Esc` 关闭

### 输出

每次送检都保存到 `output/events/`，方便事后回溯，也可以把被驳回的样本补进数据集再训练一轮：

- `*_raw.jpg`：原始帧
- `*_yolo.jpg`、`*_vlm.jpg`：整帧检测结果
- `*_crop.jpg`：卡片上的局部图
- `*_vlm.json`：VLM 原始返回
- `events.jsonl`：所有复核记录

## 自定义违规类型

送检提示词和判定规则都在 `app.py` 顶部的 `TRIGGERS`，摄像头名称、区域在 `CAMERAS`：

```python
TRIGGERS = {
    "no_helmet": {
        "label": "未佩戴安全帽",
        "violation": ["person without helmet"],   # VLM 在同一位置检出 → 确认违规
        "compliant": ["helmet", "welding mask"],  # VLM 在同一位置检出 → 判为误报
    },
    "no_gloves": {
        "label": "未佩戴手套",
        "violation": ["bare hand"],
        "compliant": ["gloves"],
    },
}
```

想增加新的违规类型，比如未穿反光背心，加一条触发类别，写上违规描述和防护装备描述即可。Ultralytics VLM 支持开放词汇，自然语言描述可以直接作为类别名。

## 模型是怎么训练的

`ppe.torchscript` 是在 [Ultralytics Platform](https://platform.ultralytics.com) 上训练的 YOLO26n，导出为 TorchScript，约 10 MB。Ultralytics VLM 在整个流程里出现了两次：训练时负责预标注，运行时负责复核。

**1. 从开源数据集开始。** 克隆 Ultralytics 开源的 Construction PPE 数据集，12 个类别同时标注"戴了什么"（`helmet` `gloves` `vest` `boots` `goggles`）和"缺了什么"（`no_helmet` `no_gloves` …），外加 `Person`、`forklift`。

<table>
<tr>
<td><img src="docs/images/02-dataset-grid.jpg" alt="Construction PPE 数据集"></td>
<td><img src="docs/images/03-dataset-viewer.jpg" alt="数据集标注图像"></td>
</tr>
</table>

**2. 新增 `welding_mask` 类别。** 原始数据集没有焊接场景，焊工戴面罩时模型看不到安全帽，很容易报 `no_helmet`。新增第 13 个类别，并补充一批焊接图片。

<table>
<tr>
<td><img src="docs/images/04-add-welding-mask.jpg" alt="新增 welding_mask 类别"></td>
<td><img src="docs/images/05-welding-raw.jpg" alt="焊接场景图像"></td>
</tr>
</table>

**3. VLM 批量预标注，人工只做审核。** 用 Ultralytics VLM1 4B 按 13 个类别名直接检测，不需要示例图像。84 张焊接图自动添加 561 条标注，费用 0 美元。人工的工作从"逐张拉框"变成了"逐张审核"。

<table>
<tr>
<td><img src="docs/images/06-vlm-prelabel.jpg" alt="单张图片 VLM 预标注"></td>
<td><img src="docs/images/07-batch-dialog.jpg" alt="批量标注确认"></td>
</tr>
</table>

**4. 云端训练。** 最终数据集 1,216 张图片、16,320 条标注。基础模型 `yolo26n`，200 轮，图像尺寸 640，RTX PRO 4000 约 11 分钟，预估费用 0.10 美元。选 n 规格是因为要在端侧同时跑多路视频流，推理速度比模型容量更重要。

<table>
<tr>
<td width="40%"><img src="docs/images/09-class-table.jpg" alt="13 个类别的标注统计"></td>
<td><img src="docs/images/10-train-dialog.jpg" alt="训练配置"></td>
</tr>
</table>

## 不只是工地

仓库巡检、产线质检、园区安防，只要是"需要实时、但更需要告警准确"的场景，都可以沿用同样的结构：**小模型在端侧跑每一帧，大模型在云端只看关键帧。**

## 文件

```
├── app.py              # 后端：Flask + YOLO 推理 + VLM 复核
├── static/index.html   # 监控大屏页面
├── ppe.torchscript     # PPE 检测模型（YOLO26n，13 类）
├── examples/           # 3 段演示视频（1.mp4 2.mp4 3.mp4）
└── docs/images/        # README 配图
```

## License

[AGPL-3.0](LICENSE)，与 Ultralytics 保持一致。
