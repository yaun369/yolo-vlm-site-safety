# 工地安全监控 Demo：端侧 YOLO + 云端 VLM 二次复核

3 段工地视频模拟 3 路监控摄像头。`ppe.torchscript`（YOLO26n）在本机逐帧检测；某一路连续 3 帧检出 `no_helmet` / `no_gloves`，就把这一帧上传 Ultralytics VLM 复核。VLM 在同一位置检出违规目标才告警，检出安全帽、焊接面罩、手套等防护装备则判为 YOLO 误报并过滤。

## 运行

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

## 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--vlm-model` | `vlm-4b` | 可换 `vlm-2b` |
| `--conf` | 0.4 | YOLO 置信度阈值 |
| `--confirm-frames` | 3 | 连续多少帧检出才送检 |
| `--cooldown` | 8 | 同一路摄像头两次送检的最小间隔（秒），控制 API 调用量 |
| `--cams` | 全部 | 只开部分摄像头，如 `CAM-01,CAM-02` |

送检提示词和判定规则在 `app.py` 顶部的 `TRIGGERS`，摄像头名称、区域在 `CAMERAS`。

## 页面操作

- 点击下方小画面，或按数字键 `1` `2` `3`，切换主画面
- 点击复核卡片里的图片，查看整帧对比；按 `Esc` 关闭

## 输出

每次送检都保存到 `output/events/`：

- `*_raw.jpg`：原始帧
- `*_yolo.jpg`、`*_vlm.jpg`：整帧检测结果
- `*_crop.jpg`：卡片上的局部图
- `*_vlm.json`：VLM 原始返回
- `events.jsonl`：所有复核记录

## 文件

- `app.py`：后端（Flask + YOLO 推理 + VLM 复核）
- `static/index.html`：监控大屏页面
- `ppe.torchscript`：PPE 检测模型（YOLO26n）
- `examples/`：3 段演示视频（`1.mp4` `2.mp4` `3.mp4`）

## License

[AGPL-3.0](LICENSE)，与 Ultralytics 保持一致。
