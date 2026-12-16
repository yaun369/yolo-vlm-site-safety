#!/usr/bin/env python
"""
工地安全监控 Demo
  端侧：Ultralytics YOLO（ppe.torchscript）逐帧实时检测 3 路模拟监控视频
  云端：检测到「未佩戴安全帽 / 未佩戴手套」的画面帧，单帧上传 Ultralytics VLM 二次复核
  页面：Flask 提供 MJPEG 视频流 + 状态接口，static/index.html 渲染监控大屏

运行：
  export ULTRALYTICS_API_KEY=xxxx        # 或写进同目录 .env：ULTRALYTICS_API_KEY=xxxx
  .venv/bin/python app.py                # 浏览器打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from flask import Flask, Response, abort, jsonify, send_from_directory

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
OUTPUT = ROOT / "output" / "events"

# ---------------------------------------------------------------- 配置 ----
CAMERAS = [
    {"id": "CAM-01", "zone": "钢构打磨区", "src": "examples/3.mp4"},
    {"id": "CAM-02", "zone": "厂房焊接区", "src": "examples/2.mp4"},
    {"id": "CAM-03", "zone": "施工区域", "src": "examples/1.mp4"},
]

# YOLO 触发类别 → VLM 复核规则
#   violation：VLM 在同一位置检出这些目标 → 确认违规，触发告警
#   compliant：VLM 在同一位置检出这些防护装备 → 判定 YOLO 误报，过滤
#   两类都检出时按安全优先，确认违规
TRIGGERS = {
    "no_helmet": {
        "label": "未佩戴安全帽",
        "violation": ["person without helmet"],
        "compliant": ["helmet", "welding mask"],
    },
    "no_gloves": {
        "label": "未佩戴手套",
        "violation": ["bare hand"],
        "compliant": ["gloves"],
    },
}

# 监控画面上不画的类别（仍参与统计），避免画面过于杂乱
HIDDEN_ON_STREAM = {"boots", "no_boots", "goggles", "no_goggle", "no_vest"}

PPE_OK = {"helmet", "gloves", "vest", "boots", "goggles", "welding_mask"}

# BGR
C_RED = (68, 68, 239)
C_GREEN = (94, 197, 34)
C_BLUE = (250, 165, 96)
C_AMBER = (36, 191, 251)
C_WHITE = (240, 240, 240)

PROC_W, PROC_H = 1920, 1080  # 处理与送检分辨率（源视频 4K，先转 1080p 代理）
STREAM_W = 1280  # 推流宽度


def norm(name: str) -> str:
    return name.lower().replace("_", " ").replace("-", " ").strip()


def color_for(name: str) -> tuple:
    if name in TRIGGERS:
        return C_RED
    if name in PPE_OK:
        return C_GREEN
    if name == "Person":
        return C_BLUE
    if name.startswith("no_"):
        return C_AMBER
    return C_AMBER


def draw_box(img, box, label, color, scale=1.0, thick=2):
    x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
    if not label:
        return
    fs = 0.5 if img.shape[1] <= 1400 else 0.7
    (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    ty = y1 - 4 if y1 - th - 8 > 0 else y1 + th + 6
    cv2.rectangle(img, (x1 - 1, ty - th - 4), (x1 + tw + 8, ty + bl - 1), color, -1)
    cv2.putText(img, label, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), 1, cv2.LINE_AA)


def overlap(a, b) -> float:
    """交集 / 较小框面积：头部框落在人体框里也能算命中"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def crop_region(boxes, w, h, aspect=4 / 3, pad=2.4, min_h=380):
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ch = max(min_h, (y2 - y1) * pad, (x2 - x1) * pad / aspect)
    ch = min(ch, h)
    cw = min(ch * aspect, w)
    ch = cw / aspect
    l = int(min(max(cx - cw / 2, 0), w - cw)); t = int(min(max(cy - ch / 2, 0), h - ch))
    return l, t, int(l + cw), int(t + ch)


def render(frame, items, region=None, out=(640, 480)):
    """items: [(box, label, color, thick)]；给了 region 就先裁剪缩放再画框，保证卡片里标签清晰"""
    if region is None:
        img = frame.copy()
        for box, label, color, thick in items:
            draw_box(img, box, label, color, 1, thick)
        return img
    l, t, r, b = region
    s = out[0] / (r - l)
    img = cv2.resize(frame[t:b, l:r], out, interpolation=cv2.INTER_AREA)
    for box, label, color, thick in items:
        draw_box(img, [box[0] - l, box[1] - t, box[2] - l, box[3] - t], label, color, s, thick)
    return img


def save_jpg(path: Path, img, q=88):
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, q])


# ---------------------------------------------------------------- 状态 ----
class Hub:
    def __init__(self):
        self.lock = threading.Lock()
        self.events: list[dict] = []
        self.ids = itertools.count(1)
        self.stats = {"frames": 0, "uploaded": 0, "confirmed": 0, "rejected": 0, "unverified": 0}
        self.vlm_q: queue.Queue = queue.Queue(maxsize=6)

    def bump(self, key, n=1):
        with self.lock:
            self.stats[key] += n


HUB = Hub()


# ---------------------------------------------------------------- 端侧 YOLO ----
def ensure_proxy(src: Path) -> Path:
    """4K 源视频解码太慢，首次运行转成 1080p 代理，缓存到 .cache/"""
    CACHE.mkdir(exist_ok=True)
    dst = CACHE / f"{src.stem}_1080p.mp4"
    if not dst.exists():
        print(f"[proxy] {src.name} → {dst.name}")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"scale={PROC_W}:{PROC_H}",
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(dst)],
            check=True,
        )
    return dst


class Camera(threading.Thread):
    def __init__(self, cfg, args):
        super().__init__(daemon=True)
        self.id, self.zone = cfg["id"], cfg["zone"]
        self.path = ensure_proxy(ROOT / cfg["src"])
        self.args = args
        from ultralytics import YOLO

        self.model = YOLO(str(ROOT / args.model), task="detect")
        self.names = self.model.names
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.seq = 0
        self.fps = 0.0
        self.infer_ms = 0.0
        self.counts: dict[str, int] = {}
        self.suspect: list[str] = []
        self.streak = {k: 0 for k in TRIGGERS}
        self.last_sent = 0.0

    def run(self):
        cap = cv2.VideoCapture(str(self.path))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 25
        t0, idx, last = time.monotonic(), 0, time.monotonic()
        while True:
            target = int((time.monotonic() - t0) * vfps)
            while idx < target:  # 推理跟不上时丢帧，保持实时
                if not cap.grab():
                    break
                idx += 1
            ok, frame = cap.read()
            if not ok:  # 循环播放
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                t0, idx = time.monotonic(), 0
                self.streak = {k: 0 for k in TRIGGERS}
                continue
            idx += 1
            ahead = idx / vfps - (time.monotonic() - t0)
            if ahead > 0:
                time.sleep(ahead)
            self.process(frame, idx / vfps)
            now = time.monotonic()
            self.fps = 0.9 * self.fps + 0.1 * (1 / max(now - last, 1e-3)) if self.fps else 1 / max(now - last, 1e-3)
            last = now

    def process(self, frame, video_t):
        t = time.perf_counter()
        r = self.model.predict(frame, conf=self.args.conf, imgsz=self.args.imgsz, verbose=False)[0]
        ms = (time.perf_counter() - t) * 1000
        self.infer_ms = 0.85 * self.infer_ms + 0.15 * ms if self.infer_ms else ms
        HUB.bump("frames")

        dets = []
        for xyxy, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            dets.append({"name": self.names[int(k)], "conf": round(c, 2), "box": [round(v, 1) for v in xyxy]})
        counts: dict[str, int] = {}
        for d in dets:
            counts[d["name"]] = counts.get(d["name"], 0) + 1
        self.counts = counts

        # 推流画面
        s = STREAM_W / frame.shape[1]
        view = cv2.resize(frame, (STREAM_W, int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
        for d in sorted(dets, key=lambda d: d["name"] in TRIGGERS):
            if d["name"] in HIDDEN_ON_STREAM:
                continue
            thick = 1 if d["name"] == "Person" else 2
            draw_box(view, d["box"], f'{d["name"]} {d["conf"]:.2f}', color_for(d["name"]), s, thick)
        ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.cond:
            self.jpeg, self.seq = buf.tobytes(), self.seq + 1
            self.cond.notify_all()

        # 违规判定：连续 N 帧检出 + 冷却时间，才把这一帧送 VLM
        hits = {k: [d for d in dets if d["name"] == k] for k in TRIGGERS}
        for k, v in hits.items():
            self.streak[k] = self.streak[k] + 1 if v else 0
        self.suspect = [k for k, v in hits.items() if v]
        ready = [k for k in TRIGGERS if self.streak[k] >= self.args.confirm_frames]
        now = time.monotonic()
        if ready and now - self.last_sent >= self.args.cooldown:
            self.last_sent = now
            self.emit(frame, dets, [d for k in ready for d in hits[k]], video_t)

    def emit(self, frame, dets, triggers, video_t):
        eid = f"{datetime.now():%Y%m%d-%H%M%S}-{next(HUB.ids):03d}"
        h, w = frame.shape[:2]
        region = crop_region([d["box"] for d in triggers], w, h)

        items = [(d["box"], f'{d["name"]} {d["conf"]:.2f}', color_for(d["name"]), 2) for d in dets
                 if d["name"] not in HIDDEN_ON_STREAM and d["name"] != "Person" and d["name"] not in TRIGGERS]
        items += [(d["box"], f'{d["name"]} {d["conf"]:.2f}', C_RED, 3) for d in triggers]

        save_jpg(OUTPUT / f"{eid}_raw.jpg", frame, 92)
        save_jpg(OUTPUT / f"{eid}_yolo.jpg", render(frame, items))
        save_jpg(OUTPUT / f"{eid}_yolo_crop.jpg", render(frame, items, region))

        ev = {
            "id": eid,
            "cam": self.id,
            "zone": self.zone,
            "time": datetime.now().strftime("%H:%M:%S"),
            "video_t": round(video_t, 2),
            "triggers": [{"name": d["name"], "label": TRIGGERS[d["name"]]["label"], "conf": d["conf"], "box": d["box"]} for d in triggers],
            "yolo_ms": round(self.infer_ms, 1),
            "status": "queued",
            "crop": region,
            "size": [w, h],
            "vlm": None,
        }
        with HUB.lock:
            HUB.events.insert(0, ev)
            del HUB.events[60:]
        try:
            HUB.vlm_q.put_nowait((ev, frame))
        except queue.Full:
            ev["status"], ev["message"] = "dropped", "复核队列已满，跳过"

    def frames(self):
        seq = -1
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.seq != seq, timeout=2)
                if self.jpeg is None or self.seq == seq:
                    continue
                jpeg, seq = self.jpeg, self.seq
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"


# ---------------------------------------------------------------- 云端 VLM ----
def parse_vlm(data: dict, sent_w: int, sent_h: int) -> list[dict]:
    img = (data.get("images") or [{}])[0]
    sx = sy = 1.0
    shape = img.get("shape")
    if shape and len(shape) == 2 and shape[0] and shape[1] and (shape[0], shape[1]) != (sent_h, sent_w):
        sy, sx = sent_h / shape[0], sent_w / shape[1]
    out = []
    for r in img.get("results", []):
        b = r.get("box") or {}
        if not {"x1", "y1", "x2", "y2"} <= b.keys():
            continue
        out.append({
            "name": r.get("name", str(r.get("class"))),
            "conf": r.get("confidence"),
            "box": [b["x1"] * sx, b["y1"] * sy, b["x2"] * sx, b["y2"] * sy],
        })
    return out


def judge(ev, vdets):
    """逐个 YOLO 触发框，看 VLM 在同一位置检出了什么"""
    verdicts = []
    for t in ev["triggers"]:
        rule = TRIGGERS[t["name"]]
        vio = {norm(x) for x in rule["violation"]}
        ppe = {norm(x) for x in rule["compliant"]}
        near = [d for d in vdets if overlap(t["box"], d["box"]) >= 0.4]
        v_hit = [d["name"] for d in near if norm(d["name"]) in vio]
        p_hit = [d["name"] for d in near if norm(d["name"]) in ppe]
        if v_hit:
            verdicts.append({"trigger": t["name"], "result": "confirmed", "evidence": sorted(set(v_hit))})
        elif p_hit:
            verdicts.append({"trigger": t["name"], "result": "rejected", "evidence": sorted(set(p_hit))})
        else:
            verdicts.append({"trigger": t["name"], "result": "unverified", "evidence": []})
    rs = [v["result"] for v in verdicts]
    status = "confirmed" if "confirmed" in rs else "rejected" if all(r == "rejected" for r in rs) else "unverified"
    return status, verdicts


def vlm_worker(args):
    while True:
        ev, frame = HUB.vlm_q.get()
        try:
            review(ev, frame, args)
        except Exception as e:  # noqa: BLE001
            ev["status"], ev["message"] = "error", f"{type(e).__name__}: {e}"[:160]
            print(f"[vlm] {ev['id']} error: {e}")


def review(ev, frame, args):
    if not args.api_key:
        ev["status"], ev["message"] = "skipped", "未配置 API Key，未复核"
        return
    ev["status"] = "reviewing"
    classes = []
    for t in ev["triggers"]:
        for c in TRIGGERS[t["name"]]["violation"] + TRIGGERS[t["name"]]["compliant"]:
            if c not in classes:
                classes.append(c)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    h, w = frame.shape[:2]
    HUB.bump("uploaded")
    t0 = time.perf_counter()
    resp = requests.post(
        args.api_url,
        headers={"Authorization": f"Bearer {args.api_key}"},
        data={"model": args.vlm_model, "classes": classes},
        files={"file": (f"{ev['id']}.jpg", buf.tobytes(), "image/jpeg")},
        timeout=args.timeout,
    )
    rtt = (time.perf_counter() - t0) * 1000
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code} {resp.text[:120]}")
    data = resp.json()
    (OUTPUT / f"{ev['id']}_vlm.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    vdets = parse_vlm(data, w, h)
    status, verdicts = judge(ev, vdets)

    vio_all = {norm(c) for t in ev["triggers"] for c in TRIGGERS[t["name"]]["violation"]}
    ppe_all = {norm(c) for t in ev["triggers"] for c in TRIGGERS[t["name"]]["compliant"]}
    items = []
    for d in vdets:
        n = norm(d["name"])
        items.append((d["box"], d["name"], C_RED if n in vio_all else C_GREEN if n in ppe_all else C_BLUE, 3))
    save_jpg(OUTPUT / f"{ev['id']}_vlm.jpg", render(frame, items))
    save_jpg(OUTPUT / f"{ev['id']}_vlm_crop.jpg", render(frame, items, ev["crop"]))

    img = (data.get("images") or [{}])[0]
    ev["vlm"] = {
        "model": (data.get("metadata") or {}).get("model", args.vlm_model),
        "classes": classes,
        "detections": [{"name": d["name"], "box": [round(v, 1) for v in d["box"]]} for d in vdets],
        "verdicts": verdicts,
        "infer_ms": round((img.get("speed") or {}).get("inference", 0), 1),
        "rtt_ms": round(rtt),
    }
    ev["status"] = status
    HUB.bump(status)
    with open(OUTPUT / "events.jsonl", "a") as f:
        f.write(json.dumps({k: v for k, v in ev.items()}, ensure_ascii=False) + "\n")
    print(f"[vlm] {ev['cam']} {ev['id']} → {status} {verdicts} ({rtt:.0f} ms)")


# ---------------------------------------------------------------- Web ----
def create_app(cams: list[Camera], args) -> Flask:
    app = Flask(__name__, static_folder=None)
    by_id = {c.id: c for c in cams}

    @app.get("/")
    def index():
        return send_from_directory(ROOT / "static", "index.html")

    @app.get("/static/<path:p>")
    def static_files(p):
        return send_from_directory(ROOT / "static", p)

    @app.get("/stream/<cid>")
    def stream(cid):
        cam = by_id.get(cid) or abort(404)
        return Response(cam.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/snap/<path:name>")
    def snap(name):
        return send_from_directory(OUTPUT, name, max_age=3600)

    @app.get("/api/state")
    def state():
        with HUB.lock:
            events = [{k: v for k, v in e.items()} for e in HUB.events[:30]]
            stats = dict(HUB.stats)
        return jsonify({
            "config": {
                "yolo": args.model_label,
                "vlm_model": args.vlm_model,
                "has_key": bool(args.api_key),
                "triggers": {k: v["label"] for k, v in TRIGGERS.items()},
                "confirm_frames": args.confirm_frames,
            },
            "cameras": [{
                "id": c.id, "zone": c.zone, "fps": round(c.fps, 1), "infer_ms": round(c.infer_ms, 1),
                "counts": c.counts, "suspect": c.suspect,
            } for c in cams],
            "stats": stats,
            "events": events,
            "queue": HUB.vlm_q.qsize(),
        })

    return app


def load_dotenv():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    load_dotenv()
    p = argparse.ArgumentParser(description="工地安全监控：端侧 YOLO + 云端 VLM 二次复核")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="ppe.torchscript")
    p.add_argument("--conf", type=float, default=0.4, help="YOLO 置信度阈值")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--confirm-frames", type=int, default=3, help="连续多少帧检出违规才送检")
    p.add_argument("--cooldown", type=float, default=8.0, help="同一路摄像头两次送检的最小间隔（秒）")
    p.add_argument("--cams", default="", help="只开部分摄像头，如 CAM-01,CAM-02")
    p.add_argument("--vlm-model", default=os.environ.get("ULTRALYTICS_VLM_MODEL", "vlm-4b"))
    p.add_argument("--api-url", default="https://api.ultralytics.com/v1/predict")
    p.add_argument("--api-key", default=os.environ.get("ULTRALYTICS_API_KEY", ""))
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--threads", type=int, default=0, help="torch CPU 线程数，0 为默认")
    args = p.parse_args()
    args.model_label = "YOLO26n"

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    want = {c.strip() for c in args.cams.split(",") if c.strip()}
    cams = [Camera(c, args) for c in CAMERAS if not want or c["id"] in want]
    for c in cams:
        c.start()
    for _ in range(2):
        threading.Thread(target=vlm_worker, args=(args,), daemon=True).start()

    print(f"[app] {len(cams)} 路摄像头 · VLM {args.vlm_model} · API Key {'已配置' if args.api_key else '未配置（只跑端侧）'}")
    print(f"[app] http://{args.host}:{args.port}")
    create_app(cams, args).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
