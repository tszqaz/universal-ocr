#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Universal OCR 服务"""
import base64
import json
import threading
import time
from io import BytesIO

import cv2
import numpy as np
from flask import Flask, request, jsonify, Response
from PIL import Image
import ddddocr

app = Flask(__name__)

_lock = threading.Lock()
_models = {}


def get_model(name, **kwargs):
    """按名称缓存模型实例"""
    with _lock:
        if name not in _models:
            _models[name] = ddddocr.DdddOcr(show_ad=False, **kwargs)
        return _models[name]


ocr = ddddocr.DdddOcr(show_ad=False)
_models["ocr"] = ocr
_ranged_lock = threading.Lock()


def flag(v):
    """把 query 参数转成 bool"""
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def to_bytes(data):
    """兼容裸二进制 / base64 字符串"""
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        s = data.strip()
        # 去掉 data:image/...;base64, 前缀
        if "," in s and s.lower().startswith("data:image"):
            s = s.split(",", 1)[1]
        try:
            return base64.b64decode(s)
        except Exception:
            return s.encode("utf-8")
    raise ValueError("不支持的图片数据类型")


def decode_image(img_bytes):
    """二进制 -> OpenCV BGR ndarray"""
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        pil = Image.open(BytesIO(img_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


COLOR_RANGES = {
    "red":   [[(0, 80, 80), (10, 255, 255)], [(170, 80, 80), (180, 255, 255)]],
    "blue":  [[(90, 60, 60), (130, 255, 255)]],
    "green": [[(35, 60, 60), (85, 255, 255)]],
    "yellow": [[(15, 60, 60), (35, 255, 255)]],
    "black": [[(0, 0, 0), (180, 255, 60)]],
    "white": [[(0, 0, 180), (180, 60, 255)]],
}


def color_filter(img, color):
    """保留指定颜色，其余置白"""
    color = color.lower()
    if color not in COLOR_RANGES:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ranges = COLOR_RANGES[color]
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    if color == "black":
        mask = cv2.bitwise_not(mask)
    out = img.copy()
    out[mask == 0] = (255, 255, 255)
    return out


def preprocess_image(img, ops=None, threshold=128):
    """图像预处理：灰度/二值化/对比度/锐化/放大/反色"""
    if not ops:
        return img
    out = img
    for op in ops:
        op = op.strip().lower()
        if op == "grayscale":
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        elif op == "binary" or op == "threshold":
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            _, bw = cv2.threshold(g, int(threshold), 255, cv2.THRESH_BINARY)
            out = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
        elif op == "otsu":
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            out = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
        elif op == "contrast":
            out = cv2.convertScaleAbs(out, alpha=1.6, beta=-40)
        elif op == "sharpen":
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            out = cv2.filter2D(out, -1, kernel)
        elif op == "denoise":
            out = cv2.fastNlMeansDenoisingColored(out, None, 10, 10, 7, 21)
        elif op == "invert":
            out = 255 - out
        elif op.startswith("resize"):
            try:
                scale = float(op.split(":")[1])
                out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            except Exception:
                pass
    return out


def encode_png(img):
    """OpenCV ndarray -> PNG bytes"""
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _prob_to_text(result):
    """把 ddddocr probability=True 的 dict 结果解码为 (文本, 每字符置信度)"""
    charsets = result.get("charsets", [])
    probs = result.get("probability", [])
    text = ""
    conf = []
    for step in probs:
        if not step:
            continue
        idx = int(np.argmax(step))
        ch = charsets[idx] if idx < len(charsets) else ""
        if ch:  # 跳过 CTC blank("")
            text += ch
            conf.append(round(float(step[idx]), 4))
    return text, conf


def do_ocr(img_bytes, params=None):
    """核心识别，返回 (text, 详细信息或 None)"""
    params = params or {}
    png_fix = flag(params.get("png_fix", False))
    want_prob = flag(params.get("probability", False))
    charset = params.get("range") or params.get("charset") or ""
    color = params.get("color") or ""
    pre = params.get("preprocess") or ""
    threshold = params.get("threshold", 128)
    variant = params.get("model", "").lower()

    if color or pre:
        img = decode_image(img_bytes)
        if color:
            img = color_filter(img, color)
        if pre:
            img = preprocess_image(img, pre.split(","), threshold)
        img_bytes = encode_png(img)

    use_prob = want_prob or bool(charset)

    if charset:
        with _ranged_lock:
            eng = get_model("ocr_ranged")
            eng.set_ranges(charset)
            res = eng.classification(img_bytes, png_fix=png_fix, probability=True)
            eng.set_ranges("")
            text, conf = _prob_to_text(res)
    elif variant in ("old", "beta"):
        eng = get_model("ocr_" + variant, old=(variant == "old"), beta=(variant == "beta"))
        if use_prob:
            res = eng.classification(img_bytes, png_fix=png_fix, probability=True)
            text, conf = _prob_to_text(res)
        else:
            text, conf = eng.classification(img_bytes, png_fix=png_fix), None
    else:
        if use_prob:
            res = ocr.classification(img_bytes, png_fix=png_fix, probability=True)
            text, conf = _prob_to_text(res)
        else:
            text, conf = ocr.classification(img_bytes, png_fix=png_fix), None

    if want_prob:
        return text, {"confidence": conf}
    return text, None


def parse_params():
    """从 query / JSON / 表单汇总参数"""
    p = {}
    if request.args:
        p.update(request.args.to_dict())
    if request.is_json:
        body = request.get_json(silent=True) or {}
        p.update({k: v for k, v in body.items() if k != "image"})
    elif (request.content_type or "").lower().startswith("multipart/form-data"):
        try:
            p.update(request.form.to_dict())
        except Exception:
            pass
    return p


def get_image_bytes():
    """取图片数据"""
    if request.is_json:
        body = request.get_json(silent=True) or {}
        return to_bytes(body.get("image", ""))
    ct = (request.content_type or "").lower()
    if "multipart/form-data" in ct and request.files:
        for f in request.files.values():
            return to_bytes(f.read())
    raw = request.get_data(cache=True, as_text=False)
    return to_bytes(raw)


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "service": "Universal_OCR",
        "engine": "ddddocr 1.5.6",
        "status": "running",
        "endpoints": {
            "GET  /health": "健康检查",
            "POST /ocr": "裸二进制图片 -> 纯文本",
            "POST /ocr/json": "JSON base64 -> 结构化结果",
            "POST /det": "目标检测，返回 bboxes",
            "POST /slide": "滑块匹配（target + background）",
            "POST /slide/compare": "滑块对比找缺口",
        },
        "ocr_optional_query": ["png_fix", "probability", "range", "old", "beta", "color", "preprocess", "threshold"],
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "engine": "ddddocr 1.5.6",
        "loaded_models": sorted(_models.keys()),
        "timestamp": int(time.time()),
    })


@app.route("/ocr", methods=["POST"])
def get_ocr():
    """裸二进制 -> 纯文本"""
    try:
        img_bytes = get_image_bytes()
        if not img_bytes:
            return "No data", 400
        params = parse_params()
        text, prob = do_ocr(img_bytes, params)
        if flag(params.get("probability", False)) and prob is not None:
            return jsonify({"text": text, "confidence": prob["confidence"]})
        return text
    except Exception as e:
        return str(e), 500


@app.route("/ocr/json", methods=["POST"])
def get_ocr_json():
    """结构化 OCR"""
    try:
        img_bytes = get_image_bytes()
        if not img_bytes:
            return jsonify({"success": False, "error": "No data"}), 400
        params = parse_params()
        text, prob = do_ocr(img_bytes, params)
        data = {"success": True, "text": text}
        if prob is not None:
            data["confidence"] = prob["confidence"]
        return jsonify(data)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/det", methods=["POST"])
def detect():
    """目标检测：返回 bboxes [[x1,y1,x2,y2], ...]"""
    try:
        img_bytes = get_image_bytes()
        if not img_bytes:
            return jsonify({"success": False, "error": "No data"}), 400
        params = parse_params()
        if params.get("color") or params.get("preprocess"):
            img = decode_image(img_bytes)
            if params.get("color"):
                img = color_filter(img, params["color"])
            if params.get("preprocess"):
                img = preprocess_image(img, params["preprocess"].split(","), params.get("threshold", 128))
            img_bytes = encode_png(img)
        det = get_model("det", det=True)
        boxes = det.detection(img_bytes)
        return jsonify({"success": True, "bboxes": boxes, "count": len(boxes)})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/slide", methods=["POST"])
def slide_match():
    """滑块匹配：target + background（base64 或二进制表单）"""
    try:
        params = parse_params()
        if request.is_json:
            body = request.get_json(silent=True) or {}
            target = to_bytes(body.get("target", body.get("target_image", "")))
            background = to_bytes(body.get("background", body.get("background_image", "")))
        elif request.files:
            target = to_bytes(request.files.get("target", request.files.get("target_image")).read())
            background = to_bytes(request.files.get("background", request.files.get("background_image")).read())
        else:
            return jsonify({"success": False, "error": "需要 target 和 background"}), 400
        if not target or not background:
            return jsonify({"success": False, "error": "需要 target 和 background"}), 400
        eng = get_model("slide", det=False, ocr=False)
        res = eng.slide_match(target, background, simple_target=flag(params.get("simple_target", False)))
        return jsonify({"success": True, "result": res})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/slide/compare", methods=["POST"])
def slide_compare():
    """滑块对比：两张图找缺口坐标"""
    try:
        if request.is_json:
            body = request.get_json(silent=True) or {}
            target = to_bytes(body.get("target", body.get("target_image", "")))
            background = to_bytes(body.get("background", body.get("background_image", "")))
        elif request.files:
            target = to_bytes(request.files.get("target", request.files.get("target_image")).read())
            background = to_bytes(request.files.get("background", request.files.get("background_image")).read())
        else:
            return jsonify({"success": False, "error": "需要 target 和 background"}), 400
        bg = decode_image(background)
        tp = decode_image(target)
        if tp.shape[0] > bg.shape[0] or tp.shape[1] > bg.shape[1]:
            return jsonify({"success": False, "error": "目标图不能大于背景图"}), 400
        tpl = cv2.cvtColor(tp, cv2.COLOR_BGR2GRAY)
        src = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        return jsonify({"success": True, "x": max_loc[0], "y": max_loc[1],
                        "confidence": round(float(max_val), 4)})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, threaded=True)
