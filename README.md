# Universal OCR

基于 [ddddocr](https://github.com/sml2h3/ddddocr) 的验证码识别 HTTP 服务，支持文字识别、字符集限定、颜色过滤、图像预处理、目标检测与滑块匹配。

## 安装

需要 Python 3.9+。

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`pip install ddddocr` 会自带识别模型；`models/` 目录附带了 `common_det.onnx`、`common_old.onnx` 备份，默认识别模型 `common.onnx`（约 54 MB，超过网页单文件 25 MB 上限）放在 [Releases v1.0.0](https://github.com/tszqaz/universal-ocr/releases/tag/v1.0.0) 的附件里。需要离线替换时，把模型文件复制到 `venv/lib/python3.x/site-packages/ddddocr/` 即可。

## 启动

```bash
python app.py
# 或
bash start.sh
```

默认监听 `0.0.0.0:5050`。

## 接口

| 接口 | 功能 |
|---|---|
| `POST /ocr` | 接收裸二进制图片流，返回识别文本；支持 query 参数 |
| `POST /ocr/json` | JSON `{image: base64, ...}`，返回结构化结果 |
| `POST /det` | 目标检测，返回 bboxes |
| `POST /slide` | 滑块匹配（target + background） |
| `POST /slide/compare` | 滑块缺口对比（OpenCV 模板匹配） |
| `GET /health` | 健康检查 |
| `GET /` | 服务信息 |

## `/ocr` 可选参数

| 参数 | 说明 |
|---|---|
| `range` | 限定字符集，如 `0123456789` |
| `color` | 颜色过滤：red / blue / green / yellow / black / white |
| `preprocess` | 图像预处理，逗号分隔：grayscale / binary / otsu / contrast / sharpen / denoise / invert / resize:N |
| `threshold` | 二值化阈值，默认 128 |
| `probability` | 置 1 返回文本与每字符置信度 |
| `png_fix` | 置 1 修复透明黑底 PNG |
| `old` / `beta` | 置 1 切换旧模型 / beta 模型 |

## 调用示例

```python
import requests

img = open('captcha.png', 'rb').read()

# 基础识别
r = requests.post('http://127.0.0.1:5050/ocr', data=img, timeout=5)
print(r.text)

# 只识别数字
r = requests.post('http://127.0.0.1:5050/ocr?range=0123456789', data=img, timeout=5)
print(r.text)

# 颜色过滤 + 预处理 + 置信度
r = requests.post(
    'http://127.0.0.1:5050/ocr?color=red&preprocess=grayscale,contrast&probability=1',
    data=img, timeout=5
)
print(r.json())
```

JSON 方式：

```python
import base64, requests
b64 = base64.b64encode(open('captcha.png', 'rb').read()).decode()
r = requests.post('http://127.0.0.1:5050/ocr/json', json={'image': b64}, timeout=5)
print(r.json())
```

## 依赖

见 `requirements.txt`。
