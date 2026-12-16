# 时尚图像服装检测与解析演示系统

## 1. 项目说明
基于 PyTorch 预训练 Faster R-CNN 与 DeepLabV3，实现时尚图像目标检测、语义分割与阈值对比演示。

## 2. 数据来源与标注
测试图片为公开街拍图人工筛选 4 张，存放于 `data/`。使用 LabelMe 标注 person、backpack、handbag、hat 等类别，标注文件为 JSON，存放于 `annotations/`。训练数据为 MS COCO 预训练权重，未重新训练。

## 3. 运行环境
- Python 3.11.9
- PyTorch, Torchvision, Gradio, OpenCV, Pillow, NumPy, Matplotlib

## 4. 安装依赖
```bash
pip install -r requirements.txt
```

## 5. 使用步骤
1. 批量阈值对比：
```bash
python main.py
```
2. 网页实时阈值对比：
```bash
python app.py
```
浏览器打开 `http://127.0.0.1:7860`。

## 6. 结果截图

### 阈值 0.1 检测结果
![阈值0.1](results/th_0.1_test1.png)

### 阈值 0.5 检测结果
![阈值0.5](results/th_0.5_test1.png)

### 阈值 0.9 检测结果
![阈值0.9](results/th_0.9_test1.png)

## 7. 项目仓库
GitHub: https://github.com/kiki11-afk/Fashion-Detection-Demo
