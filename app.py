import gradio as gr
import torch
import torchvision
from torchvision.io import read_image
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.utils import draw_bounding_boxes
from torchvision.transforms.functional import to_pil_image

det_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
det_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=det_weights).eval()
fashion_classes = [1, 27, 28, 31, 32, 33]

def detect_with_threshold(img_path, threshold):
    img = read_image(img_path)
    with torch.no_grad():
        det_out = det_model([det_weights.transforms()(img)])[0]

    keep = [i for i, l in enumerate(det_out["labels"])
            if det_out["scores"][i] > threshold and l.item() in fashion_classes]

    if keep:
        boxes = det_out["boxes"][keep]
        labels = [det_weights.meta["categories"][det_out["labels"][i].item()] for i in keep]
        img_boxes = draw_bounding_boxes(img, boxes, labels=labels, colors="red", width=4)
    else:
        img_boxes = img

    return to_pil_image(img_boxes)

demo = gr.Interface(
    fn=detect_with_threshold,
    inputs=[
        gr.Image(type="filepath", label="上传时尚图片"),
        gr.Slider(0.1, 0.95, value=0.5, step=0.05, label="置信度阈值")
    ],
    outputs=gr.Image(label="检测结果"),
    title="时尚图像检测阈值对比演示",
    description="拖动滑块调整置信度阈值，观察检测框数量变化"
)

demo.launch()
