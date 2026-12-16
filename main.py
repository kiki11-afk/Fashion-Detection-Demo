import os
import glob
import torch
import torchvision
from torchvision.io import read_image
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
from torchvision.transforms.functional import to_pil_image

# 1. 加载预训练模型
print("正在加载模型...")
det_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
det_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=det_weights).eval()

seg_weights = DeepLabV3_ResNet50_Weights.DEFAULT
seg_model = deeplabv3_resnet50(weights=seg_weights).eval()

# 2. 服装相关类别白名单：person, backpack, umbrella, handbag, tie, suitcase
fashion_classes = [1, 27, 28, 31, 32, 33]
thresholds = [0.1, 0.5, 0.9]

os.makedirs("results", exist_ok=True)

# 3. 批量处理 data/ 下所有图片
img_paths = sorted(glob.glob("data/*.jpg") + glob.glob("data/*.jpeg") + glob.glob("data/*.png"))

if not img_paths:
    print("data/ 目录下没有找到图片，请检查路径！")

for img_path in img_paths:
    print(f"\n正在处理: {img_path}")
    img = read_image(img_path)

    # 目标检测
    with torch.no_grad():
        det_out = det_model([det_weights.transforms()(img)])[0]

    # 语义分割
    with torch.no_grad():
        seg_out = seg_model(seg_weights.transforms()(img).unsqueeze(0))["out"]

    mask = seg_out.argmax(1).squeeze(0)
    mask = torch.nn.functional.interpolate(
        mask.float().unsqueeze(0).unsqueeze(0),
        size=img.shape[1:],
        mode="nearest"
    ).squeeze(0) == 15  # person 类别

    name = os.path.basename(img_path)

    # 三档阈值对比
    for th in thresholds:
        keep = [
            i for i, l in enumerate(det_out["labels"])
            if det_out["scores"][i] > th and l.item() in fashion_classes
        ]

        if keep:
            boxes = det_out["boxes"][keep]
            labels = [det_weights.meta["categories"][det_out["labels"][i].item()] for i in keep]
            img_boxes = draw_bounding_boxes(img, boxes, labels=labels, colors="red", width=4)
        else:
            img_boxes = img

        img_masks = draw_segmentation_masks(img_boxes, mask, alpha=0.5, colors="blue")
        out_path = os.path.join("results", f"th_{th}_{name}")
        to_pil_image(img_masks).save(out_path)
        print(f"  阈值 {th} 完成: {out_path}")

print("\n全部处理完成！结果保存在 results/ 目录下。")
