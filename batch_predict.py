import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

class_names = ['cardboard（纸板）', 'glass（玻璃）', 'metal（金属）',
               'paper（纸张）',    'plastic（塑料）', 'trash（其他）']

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

test_cases = [
    ('Garbage classification/cardboard/cardboard141.jpg', 'cardboard（纸板）'),
    ('Garbage classification/glass/glass128.jpg',         'glass（玻璃）'),
    ('Garbage classification/metal/metal123.jpg',         'metal（金属）'),
    ('Garbage classification/paper/paper109.jpg',         'paper（纸张）'),
    ('Garbage classification/plastic/plastic139.jpg',     'plastic（塑料）'),
    ('Garbage classification/trash/trash106.jpg',         'trash（其他）'),
]

for img_path, true_label in test_cases:
    img = Image.open(img_path).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred  = probs.argmax().item()

    correct = 'OK' if class_names[pred] == true_label else 'WRONG'
    print(f"[{correct}] real: {true_label:20s}  pred: {class_names[pred]:20s}  conf: {probs[pred]:.2%}")

    # Save result image
    category = img_path.split('/')[1]
    out_name = f"result_{category}.png"
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.imshow(img)
    ax.axis('off')
    color = 'green' if class_names[pred] == true_label else 'red'
    ax.set_title(f"真实：{true_label}\n预测：{class_names[pred]}\n置信度：{probs[pred]:.2%}",
                 fontsize=9, color=color)
    plt.tight_layout()
    plt.savefig(out_name, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  → 已保存 {out_name}")
