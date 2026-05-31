import torch
import torchvision.transforms as transforms
from PIL import Image
import sys
import json
from models.cnn_model import NeuralEyeCNN

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

def load_model():
    model = NeuralEyeCNN(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load('saved_models/neuraleye_best.pth', map_location=DEVICE))
    model.eval()
    return model

def predict(image_path):
    model = load_model()
    img = Image.open(image_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top5 = torch.topk(probs, 5)

    results = []
    for prob, idx in zip(top5.values, top5.indices):
        results.append({
            'class': CLASSES[idx.item()],
            'confidence': round(prob.item() * 100, 2)
        })

    return results

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 predict.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    results = predict(image_path)

    print(f"\nPredictions for: {image_path}")
    print("-" * 40)
    for i, r in enumerate(results):
        bar = '█' * int(r['confidence'] / 5)
        print(f"{i+1}. {r['class']:12} {r['confidence']:6.2f}% {bar}")
