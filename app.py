import os
import json
import torch
import torchvision.transforms as transforms
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from PIL import Image
from models.cnn_model import NeuralEyeCNN

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

model = None

def load_model():
    global model
    if model is None:
        m = NeuralEyeCNN(num_classes=10).to(DEVICE)
        m.load_state_dict(torch.load('saved_models/neuraleye_best.pth', map_location=DEVICE))
        m.eval()
        model = m
    return model

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(path)

    try:
        m = load_model()
        img = Image.open(path).convert('RGB')
        tensor = transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = m(tensor)
            probs = torch.softmax(outputs, dim=1)[0]
            top5 = torch.topk(probs, 5)

        results = []
        for prob, idx in zip(top5.values, top5.indices):
            results.append({
                'class': CLASSES[idx.item()],
                'confidence': round(prob.item() * 100, 2)
            })

        return jsonify({
            'predictions': results,
            'image_url': f'/static/uploads/{file.filename}'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats')
def stats():
    try:
        with open('saved_models/history.json') as f:
            history = json.load(f)
        return jsonify(history)
    except:
        return jsonify({'error': 'Train the model first'}), 404

if __name__ == '__main__':
    print("NeuralEye starting...")
    print("Open http://localhost:5000")
    app.run(debug=False, port=8080)
