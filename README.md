cat > ~/Documents/Projects/NeuralEye/README.md << 'ENDOFFILE'
# NeuralEye — Deep Learning Image Classifier

A deep learning CNN image classifier built with PyTorch. Trained on CIFAR-10 dataset achieving ~79% accuracy. Includes a Flask web UI for real-time image classification.

## Features
- Custom CNN architecture with BatchNorm and Dropout
- Trained on CIFAR-10 (10 classes, 60,000 images)
- Real-time image classification via Flask web UI
- Training loss/accuracy visualization
- Top-5 predictions with confidence scores
- Drag & drop image upload

## Tech Stack
- PyTorch — CNN model
- torchvision — dataset & transforms
- NumPy, Matplotlib — data processing & visualization
- scikit-learn — evaluation metrics
- Flask — web interface

## Classes
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## 🚀 Setup & Run

### 1. Clone
```bash
git clone https://github.com/compiledbyutkarsh/NeuralEye.git
cd NeuralEye
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python3 train.py
```

### 4. Run the web app
```bash
python3 app.py
```

### 5. Open
```bash
http://localhost:8080
```

## Model Architecture
- 3 Convolutional blocks (Conv2d + BatchNorm + ReLU + MaxPool + Dropout)
- Fully connected layers (512 -> 256 -> 10)
- Optimizer: Adam with weight decay
- Scheduler: CosineAnnealingLR

Built by compiledbyutkarsh
