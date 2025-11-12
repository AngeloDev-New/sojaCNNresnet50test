from flask import Flask, request, jsonify, render_template
import torch
from torchvision import transforms, models
from PIL import Image
import io
import uuid
import os

app = Flask(__name__)

# ===== Carrega modelo =====
classes = ['VE', 'VC', 'V1', 'V2', 'V3', 'V4']
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load('models/best_soja.pth', map_location='cpu', weights_only=False))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
@app.route('/process')
def process():
    return render_template('process.html')

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/save',methods=['POST'])
def save():
    try:
        file = request.files['file']
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        nome_arquivo = f"folder/{uuid.uuid4().hex}.jpg"
        img.save(nome_arquivo)
        return jsonify({'message':'imagen recebida'}),200
    except Exception as e:
        return jsonify({'Error':str(e)}),500

@app.route('/saveas',methods=['POST'])
def saveas():
    try:
        file = ...
    except Exception as e:
        return jsonify({'error':str(e)}),500
@app.route('/classes',methods = ['POST','GET'])
def classes():
    if request.method == 'POST':
        try:
            data = request.json()
            for classe in data['classes']:
                os.makedirs(f'classes/{classe}',exist_ok=True)
        except Exception as e:
            return jsonify(),500
        return jsonify
    else:
        return jsonify({
            'classes':os.listdir('classes')
        }),200
    
@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_t = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.nn.functional.softmax(outputs, dim=1)
    
    return jsonify(probs.squeeze().tolist())

if __name__ == '__main__':
    app.run(debug=True)
