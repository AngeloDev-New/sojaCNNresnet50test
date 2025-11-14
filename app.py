from flask import Flask, request, jsonify, render_template
import torch
from torchvision import transforms, models
from PIL import Image
import io
import os
import json
import numpy as np
from tensorflow import keras
import joblib

app = Flask(__name__)

# ===== Configurações =====
MODEL_FOLDER = 'models'
CLASSES = ['VE', 'VC', 'V1', 'V2', 'V3', 'V4']

# Transforms para diferentes modelos
transform_torch = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ===== Funções de Carregamento de Modelos =====

def load_resnet50_torch(path):
    """Carrega ResNet-50 PyTorch (.pt ou .pth)"""
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    if path and os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
    model.eval()
    return model

def load_vit_torch(path):
    """Carrega Vision Transformer PyTorch"""
    from torchvision.models import vit_b_16
    model = vit_b_16(weights=None)
    model.heads = torch.nn.Linear(model.heads.head.in_features, len(CLASSES))
    if path and os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
    model.eval()
    return model

def load_convnext_torch(path):
    """Carrega ConvNeXt PyTorch"""
    from torchvision.models import convnext_tiny
    model = convnext_tiny(weights=None)
    model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, len(CLASSES))
    if path and os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
    model.eval()
    return model

def load_swin_torch(path):
    """Carrega Swin Transformer PyTorch"""
    from torchvision.models import swin_t
    model = swin_t(weights=None)
    model.head = torch.nn.Linear(model.head.in_features, len(CLASSES))
    if path and os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
    model.eval()
    return model

def load_resnet_sklearn_pipeline(base_path):
    """Carrega pipeline ResNet + PCA + RandomForest/SVM"""
    try:
        extractor = keras.models.load_model(
            os.path.join(base_path, 'resnet_feature_extractor.h5')
        )
        scaler = joblib.load(os.path.join(base_path, 'resnet_scaler.pkl'))
        pca = joblib.load(os.path.join(base_path, 'resnet_pca.pkl'))
        
        # Tenta carregar RandomForest primeiro, senão SVM
        classifier_path = os.path.join(base_path, 'randomforest_resnet_model.pkl')
        if not os.path.exists(classifier_path):
            classifier_path = os.path.join(base_path, 'svm_resnet_model.pkl')
        
        classifier = joblib.load(classifier_path)
        
        return {
            'extractor': extractor,
            'scaler': scaler,
            'pca': pca,
            'classifier': classifier
        }
    except Exception as e:
        print(f"Erro ao carregar pipeline ResNet: {e}")
        return None

def load_vit_sklearn_pipeline(base_path):
    """Carrega pipeline ViT + PCA + RandomForest"""
    try:
        from transformers import ViTFeatureExtractor, ViTModel
        
        vit_path = os.path.join(base_path, 'vit_feature_extractor')
        feature_extractor = ViTFeatureExtractor.from_pretrained(vit_path)
        model = ViTModel.from_pretrained(vit_path)
        
        scaler = joblib.load(os.path.join(base_path, 'vit_scaler.pkl'))
        pca = joblib.load(os.path.join(base_path, 'vit_pca.pkl'))
        classifier = joblib.load(os.path.join(base_path, 'vit_randomforest.pkl'))
        
        return {
            'feature_extractor': feature_extractor,
            'model': model,
            'scaler': scaler,
            'pca': pca,
            'classifier': classifier
        }
    except Exception as e:
        print(f"Erro ao carregar pipeline ViT: {e}")
        return None

def load_hoglbp_pipeline(base_path):
    """Carrega pipeline HOG+LBP + PCA + RandomForest/SVM"""
    try:
        scaler = joblib.load(os.path.join(base_path, 'scaler_hoglbp_aprimorado.pkl'))
        pca = joblib.load(os.path.join(base_path, 'pca_hoglbp_aprimorado.pkl'))
        
        # Tenta carregar o classificador (RF ou SVM)
        classifier_path = os.path.join(base_path, 'modelo_hoglbp_aprimorado_random_forest.pkl')
        if not os.path.exists(classifier_path):
            classifier_path = os.path.join(base_path, 'modelo_hoglbp_aprimorado_svm_rbf.pkl')
        
        classifier = joblib.load(classifier_path)
        
        return {
            'scaler': scaler,
            'pca': pca,
            'classifier': classifier
        }
    except Exception as e:
        print(f"Erro ao carregar pipeline HOG+LBP: {e}")
        return None

# ===== Funções de Previsão =====

def predict_torch_model(model, image_file):
    """Previsão genérica para modelos PyTorch"""
    img = Image.open(image_file).convert('RGB')
    img_t = transform_torch(img).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.nn.functional.softmax(outputs, dim=1)
    
    return probs.squeeze().tolist()

def predict_resnet_sklearn(pipeline, image_file):
    """Previsão ResNet + Sklearn"""
    img = Image.open(image_file).convert('RGB').resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Extração de features
    features = pipeline['extractor'].predict(img_array)
    features = features.reshape(1, -1)
    
    # Normalização + PCA
    features = pipeline['scaler'].transform(features)
    features = pipeline['pca'].transform(features)
    
    # Classificação
    probs = pipeline['classifier'].predict_proba(features)
    return probs[0].tolist()

def predict_vit_sklearn(pipeline, image_file):
    """Previsão ViT + Sklearn"""
    img = Image.open(image_file).convert('RGB')
    
    # Preprocessamento ViT
    inputs = pipeline['feature_extractor'](images=img, return_tensors="pt")
    
    with torch.no_grad():
        outputs = pipeline['model'](**inputs)
        features = outputs.last_hidden_state[:, 0, :].numpy()
    
    # Normalização + PCA
    features = pipeline['scaler'].transform(features)
    features = pipeline['pca'].transform(features)
    
    # Classificação
    probs = pipeline['classifier'].predict_proba(features)
    return probs[0].tolist()

def predict_hoglbp(pipeline, image_file):
    """Previsão HOG+LBP"""
    from skimage.feature import hog, local_binary_pattern
    from skimage import color
    
    img = Image.open(image_file).convert('RGB').resize((224, 224))
    img_array = np.array(img)
    gray = color.rgb2gray(img_array)
    
    # Extração HOG
    hog_features = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), visualize=False)
    
    # Extração LBP
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=59, range=(0, 59))
    lbp_hist = lbp_hist.astype("float")
    lbp_hist /= (lbp_hist.sum() + 1e-7)
    
    # Combinar features
    features = np.concatenate([hog_features, lbp_hist]).reshape(1, -1)
    
    # Normalização + PCA
    features = pipeline['scaler'].transform(features)
    features = pipeline['pca'].transform(features)
    
    # Classificação
    probs = pipeline['classifier'].predict_proba(features)
    return probs[0].tolist()

# ===== Factory de Funções de Previsão =====

def get_predict_fn(ark, model_path):
    """
    Retorna uma função de previsão baseada na arquitetura
    """
    ark_lower = ark.lower()
    
    # Modelos PyTorch puros
    if 'resnet' in ark_lower and model_path.endswith(('.pt', '.pth')):
        model = load_resnet50_torch(model_path)
        return lambda img: predict_torch_model(model, img)
    
    elif 'vit' in ark_lower and model_path.endswith(('.pt', '.pth')):
        model = load_vit_torch(model_path)
        return lambda img: predict_torch_model(model, img)
    
    elif 'convnext' in ark_lower and model_path.endswith(('.pt', '.pth')):
        model = load_convnext_torch(model_path)
        return lambda img: predict_torch_model(model, img)
    
    elif 'swin' in ark_lower and model_path.endswith(('.pt', '.pth')):
        model = load_swin_torch(model_path)
        return lambda img: predict_torch_model(model, img)
    
    # Pipelines híbridos
    elif 'resnet' in ark_lower and 'sklearn' in ark_lower:
        pipeline = load_resnet_sklearn_pipeline(os.path.dirname(model_path))
        if pipeline:
            return lambda img: predict_resnet_sklearn(pipeline, img)
    
    elif 'vit' in ark_lower and 'sklearn' in ark_lower:
        pipeline = load_vit_sklearn_pipeline(os.path.dirname(model_path))
        if pipeline:
            return lambda img: predict_vit_sklearn(pipeline, img)
    
    elif 'hoglbp' in ark_lower:
        pipeline = load_hoglbp_pipeline(os.path.dirname(model_path))
        if pipeline:
            return lambda img: predict_hoglbp(pipeline, img)
    
    return None

def compileNetworks():
    """
    Retorna lista de funções de previsão para todas as redes cadastradas
    """
    try:
        with open(os.path.join(MODEL_FOLDER, 'descriptions.json')) as f:
            models_desc = json.load(f)
    except Exception as e:
        print("Erro ao ler descriptions.json:", e)
        return []
    
    fns = []
    for m in models_desc:
        model_path = os.path.join(MODEL_FOLDER, m['name'])
        fn = get_predict_fn(m['ark'], model_path)
        if fn:
            fns.append((m['name'], fn))
        else:
            print(f"Não foi possível carregar modelo: {m['name']} ({m['ark']})")
    
    return fns

# ===== Rotas =====

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/arks')
def getArks():
    """Lista arquiteturas disponíveis"""
    return jsonify([
        {'name': 'ResNet-50 PyTorch', 'extention': '.pt,.pth'},
        {'name': 'ViT PyTorch', 'extention': '.pt,.pth'},
        {'name': 'ConvNeXt PyTorch', 'extention': '.pt,.pth'},
        {'name': 'Swin Transformer', 'extention': '.pt,.pth'},
        {'name': 'ResNet-50 + Sklearn', 'extention': '.h5,.pkl'},
        {'name': 'ViT + Sklearn', 'extention': 'folder'},
        {'name': 'HOG+LBP + Sklearn', 'extention': '.pkl'}
    ]), 200

@app.route('/newNetwork', methods=['POST'])
def newNetwork():
    try:
        with open(os.path.join(MODEL_FOLDER, 'descriptions.json')) as f:
            models_desc = json.load(f)
    except:
        models_desc = []

    if 'network' not in request.files:
        return jsonify({'error': 'Nenhum arquivo enviado'}), 400

    file = request.files['network']
    filename = file.filename
    model_path = os.path.join(MODEL_FOLDER, filename)
    
    if os.path.exists(model_path):
        return jsonify({'error': 'Arquivo já existe'}), 400

    file.save(model_path)

    new_model = {
        "id": len(models_desc) if models_desc else 0,
        "name": filename,
        "ark": request.form.get('ark', 'ResNet-50 PyTorch')
    }
    models_desc.append(new_model)

    with open(os.path.join(MODEL_FOLDER, 'descriptions.json'), 'w') as f:
        json.dump(models_desc, f, indent=2)

    return jsonify(new_model), 200

@app.route('/models', methods=['GET', 'DELETE'])
def editModels():
    try:
        with open(os.path.join(MODEL_FOLDER, 'descriptions.json')) as f:
            models_desc = json.load(f)
    except Exception as e:
        return jsonify({'erro': str(e)}), 500

    if request.method == 'GET':
        return jsonify(models_desc), 200

    if request.method == 'DELETE':
        data = request.json
        if not data or 'id' not in data:
            return jsonify({'erro': 'É necessário informar o campo "id"'}), 400

        model_id = data['id']
        index = next((i for i, m in enumerate(models_desc) if m['id'] == model_id), None)
        
        if index is None:
            return jsonify({'erro': f'Modelo id {model_id} não encontrado'}), 404

        model_name = models_desc[index]['name']
        model_path = os.path.join(MODEL_FOLDER, model_name)
        
        if os.path.exists(model_path):
            os.remove(model_path)

        del models_desc[index]
        
        with open(os.path.join(MODEL_FOLDER, 'descriptions.json'), 'w') as f:
            json.dump(models_desc, f, indent=2)

        return jsonify({'msg': f'Modelo "{model_name}" deletado com sucesso'}), 200

@app.route('/prevImage', methods=['POST'])
def prevImage():
    if 'file' not in request.files:
        return jsonify({'error': 'Nenhum arquivo enviado'}), 400

    image_file = request.files['file']
    image_bytes = image_file.read()
    results = []

    for net_name, network_fn in compileNetworks():
        try:
            probs = network_fn(io.BytesIO(image_bytes))
            results.append({
                'name': net_name,
                'prev': probs
            })
        except Exception as e:
            print(f"Erro ao processar {net_name}: {e}")
            results.append({
                'name': net_name,
                'prev': [0.0] * len(CLASSES),
                'error': str(e)
            })

    return jsonify(results), 200

# ===== Run =====
if __name__ == '__main__':
    os.makedirs(MODEL_FOLDER, exist_ok=True)
    desc_file = os.path.join(MODEL_FOLDER, 'descriptions.json')
    
    if not os.path.exists(desc_file):
        with open(desc_file, 'w') as f:
            json.dump([], f)
    
    app.run(debug=True, host='0.0.0.0', port=5000)