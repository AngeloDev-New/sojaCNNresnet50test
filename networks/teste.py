import torch
from torchvision import models, transforms
from PIL import Image

# ============================
# 1️⃣ Configurações básicas
# ============================
NUM_CLASSES = 6  # ← substitui pelo número real de classes

# ============================
# 2️⃣ Recria a arquitetura
# ============================
model = models.resnet50(weights=None)
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, NUM_CLASSES)

# ============================
# 3️⃣ Carrega os pesos
# ============================
state_dict = torch.load('models/best_soja.pth', map_location='cpu', weights_only=False)
model.load_state_dict(state_dict)
model.eval()

# ============================
# 4️⃣ Transformações da imagem
# ============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ============================
# 5️⃣ Carrega uma imagem e testa
# ============================
img = Image.open('static/images/image.png').convert('RGB')
img_t = transform(img).unsqueeze(0)  # adiciona batch dimension

with torch.no_grad():
    outputs = model(img_t)
    probs = torch.nn.functional.softmax(outputs, dim=1)
    pred_idx = torch.argmax(probs, dim=1).item()

print(f"Classe predita: {pred_idx}")
print(f"Probabilidades: {probs.squeeze().tolist()}")
