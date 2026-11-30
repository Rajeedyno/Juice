from pathlib import Path
from io import BytesIO

import torch
import torch.nn.functional as F
import timm
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "Swin_Tiny_best.pth"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

app = FastAPI(title="Juice AI API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
CLASS_NAMES = checkpoint["class_names"]
model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=len(CLASS_NAMES))
model.load_state_dict(checkpoint["model_state"], strict=True)
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

@app.get("/")
def health():
    return {"status": "ok", "model": "Swin-Tiny", "classes": len(CLASS_NAMES)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="The selected image is empty")
        image = Image.open(BytesIO(contents)).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            probabilities = F.softmax(model(tensor), dim=1)[0]
        index = probabilities.argmax().item()
        confidence = float(probabilities[index].item())
        label = CLASS_NAMES[index].replace("_", " ")
        return {"label": label, "className": CLASS_NAMES[index], "confidence": confidence}
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not analyze image: {exc}")