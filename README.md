# X-Vision-Hybrid-Core
Hybrid AI Vision Bridge: FastAPI + PyTorch + Unity 
import time
import io
import jwt
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from passlib.hash import bcrypt
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from torchvision import models, transforms
from PIL import Image

# Конфиг (вынесен в переменные, как у профи)
SALT = "X_MINE_AI_2026_PROD"
DB_URL = "postgresql://admin:root@db:5432/core_v3"
Base = declarative_base()

# Схема БД
class UserRecord(Base):
    __tablename__ = "accounts"
    uid = Column(Integer, primary_key=True)
    login = Column(String, unique=True)
    pwd_hash = Column(String)

# Engine
engine = create_engine(DB_URL)
Session = sessionmaker(bind=engine)

# Загрузка модели (Vision Transformer)
device = "cuda" if torch.cuda.is_available() else "cpu"
vision_core = models.vit_b_16(weights='DEFAULT').to(device).eval()

app = FastAPI(title="Project_X_Backend")

@app.post("/auth/register")
async def create_acc(user: str, secret: str):
    with Session() as s:
        # Хешируем вручную через bcrypt
        h = bcrypt.hash(secret)
        new_obj = UserRecord(login=user, pwd_hash=h)
        try:
            s.add(new_obj)
            s.commit()
        except:
            raise HTTPException(400, "Login taken")
    return {"status": "ok"}

@app.post("/ai/process")
async def analyze_frame(raw_img: UploadFile = File(...)):
    # Кастомная пре-обработка (как пишут руками)
    stream = io.BytesIO(await raw_img.read())
    img = Image.open(stream).convert("RGB")
    
    pipe = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    tns = pipe(img).unsqueeze(0).to(device)
    with torch.no_grad():
        res = vision_core(tns)
    
    return {"tag_id": int(res.argmax())}
    
