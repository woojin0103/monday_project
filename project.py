from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch, io, uvicorn, json, os

app = FastAPI(title="Pet Breed Classification API")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 정적 파일 마운트
if not os.path.exists("static/images"):
    os.makedirs("static/images")
app.mount("/static", StaticFiles(directory="static"), name="static")

# 디바이스 설정
device = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================
# 1. 리소스 로드 (모델 3개 & DB 2개)
# ==========================================
models = {}
processors = {}
databases = {}


def load_resources():
    print("🚀 리소스 로딩 시작...")

    # 1. [문지기] 개 vs 고양이 판별 모델
    try:
        gate_id = "nateraw/vit-base-cats-vs-dogs"
        processors['gate'] = AutoImageProcessor.from_pretrained(gate_id)
        models['gate'] = AutoModelForImageClassification.from_pretrained(gate_id).to(device)
        print("✅ 문지기(Gatekeeper) 모델 로드 완료")
    except Exception as e:
        print(f"❌ 문지기 모델 로드 실패: {e}")

    # 2. [강아지] 전문가 모델
    try:
        dog_id = "wesleyacheng/dog-breeds-multiclass-image-classification-with-vit"
        processors['dog'] = AutoImageProcessor.from_pretrained(dog_id)
        models['dog'] = AutoModelForImageClassification.from_pretrained(dog_id).to(device)
        with open("breeds.json", "r", encoding="utf-8") as f:
            databases['dog'] = json.load(f)
        print("✅ 강아지 모델 & DB 로드 완료")
    except Exception as e:
        print(f"❌ 강아지 로드 실패: {e}")

    # 3. [고양이] 전문가 모델
    try:
        cat_id = "dima806/cat_breed_image_detection"
        processors['cat'] = AutoImageProcessor.from_pretrained(cat_id)
        models['cat'] = AutoModelForImageClassification.from_pretrained(cat_id).to(device)
        try:
            with open("cats.json", "r", encoding="utf-8") as f:
                databases['cat'] = json.load(f)
        except:
            databases['cat'] = {}
        print("✅ 고양이 모델 & DB 로드 완료")
    except Exception as e:
        print(f"❌ 고양이 로드 실패: {e}")


load_resources()


# ==========================================
# 2. 헬퍼 함수
# ==========================================
def get_info(species, eng_name):
    """DB에서 한글 정보와 이미지를 가져옵니다."""
    key = eng_name.lower().replace(" ", "_")
    db = databases.get(species, {})
    info = db.get(key)

    # 키로 못 찾으면 원래 이름으로 한 번 더 시도
    if not info:
        info = db.get(eng_name)

    if not info:
        return {"name": eng_name, "personality": "정보 없음", "features": "정보 없음", "image_url": None}
    return info


def run_expert_model(image, species):
    """종(species)에 맞는 전문가 모델을 실행합니다."""
    model = models[species]
    processor = processors[species]

    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=-1)
    top_probs, top_indices = torch.topk(probs, k=3)

    results = []
    for prob, idx in zip(top_probs.squeeze(), top_indices.squeeze()):
        label = model.config.id2label[idx.item()]
        info = get_info(species, label)
        info['probability'] = round(prob.item() * 100, 2)
        results.append(info)

    return results


# ==========================================
# 3. API 엔드포인트 (임계값 로직 적용됨)
# ==========================================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(status_code=400, detail="이미지 파일만 지원됩니다.")

    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")

        # ------------------------------------------
        # [1단계] 문지기 모델: 개 vs 고양이 판별
        # ------------------------------------------
        gate_inputs = processors['gate'](images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            gate_logits = models['gate'](**gate_inputs).logits

        gate_probs = torch.softmax(gate_logits, dim=-1)
        predicted_class_idx = gate_logits.argmax(-1).item()
        predicted_label = models['gate'].config.id2label[predicted_class_idx]
        gate_confidence = gate_probs[0][predicted_class_idx].item() * 100

        print(f"🧐 문지기 판단: {predicted_label} ({gate_confidence:.2f}%)")

        # 문지기 단계에서 확신이 너무 낮으면 1차 필터링 (예: 60% 미만)
        if gate_confidence < 60:
            return {"error": "강아지인지 고양이인지 확실하지 않습니다."}

        # ------------------------------------------
        # [2단계] 전문가 모델 실행
        # ------------------------------------------
        target_species = 'dog' if 'dog' in predicted_label.lower() else 'cat'

        # 전문가 모델 결과 받기
        final_results = run_expert_model(image, target_species)

        if not final_results:
            raise HTTPException(status_code=500, detail="전문가 모델 결과 오류")

        # ------------------------------------------
        # [3단계] 종별 임계값 체크 (요청하신 부분)
        # ------------------------------------------
        # 1순위 예측 확률 가져오기
        top1_prob = final_results[0]['probability']

        # 기준 설정: 강아지 2%, 고양이 15%
        DOG_THRESHOLD = 2.0
        CAT_THRESHOLD = 15.0

        # 강아지인데 2% 이하인 경우
        if target_species == 'dog' and top1_prob <= DOG_THRESHOLD:
            return {"error": f"강아지 사진이 아닌 것 같습니다. (확신도: {top1_prob}%)"}

        # 고양이인데 15% 이하인 경우
        if target_species == 'cat' and top1_prob <= CAT_THRESHOLD:
            return {"error": f"고양이 사진이 아닌 것 같습니다. (확신도: {top1_prob}%)"}

        # 기준을 통과하면 정상 결과 반환
        return {
            "species": target_species,
            "results": final_results
        }

    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=f"서버 오류: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)