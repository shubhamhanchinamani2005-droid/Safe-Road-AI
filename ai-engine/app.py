from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager
import random
from fastapi.middleware.cors import CORSMiddleware
import road_detector

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[SafeRoad AI] CV Engine ready (no model loading required).")
    yield

app = FastAPI(title="SafeRoad AI Engine", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class RiskRequest(BaseModel):
    lat: float
    lng: float
    damage_type: str
    severity: str
    image_url: Optional[str] = None
    image_metrics: Optional[Dict[str, Any]] = None
    duplicate_count: Optional[int] = 1

class RiskResponse(BaseModel):
    risk_score: int
    risk_category: str
    image_analysis: dict

class ImageValidationRequest(BaseModel):
    image: Optional[str] = None
    image_url: Optional[str] = None

class ImageValidationResponse(BaseModel):
    is_road_damage: bool
    damage_type: str
    severity: str
    severity_score: Optional[float] = 0.0
    confidence: float
    reason: Optional[str] = ""
    rejection_reason: str
    analysis_details: str
    metrics: Dict[str, Any] = {}

@app.post("/validate-road-damage", response_model=ImageValidationResponse)
def validate_road_damage(request: ImageValidationRequest):
    """
    Strict validation endpoint: Checks if the uploaded photo is an authentic road damage photo.
    Rejects non-road photos (indoor scenes, objects, animals, people) and undamaged road surfaces.
    """
    img_data = request.image or request.image_url
    if not img_data:
        return ImageValidationResponse(
            is_road_damage=False,
            damage_type="None",
            severity="None",
            confidence=0.0,
            rejection_reason="No image data provided for validation.",
            analysis_details="Missing image payload.",
            metrics={}
        )

    result = road_detector.validate_and_classify_road_damage(img_data)
    return ImageValidationResponse(**result)

@app.post("/analyze-image", response_model=ImageValidationResponse)
def analyze_image(request: dict):
    """
    Analyzes an uploaded image and performs AI Vision classification on road hazards.
    """
    img_data = request.get("image") or request.get("image_url")
    if not img_data:
        return ImageValidationResponse(
            is_road_damage=False,
            damage_type="None",
            severity="None",
            confidence=0.0,
            rejection_reason="No image provided.",
            analysis_details="No image payload provided.",
            metrics={}
        )

    result = road_detector.validate_and_classify_road_damage(img_data)
    return ImageValidationResponse(**result)

@app.get("/health")
def health_check():
    """Lightweight health check endpoint for cloud cold-start wakeup and monitoring."""
    return {
        "status": "ok",
        "service": "ai-engine",
        "yolo_active": getattr(road_detector, "yolo_sess", None) is not None,
        "svm_active": getattr(road_detector, "road_classifier", None) is not None,
    }


@app.get("/dataset/status")
def get_dataset_status():
    """Returns the current indexed road damage dataset status."""
    bank = getattr(road_detector, "feature_bank", None)
    return {
        "feature_bank_active": bank is not None,
        "total_prototypes": len(bank["labels"]) if bank else 0,
        "categories": ["Pothole", "Cracked Road", "Faded Lane Markings", "Broken Sign", "Normal Road"]
    }

@app.post("/predict", response_model=RiskResponse)
def predict_risk(request: RiskRequest):
    # Base score calibrated so different severities produce different zones
    base_score = 0
    if request.severity == 'High':
        base_score = 65
    elif request.severity == 'Medium':
        base_score = 40
    else:
        base_score = 18
        
    # Hazard type weighting
    type_weight = 0
    if request.damage_type == 'Pothole':
        type_weight = 8
    elif request.damage_type == 'Cracked Road':
        type_weight = 5
    elif request.damage_type == 'Broken Sign':
        type_weight = 6
    elif request.damage_type == 'Faded Lane Markings':
        type_weight = 3

    # Geo factor (proximity/historical simulation) — smaller range for less randomness
    geo_factor = random.randint(0, 10)
    dup_count = max(1, int(request.duplicate_count or 1))
    cluster_bonus = min(15, (dup_count - 1) * 5)

    total_score = min(base_score + type_weight + geo_factor + cluster_bonus, 100)
    
    if total_score > 70:
        category = 'Red'
    elif total_score > 40:
        category = 'Yellow'
    else:
        category = 'Green'
        
    # Estimate size from metrics if provided, or default
    size_estimate = 35.0
    if request.image_metrics and "estimated_size_cm" in request.image_metrics:
        size_estimate = float(request.image_metrics["estimated_size_cm"])
    elif request.damage_type == 'Pothole':
        size_estimate = 45.0 if request.severity == 'High' else (25.0 if request.severity == 'Medium' else 12.0)
    elif request.damage_type == 'Cracked Road':
        size_estimate = 120.0 if request.severity == 'High' else (60.0 if request.severity == 'Medium' else 25.0)
    elif request.damage_type == 'Faded Lane Markings':
        size_estimate = 150.0 if request.severity == 'High' else 80.0
        
    return RiskResponse(
        risk_score=total_score,
        risk_category=category,
        image_analysis={
            "estimated_size_cm": round(size_estimate, 1),
            "hazard_type": request.damage_type,
            "severity": request.severity
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
