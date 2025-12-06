import os
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import google.generativeai as genai

# ----------------------------------------------------
# Load Environment Variables
# ----------------------------------------------------
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ----------------------------------------------------
# FastAPI App Initialization
# ----------------------------------------------------
app = FastAPI(title="Smart Agriculture API with Gemini AI")

# ----------------------------------------------------
# CORS Settings
# ----------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------
# Load ML Model
# ----------------------------------------------------
model = joblib.load("crop_model.pkl")

# ----------------------------------------------------
# DATA MODELS
# ----------------------------------------------------
class CropRequest(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

class AIRequest(BaseModel):
    crop: str
    language: str

# ----------------------------------------------------
# FERTILIZER SUGGESTIONS
# ----------------------------------------------------
fertilizer_info = {
    "rice": "Use Urea, DAP — Irrigation twice a week",
    "maize": "Apply Magnesium sulfate & NPK fertilizer",
    "coffee": "Add Potash + shade irrigation method",
    "muskmelon": "Phosphorus rich fertilizers + irrigation needed",
    "banana": "NPK 20-10-20 + irrigation every 3 days",
    "mango": "Organic manure + Urea before flowering",
    "grapes": "Potassium & Calcium supplements, proper pruning",
    "watermelon": "Urea in small doses, drip irrigation recommended",
}

# ----------------------------------------------------
# CROP PREDICTION ENDPOINT
# ----------------------------------------------------
@app.post("/predict")
def predict_crop(data: CropRequest):

    input_data = np.array([[data.N, data.P, data.K,
                            data.temperature, data.humidity,
                            data.ph, data.rainfall]])

    predicted_crop = model.predict(input_data)[0]
    recommendation = fertilizer_info.get(predicted_crop, "General NPK fertilizer recommended")

    return {
        "predicted_crop": predicted_crop,
        "recommendation": recommendation
    }


# ----------------------------------------------------
# GEMINI AI ENDPOINT — UPDATED + FIXED
# ----------------------------------------------------
@app.post("/ai_advice")
def ai_advice(request: AIRequest):

    crop = request.crop
    language = request.language

    # -----------------------
    # LANGUAGE-SPECIFIC HEADINGS
    # -----------------------
    headings = {
        "english": {
            "intro": "🌱 Introduction",
            "soil": "🌍 Soil Requirements",
            "irrigation": "💧 Irrigation Plan",
            "climate": "🌦 Ideal Climate",
            "fertilizer": "🌾 Fertilizer Schedule",
            "pests": "🐛 Pest & Disease Control",
            "harvest": "🔨 Harvesting & Yield",
        },
        "kannada": {
            "intro": "🌱 ಪರಿಚಯ",
            "soil": "🌍 ಮಣ್ಣು ಅವಶ್ಯಕತೆ",
            "irrigation": "💧 ನೀರಾವರಿ ಯೋಜನೆ",
            "climate": "🌦 ಹವಾಮಾನ",
            "fertilizer": "🌾 ಗೊಬ್ಬರ ವೇಳಾಪಟ್ಟಿ",
            "pests": "🐛 ಕೀಟ & ರೋಗ ನಿರ್ವಹಣೆ",
            "harvest": "🔨 ಕೊಯ್ಲು & ಉತ್ಪಾದನೆ ಹೆಚ್ಚಿಸುವುದು",
        },
        "hindi": {
            "intro": "🌱 परिचय",
            "soil": "🌍 मिट्टी की आवश्यकताएँ",
            "irrigation": "💧 सिंचाई योजना",
            "climate": "🌦 आदर्श जलवायु",
            "fertilizer": "🌾 उर्वरक अनुसूची",
            "pests": "🐛 कीट और रोग नियंत्रण",
            "harvest": "🔨 कटाई और उपज बढ़ाना",
        }
    }

    # LANGUAGE RULES
    lang_rules = {
        "english": "Write fully in English. No mixing languages.",
        "kannada": "Write fully in Kannada (ಕನ್ನಡದಲ್ಲಿ). Do NOT mix English or Hindi.",
        "hindi": "Write fully in Hindi. Do NOT mix Kannada or English."
    }

    h = headings[language]   # pick heading set

    # ------------------------------------
    # BUILD LANGUAGE-SPECIFIC STRUCTURED PROMPT
    # ------------------------------------
    prompt = f"""
You are an expert agricultural advisor.

Generate a complete farming guide for the crop **{crop}**.

Use the following structure EXACTLY, using ONLY the selected language:

## {h["intro"]}
(2–3 line short introduction)

## {h["soil"]}
- Soil type
- pH range
- Drainage
- Organic matter

## {h["irrigation"]}
- Water requirement
- Seasonal irrigation plan
- Do’s and Don’ts

## {h["climate"]}
- Temperature
- Humidity
- Rainfall

## {h["fertilizer"]}
### Young Plants
- points  
### Mid Growth
- points  
### Flowering Stage
- points  
### Fruit/Seed Stage
- points  
### Micronutrients
- points  

## {h["pests"]}
List exactly 5 issues:
- Name
- Symptoms
- Prevention

## {h["harvest"]}
- When to harvest
- How to increase yield

Formatting Rules:
- Use bullet points (-)
- Use clear spacing between sections
- DO NOT mix languages
- {lang_rules[language]}
"""

    try:
        model_gem = genai.GenerativeModel("gemini-2.0-flash")
        response = model_gem.generate_content(prompt)
        return {"advice": response.text.strip()}

    except Exception as e:
        return {"advice": f"AI Error: {str(e)}"}

