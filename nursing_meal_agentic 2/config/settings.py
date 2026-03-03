# config/settings.py
import os
from dotenv import load_dotenv
load_dotenv()

# ── OpenAI ───────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GPT_MODEL      = "gpt-4o"          # 메인 모델
GPT_MODEL_MINI = "gpt-4o-mini"     # 간단한 작업용

# ── Neo4j ────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "foodgraph")

# ── 클러스터 정의 ─────────────────────────
CLUSTER_PROFILES = {
    0: {
        "name": "허약·영양불량형",
        "diseases": ["근감소증", "영양불량"],
        "description": "에너지·단백질 밀도 강화 필요"
    },
    1: {
        "name": "대사질환형",
        "diseases": ["당뇨병", "고혈압"],
        "description": "저염·저당 식이 필요"
    },
    2: {
        "name": "연하·인지장애형",
        "diseases": ["치매", "연하장애"],
        "description": "연식·죽식 텍스처 조절 필요"
    }
}

# ── 한국 노인 DRI (실제 DB 컬럼명 기준) ──
KOREAN_DRI_ELDERLY = {
    "energy_kcal": {"min": 1600, "max": 2100, "unit": "kcal"},
    "protein_g":   {"min": 50,   "max": 130,  "unit": "g"},
    "fat_g":       {"min": 35,   "max": 65,   "unit": "g"},
    "carb_g":      {"min": 130,  "max": 325,  "unit": "g"},
    "fiber_g":     {"min": 20,   "max": 999,  "unit": "g"},
    "sugar_g":     {"min": 0,    "max": 100,  "unit": "g"},
    "sodium_mg":   {"min": 0,    "max": 1300, "unit": "mg"},
}

NUTRIENT_COLS = list(KOREAN_DRI_ELDERLY.keys())

# ── 클러스터별 영양소 개인화 계수 ─────────
CLUSTER_MODIFIERS = {
    0: {"energy_kcal": 1.15, "protein_g": 1.30},
    1: {"carb_g": 0.70, "sugar_g": 0.50, "sodium_mg": 0.60, "fat_g": 0.80},
    2: {"energy_kcal": 0.95, "protein_g": 1.10, "sodium_mg": 0.80},
}

# ── 급식 예산 ─────────────────────────────
BUDGET_PER_DAY_KRW  = 8000
MEALS_PER_DAY       = 3
DAYS_PER_WEEK       = 7

# ── NSGA-II 설정 ──────────────────────────
NSGA2_CONFIG = {
    "n_gen":    100,
    "pop_size": 50,
    "seed":     42,
}
