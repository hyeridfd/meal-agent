# agents/agent_nodes.py
# =============================================
# LangGraph 각 에이전트 노드 정의
# GPT가 두뇌 역할 → Neo4j 도구를 직접 호출하여 판단
# =============================================

import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.state import MealPlanState
from tools.neo4j_tools import (
    get_menu_nutrition_tool,
    get_menu_cost_tool,
    get_product_prices_tool,
    find_alternative_ingredients_tool,
    get_disease_guidelines_tool,
    get_all_menus_tool,
)
from config.settings import (
    GPT_MODEL, KOREAN_DRI_ELDERLY,
    CLUSTER_MODIFIERS, BUDGET_PER_DAY_KRW, MEALS_PER_DAY
)

# GPT 모델 초기화
llm = ChatOpenAI(model=GPT_MODEL, temperature=0)


def _invoke_tool(tool_fn, args: dict):
    """도구 실행 + JSON 파싱 헬퍼"""
    try:
        raw = tool_fn.invoke(args)
        if isinstance(raw, str) and (raw.startswith("[") or raw.startswith("{")):
            return json.loads(raw)
        return raw
    except Exception:
        return []


# ══════════════════════════════════════════════
# 슈퍼바이저 에이전트
# ══════════════════════════════════════════════

def supervisor_node(state: MealPlanState) -> MealPlanState:
    print(f"\n🎯 [슈퍼바이저] 클러스터 {state['cluster_id']} ({state['cluster_name']}) 계획 수립 중...")

    response = llm.invoke([
        SystemMessage(content="당신은 노인 요양원 식단 최적화 시스템의 총괄 슈퍼바이저입니다."),
        HumanMessage(content=f"""
클러스터 정보:
- ID: {state['cluster_id']}
- 이름: {state['cluster_name']}
- 주요 질환: {state['cluster_diseases']}

각 에이전트 분석 결과:
- 건강 분석: {str(state.get('health_analysis', '미완료'))[:300]}
- 영양 분석: {str(state.get('nutrition_analysis', '미완료'))[:300]}
- 비용 분석: {str(state.get('budget_analysis', '미완료'))[:300]}
- 수급 분석: {str(state.get('supply_analysis', '미완료'))[:300]}

위 결과를 종합하여:
1. 이 클러스터의 영양 우선순위 3가지
2. 식단 최적화 시 반드시 지켜야 할 제약 조건
3. 특별히 주의해야 할 식재료 또는 메뉴

간결하게 정리해주세요.
""")
    ])

    print(f"  → 슈퍼바이저 계획 수립 완료")

    return {
        **state,
        "supervisor_plan": response.content,
        "optimization_ready": True,
        "messages": state.get("messages", []) + [{
            "agent": "supervisor",
            "content": response.content
        }]
    }


# ══════════════════════════════════════════════
# 비용 에이전트 (Agent 1)
# ══════════════════════════════════════════════

def budget_agent_node(state: MealPlanState) -> MealPlanState:
    print(f"\n💰 [비용 에이전트] 원가 분석 중...")

    # Step 1: Neo4j 도구로 원가 데이터 조회
    costs = _invoke_tool(get_menu_cost_tool, {"menu_name": ""})
    if not isinstance(costs, list):
        costs = []

    # Step 2: GPT가 분석
    response = llm.invoke([
        SystemMessage(content="당신은 요양원 급식 비용 분석 전문가입니다."),
        HumanMessage(content=f"""
메뉴별 원가 데이터 (상위 30개):
{json.dumps(costs[:30], ensure_ascii=False)}

1인 1일 예산: {BUDGET_PER_DAY_KRW}원 (1식당 {BUDGET_PER_DAY_KRW // MEALS_PER_DAY}원)

분석해주세요:
1. 예산 내 메뉴 비율
2. 가장 비싼 메뉴 상위 5개
3. 예산 절감을 위한 권고사항
""")
    ])

    print(f"  → 원가 분석 완료: {len(costs)}개 메뉴")

    return {
        **state,
        "menu_costs": costs,
        "budget_per_meal": BUDGET_PER_DAY_KRW / MEALS_PER_DAY,
        "budget_analysis": response.content,
        "messages": state.get("messages", []) + [{
            "agent": "budget",
            "content": response.content
        }]
    }


# ══════════════════════════════════════════════
# 영양 에이전트 (Agent 2)
# ══════════════════════════════════════════════

def nutrition_agent_node(state: MealPlanState) -> MealPlanState:
    print(f"\n🥦 [영양 에이전트] 클러스터 {state['cluster_id']} 영양 기준 분석 중...")

    # Step 1: 클러스터별 DRI 기준 계산
    modifiers = CLUSTER_MODIFIERS.get(state["cluster_id"], {})
    dri_constraints = {}
    for nutrient, dri in KOREAN_DRI_ELDERLY.items():
        mod = modifiers.get(nutrient, 1.0)
        dri_constraints[nutrient] = {
            "min": dri["min"] * mod,
            "max": dri["max"] if dri["max"] > 900 else dri["max"] * mod,
            "unit": dri["unit"],
            "modifier": mod
        }

    # Step 2: Neo4j 도구로 영양 데이터 조회
    nutrition_data = _invoke_tool(get_menu_nutrition_tool, {"menu_name": ""})
    if not isinstance(nutrition_data, list):
        nutrition_data = []

    # Step 3: GPT가 분석
    response = llm.invoke([
        SystemMessage(content="당신은 한국 노인 영양 전문가입니다."),
        HumanMessage(content=f"""
클러스터: {state['cluster_name']} (질환: {state['cluster_diseases']})

이 클러스터의 1일 영양 기준:
{json.dumps(dri_constraints, ensure_ascii=False, indent=2)}

메뉴 영양 데이터 샘플 (10개):
{json.dumps(nutrition_data[:10], ensure_ascii=False)}

분석해주세요:
1. 이 클러스터에 적합한 메뉴 유형
2. 주의해야 할 영양소
3. 클러스터 맞춤 영양 가이드라인 3줄
""")
    ])

    print(f"  → 영양 분석 완료: {len(nutrition_data)}개 메뉴")

    return {
        **state,
        "menu_nutrition": nutrition_data,
        "dri_constraints": dri_constraints,
        "nutrition_analysis": response.content,
        "messages": state.get("messages", []) + [{
            "agent": "nutrition",
            "content": response.content
        }]
    }


# ══════════════════════════════════════════════
# 수급 에이전트 (Agent 3)
# ══════════════════════════════════════════════

def supply_agent_node(state: MealPlanState) -> MealPlanState:
    print(f"\n📊 [수급 에이전트] 식재료 수급 분석 중...")

    # Step 1: 납품단가 조회
    prices = _invoke_tool(get_product_prices_tool, {"ingredient_name": ""})
    if not isinstance(prices, list):
        prices = []

    # Step 2: GPT가 분석
    response = llm.invoke([
        SystemMessage(content="당신은 식재료 수급 및 원가 관리 전문가입니다."),
        HumanMessage(content=f"""
식재료 납품단가 데이터 (상위 30개):
{json.dumps(prices[:30], ensure_ascii=False)}

현재 계절: 3월 (봄)

분석해주세요:
1. 단가가 높은 식재료 상위 5개와 저렴한 대체 식재료
2. 봄철 활용 추천 식재료
3. 원가 절감 수급 전략
""")
    ])

    print(f"  → 수급 분석 완료")

    return {
        **state,
        "supply_analysis": response.content,
        "price_alerts": [],
        "substitution_map": {},
        "messages": state.get("messages", []) + [{
            "agent": "supply",
            "content": response.content
        }]
    }


# ══════════════════════════════════════════════
# 건강 개인화 에이전트 (Agent 4)
# ══════════════════════════════════════════════

def health_agent_node(state: MealPlanState) -> MealPlanState:
    print(f"\n🏥 [건강 에이전트] 클러스터 {state['cluster_id']} 임상 가이드라인 분석 중...")

    diseases = state["cluster_diseases"]

    # Step 1: 질환별 임상 가이드라인 조회
    all_guidelines = []
    for disease in diseases:
        result = _invoke_tool(get_disease_guidelines_tool, {"disease_name": disease})
        if isinstance(result, list):
            all_guidelines.extend(result)

    # Step 2: GPT가 식이 제약 생성
    response = llm.invoke([
        SystemMessage(content="당신은 노인 임상 영양 전문가입니다."),
        HumanMessage(content=f"""
대상 클러스터: {state['cluster_name']}
주요 질환: {diseases}

조회된 임상 가이드라인:
{json.dumps(all_guidelines[:10], ensure_ascii=False)}

다음을 JSON 형식으로만 답변하세요 (다른 텍스트 없이):
{{
  "forbidden_foods": ["금기식품1", "금기식품2"],
  "recommended_foods": ["권장식품1", "권장식품2"],
  "cooking_tips": ["조리팁1", "조리팁2"],
  "key_restrictions": {{"영양소": "제한내용"}}
}}
""")
    ])

    # Step 3: JSON 파싱으로 금기 식품 추출
    forbidden = []
    try:
        content = response.content
        start = content.find("{")
        end   = content.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(content[start:end])
            forbidden = parsed.get("forbidden_foods", [])
    except Exception:
        pass

    print(f"  → 건강 분석 완료, 금기 식품 {len(forbidden)}개")

    return {
        **state,
        "guidelines": all_guidelines,
        "health_analysis": response.content,
        "forbidden_foods": forbidden,
        "nutrition_modifiers": CLUSTER_MODIFIERS.get(state["cluster_id"], {}),
        "messages": state.get("messages", []) + [{
            "agent": "health",
            "content": response.content
        }]
    }


# ══════════════════════════════════════════════
# 기호도 에이전트 (Agent 5)
# ══════════════════════════════════════════════

def preference_agent_node(state: MealPlanState) -> MealPlanState:
    print(f"\n😊 [기호도 에이전트] 클러스터 {state['cluster_id']} 기호도 분석 중...")

    menu_nutrition = state.get("menu_nutrition", [])
    menu_names = [m["menu_name"] for m in menu_nutrition if m.get("menu_name")]

    # GPT가 기호도 분석
    response = llm.invoke([
        SystemMessage(content="당신은 노인 식품 기호도 전문가입니다."),
        HumanMessage(content=f"""
클러스터: {state['cluster_name']} (질환: {state['cluster_diseases']})

메뉴 목록 샘플 (20개):
{menu_names[:20]}

다음을 JSON 형식으로만 답변하세요:
{{
  "preferred_types": ["선호유형1", "선호유형2"],
  "disliked_types": ["기피유형1"],
  "high_score_menus": ["고선호메뉴1", "고선호메뉴2"],
  "low_score_menus": ["저선호메뉴1"]
}}
""")
    ])

    # 기호도 점수 딕셔너리 생성 (기본값 3.5점)
    preference_scores = {menu: 3.5 for menu in menu_names}

    try:
        content = response.content
        start = content.find("{")
        end   = content.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(content[start:end])
            for menu in parsed.get("high_score_menus", []):
                if menu in preference_scores:
                    preference_scores[menu] = 4.5
            for menu in parsed.get("low_score_menus", []):
                if menu in preference_scores:
                    preference_scores[menu] = 2.5
    except Exception:
        pass

    print(f"  → 기호도 분석 완료: {len(preference_scores)}개 메뉴")

    return {
        **state,
        "preference_scores": preference_scores,
        "preference_analysis": response.content,
        "messages": state.get("messages", []) + [{
            "agent": "preference",
            "content": response.content
        }]
    }


# ══════════════════════════════════════════════
# 보고서 에이전트
# ══════════════════════════════════════════════

def report_agent_node(state: MealPlanState) -> MealPlanState:
    print(f"\n📋 [보고서 에이전트] 최종 보고서 작성 중...")

    weekly_plan     = state.get("weekly_plan", {})
    total_cost      = state.get("total_cost_krw", 0) or 0
    nutrition_score = state.get("nutrition_score", 0) or 0

    response = llm.invoke([
        SystemMessage(content="당신은 노인 요양원 영양사 보조 AI입니다."),
        HumanMessage(content=f"""
클러스터: {state['cluster_name']}
질환: {state['cluster_diseases']}

최적화 결과:
- 주간 총 비용: {total_cost:,.0f}원
- 영양 충족률: {nutrition_score:.1f}%
- 주간 식단: {json.dumps(weekly_plan, ensure_ascii=False)}

슈퍼바이저 계획:
{str(state.get('supervisor_plan', ''))[:300]}

영양사 검토용 보고서를 작성해주세요:
1. 이번 주 식단 요약 (3줄)
2. 영양학적 장점
3. 주의사항 및 개선 권고
4. 영양사 확인 요청 사항
""")
    ])

    print(f"  → 최종 보고서 작성 완료")

    return {
        **state,
        "final_report": response.content,
        "messages": state.get("messages", []) + [{
            "agent": "report",
            "content": response.content
        }]
    }
