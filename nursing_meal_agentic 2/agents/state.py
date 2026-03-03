# agents/state.py
# =============================================
# LangGraph 전체 에이전트가 공유하는 State 정의
# 에이전트 간 소통은 모두 이 State를 통해 이루어짐
# =============================================

from typing import TypedDict, Annotated, Optional
import operator
import pandas as pd


class MealPlanState(TypedDict):
    """
    전체 에이전트가 공유하는 상태 객체
    각 에이전트는 이 State를 읽고 자신의 결과를 저장함
    """

    # ── 입력 정보 ─────────────────────────────
    cluster_id:   int              # 현재 최적화 대상 클러스터
    cluster_name: str              # 클러스터 이름
    cluster_diseases: list[str]    # 클러스터 주요 질환 목록

    # ── 에이전트 간 메시지 (누적) ───────────────
    # operator.add → 각 에이전트가 메시지를 추가할 수 있음
    messages: Annotated[list[dict], operator.add]

    # ── 에이전트 1: 비용 에이전트 결과 ───────────
    menu_costs:         Optional[list[dict]]   # 메뉴별 원가
    budget_per_meal:    Optional[float]         # 1식당 예산 상한
    budget_analysis:    Optional[str]           # GPT 비용 분석 코멘트

    # ── 에이전트 2: 영양 에이전트 결과 ───────────
    menu_nutrition:     Optional[list[dict]]   # 메뉴별 영양성분
    dri_constraints:    Optional[dict]          # 클러스터별 DRI 기준
    nutrition_analysis: Optional[str]          # GPT 영양 분석 코멘트

    # ── 에이전트 3: 수급 에이전트 결과 ───────────
    price_alerts:       Optional[list[dict]]   # 가격 급등 식재료
    substitution_map:   Optional[dict]          # 대체 식재료 매핑
    supply_analysis:    Optional[str]           # GPT 수급 분석 코멘트

    # ── 에이전트 4: 건강 에이전트 결과 ───────────
    guidelines:         Optional[list[dict]]   # 임상 가이드라인
    nutrition_modifiers: Optional[dict]         # 개인화 계수
    health_analysis:    Optional[str]           # GPT 건강 분석 코멘트
    forbidden_foods:    Optional[list[str]]     # 금기 식품 목록

    # ── 에이전트 5: 기호도 에이전트 결과 ──────────
    preference_scores:  Optional[dict]          # 메뉴별 선호도 점수
    preference_analysis: Optional[str]         # GPT 기호도 분석 코멘트

    # ── 슈퍼바이저 결과 ───────────────────────────
    supervisor_plan:    Optional[str]           # 슈퍼바이저 최적화 계획
    optimization_ready: Optional[bool]          # 최적화 준비 완료 여부

    # ── 최적화 결과 ───────────────────────────────
    weekly_plan:        Optional[dict]          # 7일 × 3식 식단
    total_cost_krw:     Optional[float]         # 주간 총 비용
    nutrition_score:    Optional[float]         # 영양 충족률
    final_report:       Optional[str]           # GPT 최종 보고서
