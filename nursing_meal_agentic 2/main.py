# main.py
# =============================================
# LangGraph 기반 멀티 에이전트 시스템 메인
# GPT가 각 에이전트의 두뇌 역할
# =============================================

from langgraph.graph import StateGraph, END
from agents.state import MealPlanState
from agents.agent_nodes import (
    supervisor_node,
    budget_agent_node,
    nutrition_agent_node,
    supply_agent_node,
    health_agent_node,
    preference_agent_node,
    report_agent_node,
)
from optimizer.nsga2_optimizer import run_optimization
from config.settings import CLUSTER_PROFILES
import json
import os
from datetime import datetime


# ══════════════════════════════════════════════
# LangGraph 그래프 구성
# ══════════════════════════════════════════════

def build_graph() -> StateGraph:
    """에이전트 그래프 구성"""

    graph = StateGraph(MealPlanState)

    # ── 노드 등록 ──────────────────────────────
    graph.add_node("supervisor",  supervisor_node)       # 슈퍼바이저
    graph.add_node("budget",      budget_agent_node)     # 비용 에이전트
    graph.add_node("nutrition",   nutrition_agent_node)  # 영양 에이전트
    graph.add_node("supply",      supply_agent_node)     # 수급 에이전트
    graph.add_node("health",      health_agent_node)     # 건강 에이전트
    graph.add_node("preference",  preference_agent_node) # 기호도 에이전트
    graph.add_node("optimize",    run_optimization)       # NSGA-II 최적화
    graph.add_node("report",      report_agent_node)     # 최종 보고서

    # ── 엣지 (실행 순서) ───────────────────────
    #
    # 병렬 실행 가능한 에이전트:
    # health + supply → 순서 무관
    # budget + nutrition → 순서 무관
    #
    # 실행 순서:
    # health → nutrition → budget → supply → preference
    #       → supervisor → optimize → report
    #

    graph.set_entry_point("health")      # 건강 분석부터 시작

    graph.add_edge("health",      "nutrition")   # 건강 기준 → 영양 기준
    graph.add_edge("nutrition",   "budget")      # 영양 분석 → 비용 분석
    graph.add_edge("budget",      "supply")      # 비용 분석 → 수급 분석
    graph.add_edge("supply",      "preference")  # 수급 분석 → 기호도 분석
    graph.add_edge("preference",  "supervisor")  # 모든 분석 완료 → 슈퍼바이저
    graph.add_edge("supervisor",  "optimize")    # 슈퍼바이저 계획 → NSGA-II
    graph.add_edge("optimize",    "report")      # 최적화 결과 → 보고서
    graph.add_edge("report",      END)           # 완료

    return graph.compile()


# ══════════════════════════════════════════════
# 파이프라인 실행
# ══════════════════════════════════════════════

def run_pipeline(cluster_id: int = 0) -> dict:
    """특정 클러스터에 대해 전체 파이프라인 실행"""

    profile = CLUSTER_PROFILES[cluster_id]

    print("\n" + "="*65)
    print("  🏥 노인 요양원 AI 식단 최적화 시스템 v2.0 (Agentic AI)")
    print(f"  클러스터 {cluster_id}: {profile['name']}")
    print(f"  주요 질환: {profile['diseases']}")
    print("="*65)

    # 초기 상태 설정
    initial_state: MealPlanState = {
        "cluster_id":       cluster_id,
        "cluster_name":     profile["name"],
        "cluster_diseases": profile["diseases"],
        "messages":         [],
        # 나머지는 None으로 초기화
        "menu_costs":       None,
        "budget_per_meal":  None,
        "budget_analysis":  None,
        "menu_nutrition":   None,
        "dri_constraints":  None,
        "nutrition_analysis": None,
        "price_alerts":     None,
        "substitution_map": None,
        "supply_analysis":  None,
        "guidelines":       None,
        "nutrition_modifiers": None,
        "health_analysis":  None,
        "forbidden_foods":  None,
        "preference_scores": None,
        "preference_analysis": None,
        "supervisor_plan":  None,
        "optimization_ready": False,
        "weekly_plan":      None,
        "total_cost_krw":   None,
        "nutrition_score":  None,
        "final_report":     None,
    }

    # 그래프 빌드 및 실행
    app = build_graph()
    final_state = app.invoke(initial_state)

    # 결과 출력
    print_results(final_state)

    return final_state


def print_results(state: MealPlanState):
    """최종 결과 출력 + 파일 저장"""

    # ── 출력할 내용을 lines 리스트에 모음 ──────────
    lines = []
    def p(text=""):
        print(text)
        lines.append(text)

    p("\n" + "="*65)
    p(f"  ✅ [{state['cluster_name']}] 최적화 완료")
    p("="*65)

    p(f"\n  💰 주간 총 비용   : {state.get('total_cost_krw', 0):,.0f}원")
    p(f"  🥗 영양 충족률    : {state.get('nutrition_score', 0):.1f}%")

    # ── 주간 식단 표 ─────────────────────────────
    p("\n  📅 주간 식단:")
    weekly = state.get("weekly_plan", {})
    if weekly:
        p(f"  {'요일':<5} {'아침':<22} {'점심':<22} {'저녁':<22}")
        p("  " + "-"*70)
        for day, meals in weekly.items():
            b = str(meals.get("아침", ""))[:20]
            l = str(meals.get("점심", ""))[:20]
            d = str(meals.get("저녁", ""))[:20]
            p(f"  {day:<5} {b:<22} {l:<22} {d:<22}")
    else:
        p("  (식단 데이터 없음)")

    # ── 최종 보고서 전체 출력 ─────────────────────
    p("\n" + "="*65)
    p("  📋 최종 보고서 (전체)")
    p("="*65)
    report = state.get("final_report", "")
    if report:
        for line in report.split("\n"):
            p(f"  {line}")

    # ── 슈퍼바이저 계획 ───────────────────────────
    p("\n" + "="*65)
    p("  🎯 슈퍼바이저 계획")
    p("="*65)
    supervisor = state.get("supervisor_plan", "")
    if supervisor:
        for line in supervisor.split("\n"):
            p(f"  {line}")

    # ── 에이전트별 분석 결과 전체 출력 ───────────────
    agent_sections = [
        ("🏥 건강 에이전트 분석",  "health_analysis"),
        ("🥦 영양 에이전트 분석",  "nutrition_analysis"),
        ("💰 비용 에이전트 분석",  "budget_analysis"),
        ("📊 수급 에이전트 분석",  "supply_analysis"),
        ("😊 기호도 에이전트 분석", "preference_analysis"),
    ]
    for title, key in agent_sections:
        content = state.get(key, "")
        if content:
            p("\n" + "="*65)
            p(f"  {title}")
            p("="*65)
            for line in str(content).split("\n"):
                p(f"  {line}")

    # ── 금기 식품 목록 ────────────────────────────
    forbidden = state.get("forbidden_foods", [])
    if forbidden:
        p("\n" + "="*65)
        p("  🚫 금기 식품 목록")
        p("="*65)
        for food in forbidden:
            p(f"  • {food}")

    # ── 에이전트 메시지 요약 (중복 제거) ─────────────
    p("\n" + "="*65)
    p("  🤖 에이전트 메시지 요약")
    p("="*65)
    seen = set()
    for msg in state.get("messages", []):
        agent  = msg.get("agent", "")
        content = str(msg.get("content", ""))
        key = (agent, content[:50])         # 앞 50자가 같으면 중복으로 간주
        if key not in seen:
            seen.add(key)
            p(f"\n  [{agent.upper()}]")
            for line in content.split("\n")[:10]:  # 에이전트당 10줄
                p(f"    {line}")

    # ── 파일로 저장 ───────────────────────────────
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    cluster_name = state.get("cluster_name", "unknown").replace("·", "_").replace(" ", "_")
    filename    = f"report_{cluster_name}_{timestamp}.txt"

    os.makedirs("results", exist_ok=True)   # results 폴더 없으면 자동 생성
    filepath = os.path.join("results", filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  💾 결과 저장 완료: {filepath}")


def run_all_clusters():
    """전체 클러스터 순차 실행"""
    all_results = {}
    for cluster_id in CLUSTER_PROFILES.keys():
        result = run_pipeline(cluster_id)
        all_results[cluster_id] = result
    return all_results


if __name__ == "__main__":

    # 단일 클러스터 실행 (테스트용)
    result = run_pipeline(cluster_id=0)

    # 전체 클러스터 실행
    #all_results = run_all_clusters()