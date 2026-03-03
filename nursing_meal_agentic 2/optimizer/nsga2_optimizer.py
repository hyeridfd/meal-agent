# optimizer/nsga2_optimizer.py
# =============================================
# NSGA-II 최적화 (에이전트들의 분석 결과를 입력으로 사용)
# =============================================

import numpy as np
import json
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from agents.state import MealPlanState
from config.settings import (
    NSGA2_CONFIG, BUDGET_PER_DAY_KRW,
    DAYS_PER_WEEK, MEALS_PER_DAY, KOREAN_DRI_ELDERLY
)


class MealPlanProblem(Problem):
    def __init__(self, menu_names, cost_array, nutrition_matrix,
                 preference_scores, dri_min, dri_max, budget_limit):
        self.menu_names = menu_names
        self.cost_array = cost_array
        self.nutrition_matrix = nutrition_matrix
        self.preference_scores = preference_scores
        self.dri_min = dri_min
        self.dri_max = dri_max
        self.budget_limit = budget_limit
        self.n_meals = MEALS_PER_DAY * DAYS_PER_WEEK  # 21식

        n_var    = len(menu_names)
        n_obj    = 3   # 비용, 영양미달, 기호도
        n_constr = len(dri_min) + 2  # 영양 최소 + 예산 + 선택수

        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr,
                         xl=0, xu=1, vtype=bool)

    def _evaluate(self, x, out, *args, **kwargs):
        pop_size = x.shape[0]
        F = np.zeros((pop_size, 3))
        G = np.zeros((pop_size, self.n_constr))

        for i in range(pop_size):
            sel = x[i].astype(bool)
            total_cost = self.cost_array[sel].sum()
            total_nutr = self.nutrition_matrix[sel].sum(axis=0)
            scores     = np.minimum(total_nutr / np.maximum(self.dri_min, 1e-9), 1.0)
            avg_pref   = self.preference_scores[sel].mean() if sel.any() else 0

            F[i] = [total_cost, 1.0 - scores.mean(), -avg_pref]

            # 영양 최소 제약
            for j in range(len(self.dri_min)):
                G[i, j] = self.dri_min[j] - total_nutr[j]

            # 예산 제약
            G[i, -2] = total_cost - self.budget_limit
            # 선택수 제약 (±2 허용)
            G[i, -1] = abs(sel.sum() - self.n_meals) - 2

        out["F"] = F
        out["G"] = G


def run_optimization(state: MealPlanState) -> MealPlanState:
    """NSGA-II 최적화 실행 노드"""
    print(f"\n⚙️  [NSGA-II] 클러스터 {state['cluster_id']} 최적화 실행 중...")

    menu_nutrition = state.get("menu_nutrition", [])
    menu_costs     = state.get("menu_costs", [])
    dri_constraints = state.get("dri_constraints", {})
    preference_scores = state.get("preference_scores", {})
    forbidden = state.get("forbidden_foods", [])

    if not menu_nutrition:
        print("  ⚠ 영양 데이터 없음 → 최적화 건너뜀")
        return {**state, "weekly_plan": {}, "total_cost_krw": 0, "nutrition_score": 0}

    # ── 메뉴 풀 구성 ──────────────────────────
    cost_map = {m["menu_name"]: m.get("cost_krw", 2500) for m in menu_costs}
    menu_names, costs, nutritions, prefs = [], [], [], []

    nutrient_keys = [k for k in KOREAN_DRI_ELDERLY.keys() if k in (menu_nutrition[0] if menu_nutrition else {})]

    for m in menu_nutrition:
        name = m.get("menu_name", "")
        if not name or name in forbidden:
            continue
        menu_names.append(name)
        costs.append(cost_map.get(name, 2500))
        nutritions.append([m.get(k, 0) or 0 for k in nutrient_keys])
        prefs.append(preference_scores.get(name, 3.5))

    if len(menu_names) < MEALS_PER_DAY * DAYS_PER_WEEK:
        print(f"  ⚠ 메뉴 수 부족 ({len(menu_names)}개)")
        return {**state, "weekly_plan": {}, "total_cost_krw": 0, "nutrition_score": 0}

    cost_arr  = np.array(costs, dtype=float)
    nutr_mat  = np.array(nutritions, dtype=float)
    pref_arr  = np.array(prefs, dtype=float)

    # 주간 DRI 기준
    dri_min = np.array([dri_constraints.get(k, {}).get("min", 0) * DAYS_PER_WEEK
                        for k in nutrient_keys])
    dri_max = np.array([dri_constraints.get(k, {}).get("max", 999999) * DAYS_PER_WEEK
                        for k in nutrient_keys])
    budget_weekly = BUDGET_PER_DAY_KRW * DAYS_PER_WEEK

    # ── NSGA-II 실행 ──────────────────────────
    problem = MealPlanProblem(menu_names, cost_arr, nutr_mat,
                               pref_arr, dri_min, dri_max, budget_weekly)
    algorithm = NSGA2(
        pop_size=NSGA2_CONFIG["pop_size"],
        sampling=BinaryRandomSampling(),
        crossover=SBX(prob=0.9),
        mutation=BitflipMutation(prob=0.1),
        eliminate_duplicates=True,
    )
    result = minimize(problem, algorithm,
                      get_termination("n_gen", NSGA2_CONFIG["n_gen"]),
                      seed=NSGA2_CONFIG["seed"], verbose=False)

    # ── 최적해 선택 ───────────────────────────
    F_norm = (result.F - result.F.min(0)) / (result.F.ptp(0) + 1e-9)
    best_idx = F_norm.sum(axis=1).argmin()
    selected = result.X[best_idx].astype(bool)
    selected_menus = [m for m, s in zip(menu_names, selected) if s]

    # 주간 식단 배열
    days = ["월", "화", "수", "목", "금", "토", "일"]
    meal_types = ["아침", "점심", "저녁"]
    weekly_plan, it = {}, iter(selected_menus)
    for day in days:
        weekly_plan[day] = {}
        for meal in meal_types:
            try:
                weekly_plan[day][meal] = next(it)
            except StopIteration:
                weekly_plan[day][meal] = "미지정"

    total_cost = float(result.F[best_idx, 0])
    nutr_score = (1 - float(result.F[best_idx, 1])) * 100

    print(f"  ✅ 최적화 완료! 비용: {total_cost:,.0f}원 | 영양충족률: {nutr_score:.1f}%")

    return {
        **state,
        "weekly_plan": weekly_plan,
        "total_cost_krw": total_cost,
        "nutrition_score": nutr_score,
    }
