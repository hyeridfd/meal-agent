# tools/neo4j_tools.py
# =============================================
# GPT 에이전트가 직접 호출하는 Neo4j 도구 모음
# LangChain Tool 형식으로 정의
# =============================================

import os
import json
import pandas as pd
from dotenv import load_dotenv
from langchain.tools import tool
from neo4j import GraphDatabase

load_dotenv()

# ── Neo4j 드라이버 (전역 싱글톤) ─────────────
_driver = None

def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI"),
            auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
        )
    return _driver

def run_query(cypher: str, params: dict = {}) -> list[dict]:
    with get_driver().session(database=os.getenv("NEO4J_DATABASE", "foodgraph")) as session:
        result = session.run(cypher, params)
        records = [record.data() for record in result]
        # 메뉴명 따옴표 제거
        for r in records:
            if "menu_name" in r and isinstance(r["menu_name"], str):
                r["menu_name"] = r["menu_name"].strip('"')
        return records


# ══════════════════════════════════════════════
# 영양 에이전트용 도구
# ══════════════════════════════════════════════

@tool
def get_menu_nutrition_tool(menu_name: str = "") -> str:
    """
    Neo4j에서 메뉴별 영양성분을 조회합니다.
    menu_name이 비어있으면 전체 메뉴를 조회합니다.
    반환: 메뉴명, 에너지, 단백질, 지방, 탄수화물, 식이섬유, 당류, 나트륨
    """
    if menu_name:
        cypher = """
        MATCH (f:Food)-[rel:HAS_INGREDIENT]->(r:Recipe)-[:CONTAINS]->(n:Nutrition)
        WHERE f.title = $menu_name
        RETURN
            f.title                                    AS menu_name,
            sum(rel.nutri_weight * n.energy   / 100)   AS energy_kcal,
            sum(rel.nutri_weight * n.protein  / 100)   AS protein_g,
            sum(rel.nutri_weight * n.fat      / 100)   AS fat_g,
            sum(rel.nutri_weight * n.carb     / 100)   AS carb_g,
            sum(rel.nutri_weight * n.fiber    / 100)   AS fiber_g,
            sum(rel.nutri_weight * n.sugar    / 100)   AS sugar_g,
            sum(rel.nutri_weight * n.sodium   / 100)   AS sodium_mg
        """
        records = run_query(cypher, {"menu_name": menu_name})
    else:
        cypher = """
        MATCH (f:Food)-[rel:HAS_INGREDIENT]->(r:Recipe)-[:CONTAINS]->(n:Nutrition)
        RETURN
            f.title                                    AS menu_name,
            sum(rel.nutri_weight * n.energy   / 100)   AS energy_kcal,
            sum(rel.nutri_weight * n.protein  / 100)   AS protein_g,
            sum(rel.nutri_weight * n.fat      / 100)   AS fat_g,
            sum(rel.nutri_weight * n.carb     / 100)   AS carb_g,
            sum(rel.nutri_weight * n.fiber    / 100)   AS fiber_g,
            sum(rel.nutri_weight * n.sugar    / 100)   AS sugar_g,
            sum(rel.nutri_weight * n.sodium   / 100)   AS sodium_mg
        ORDER BY f.title
        """
        records = run_query(cypher)

    if not records:
        return "조회 결과 없음"
    return json.dumps(records[:20], ensure_ascii=False, default=str)


# ══════════════════════════════════════════════
# 비용 에이전트용 도구
# ══════════════════════════════════════════════

@tool
def get_menu_cost_tool(menu_name: str = "") -> str:
    """
    Neo4j에서 메뉴별 식재료 원가를 조회합니다.
    menu_name이 비어있으면 전체 메뉴 원가를 조회합니다.
    반환: 메뉴명, 원가(원)
    """
    where = "WHERE f.title = $menu_name" if menu_name else ""
    cypher = f"""
    MATCH (f:Food)-[rel:HAS_INGREDIENT]->(r:Recipe)-[:CONTAINS]->(n:Nutrition),
          (r)-[:MAPPED_TO]-(p:Product)
    {where}
    RETURN
        f.title                                AS menu_name,
        sum(rel.weight * (p.unit_price / 100)) AS cost_krw
    ORDER BY f.title
    """
    params = {"menu_name": menu_name} if menu_name else {}
    records = run_query(cypher, params)

    if not records:
        return "원가 데이터 없음"
    return json.dumps(records[:20], ensure_ascii=False, default=str)


# ══════════════════════════════════════════════
# 수급 에이전트용 도구
# ══════════════════════════════════════════════

@tool
def get_product_prices_tool(ingredient_name: str = "") -> str:
    """
    Neo4j에서 식재료 납품단가를 조회합니다.
    ingredient_name이 비어있으면 전체 식재료를 조회합니다.
    반환: 식재료명, 납품단가, 단위중량
    """
    where = "WHERE r.name = $name" if ingredient_name else ""
    cypher = f"""
    MATCH (r:Recipe)-[:MAPPED_TO]-(p:Product)
    {where}
    RETURN
        r.name              AS ingredient_name,
        p.unit_price        AS unit_price,
        p.unit_weight_g     AS unit_weight_g,
        (p.unit_price / 100.0) AS price_per_gram
    ORDER BY r.name
    """
    params = {"name": ingredient_name} if ingredient_name else {}
    records = run_query(cypher, params)

    if not records:
        return "납품단가 데이터 없음"
    return json.dumps(records[:20], ensure_ascii=False, default=str)


@tool
def find_alternative_ingredients_tool(ingredient_name: str) -> str:
    """
    특정 식재료와 같은 카테고리의 대체 식재료를 찾습니다.
    가격이 더 저렴하고 영양이 유사한 대체재를 반환합니다.
    ingredient_name: 대체재를 찾을 식재료명
    """
    cypher = """
    MATCH (n:Nutrition {name: $name})-[:BELONGS_TO]->(c:Category)
          <-[:BELONGS_TO]-(n2:Nutrition)
    WHERE n2.name <> $name
    OPTIONAL MATCH (n2)<-[:CONTAINS]-(r2:Recipe)-[:MAPPED_TO]-(p:Product)
    RETURN
        n2.name         AS alternative_name,
        c.name          AS category,
        n2.protein      AS protein_per_100g,
        n2.energy       AS energy_per_100g,
        p.unit_price    AS unit_price
    LIMIT 5
    """
    records = run_query(cypher, {"name": ingredient_name})

    if not records:
        return f"'{ingredient_name}'의 대체 식재료를 찾을 수 없음"
    return json.dumps(records, ensure_ascii=False, default=str)


# ══════════════════════════════════════════════
# 건강 에이전트용 도구
# ══════════════════════════════════════════════

@tool
def get_disease_guidelines_tool(disease_name: str) -> str:
    """
    Neo4j disease DB에서 특정 질환의 임상 영양 가이드라인을 조회합니다.
    disease_name: 질환명 (예: 당뇨병, 고혈압, 근감소증)
    반환: 챕터, 섹션, 권고 내용
    """
    cypher = """
    MATCH (ch:Chapter)-[:HAS_SECTION]->(s:Section)-[:HAS_RECOMMENDATION]->(r:Recommendation)
    WHERE ch.disease = $disease OR s.disease = $disease OR r.disease = $disease
    RETURN
        ch.title AS chapter,
        s.title  AS section,
        r.content AS recommendation
    LIMIT 5
    """
    records = run_query(cypher, {"disease": disease_name})

    if not records:
        return f"'{disease_name}' 관련 가이드라인 없음"
    return json.dumps(records, ensure_ascii=False, default=str)


@tool
def get_all_menus_tool(texture_filter: str = "") -> str:
    """
    Neo4j에서 전체 메뉴 목록을 조회합니다.
    texture_filter: 텍스처 필터 (예: '연식', '죽식', '' = 전체)
    반환: 메뉴명, 텍스처 정보
    """
    where = "WHERE f.texture = $texture" if texture_filter else ""
    cypher = f"""
    MATCH (f:Food)
    {where}
    RETURN f.title AS menu_name, f.texture AS texture
    ORDER BY f.title
    """
    params = {"texture": texture_filter} if texture_filter else {}
    records = run_query(cypher, params)

    if not records:
        return "메뉴 없음"
    # 메뉴 이름만 리스트로
    menu_names = [r["menu_name"] for r in records if r.get("menu_name")]
    return json.dumps({"total": len(menu_names), "menus": menu_names}, ensure_ascii=False)
