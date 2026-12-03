"""AI Hub 교통사고 영상 데이터 data_description.pdf 사고 유형표(7~19쪽) → rules/accident_types.csv

- 글자 좌표로 열을 나누고, 유형 번호(오른쪽 끝 열)를 행 기준점으로 삼아 나머지 글자를 붙인다.
- 페이지 맨 위에서 기준점과 떨어진 글자는 이전 페이지 마지막 행의 이어짐으로 본다.
- 사고 대상·장소 코드는 라벨 폴더명 다수결로 정한다 (notebooks/01_label_structure.ipynb 4단계와 같은 방식).
- 장소 특징·A/B 진행 글자는 PDF 원문 그대로 두고, 비교용 정규화 글자를 *_key 열에 따로 둔다
  (PDF 안에서 같은 뜻이 유형마다 다르게 적혀 있음: "(마주보며) 직진" / "[마주보며]직진" 등).
- 검증: 유형 0~433 연속, 빈 칸 없음, A+B=100. 문제가 있으면 출력한다.

필요: pymupdf, pandas
사용 (저장소 루트에서):
    python rules/build_accident_types.py data/data_description.pdf data/labels rules/accident_types.csv
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pymupdf

PDF, LABEL_DIR, OUT = map(Path, sys.argv[1:4])

# 열 경계 (x 좌표, 7쪽 머리글 기준)
COLS = [("object", 100, 150), ("place", 150, 205), ("feature", 205, 281),
        ("a", 281, 378), ("b", 378, 472), ("rate_a", 472, 505),
        ("rate_b", 505, 539), ("type", 539, 575)]
PAGES = range(6, 19)          # 0-index: 7~19쪽
TABLE_TOP_P7 = 670            # 7쪽은 머리글 아래부터
ROW_HALF = 12                 # 기준점에서 이 거리 안의 글자만 같은 행

def col_of(x):
    for name, lo, hi in COLS:
        if lo <= x < hi:
            return name
    return None

doc = pymupdf.open(PDF)
rows = []                     # {type, page, y, cells: {col: [(y, x, text)]}}
for pno in PAGES:
    words = [w for w in doc[pno].get_text("words") if w[4].strip() and w[4] != "　"]
    if pno == 6:
        words = [w for w in words if w[1] > TABLE_TOP_P7]
    anchors = sorted(((w[1], int(w[4])) for w in words
                      if col_of(w[0]) == "type" and re.fullmatch(r"\d+", w[4])))
    page_rows = [{"type": t, "page": pno + 1, "y": y, "cells": defaultdict(list)} for y, t in anchors]
    for w in words:
        c = col_of(w[0])
        if c in (None, "type") or not page_rows:
            continue
        y = w[1]
        near = min(page_rows, key=lambda r: abs(r["y"] - y))
        if abs(near["y"] - y) <= ROW_HALF:
            near["cells"][c].append((y, w[0], w[4]))
        elif y < page_rows[0]["y"] and rows:          # 페이지 맨 위: 이전 페이지 마지막 행의 이어짐
            rows[-1]["cells"][c].append((y + 10_000, w[0], w[4]))
    rows.extend(page_rows)

def join(cell):
    return " ".join(t for _, _, t in sorted(cell)).strip()

recs = []
for r in rows:
    c = {k: join(v) for k, v in r["cells"].items()}
    recs.append({"accident_type": r["type"], "pdf_page": r["page"],
                 "pdf_object": c.get("object", ""), "place_text": c.get("place", ""),
                 "place_feature": c.get("feature", ""), "a_progress": c.get("a", ""),
                 "b_progress": c.get("b", ""), "rate_a": c.get("rate_a", ""), "rate_b": c.get("rate_b", "")})
t = pd.DataFrame(recs).sort_values("accident_type").reset_index(drop=True)

# ---- 라벨 데이터: 사고 대상·장소 코드와 이름 (폴더명 다수결, 노트북 4단계와 같은 방식)
lab = []
for p in LABEL_DIR.glob("*/*/*.json"):
    v = json.loads(p.read_text(encoding="utf-8"))["video"]
    o, pl = p.parent.name.split("_", 1)
    lab.append({"folder_object": o, "folder_place": pl, "obj": v["accident_object"],
                "place": v["accident_place"],
                "type": v.get("traffic_accident_type", v.get("accident_type"))})
lab = pd.DataFrame(lab)
CODE_OBJECT = {int(c): n for n, c in pd.crosstab(lab.folder_object, lab.obj).idxmax(axis=1).items()}
CODE_PLACE = {int(c): n for n, c in pd.crosstab(lab.folder_place, lab.place).idxmax(axis=1).items()}
OBJECT_CODE = {v: k for k, v in CODE_OBJECT.items()}
PLACE_CODE = {v: k for k, v in CODE_PLACE.items()}
nospace = lambda s: re.sub(r"\s+", "", s)

# ---- 사고 대상: PDF 첫 칸은 블록 첫 행에만 있음 → 앞 값을 이어 씀
t["pdf_object"] = t["pdf_object"].map(nospace).replace("", pd.NA).ffill()

# 데이터 다수결 (파일 3건 이상인 유형)
data_obj = lab.groupby("type")["obj"].agg(lambda s: (s.mode().iat[0], len(s), (s == s.mode().iat[0]).mean()))
t["data_object"] = t["accident_type"].map(lambda k: CODE_OBJECT[data_obj[k][0]] if k in data_obj.index and data_obj[k][1] >= 3 else pd.NA)
t["accident_object_name"] = t["data_object"].fillna(t["pdf_object"])
t["object_source"] = t["data_object"].notna().map({True: "data", False: "pdf"})

# 수동 지정: PDF 첫 칸이 '고속도로'로 읽히고 라벨 데이터에도 없는 유형 (B가 보행자)
MANUAL_OBJECT = {196: "차대보행자", 197: "차대보행자"}
m = t["accident_type"].isin(MANUAL_OBJECT)
t.loc[m, "accident_object_name"] = t.loc[m, "accident_type"].map(MANUAL_OBJECT)
t.loc[m, "object_source"] = "manual"
t["accident_object"] = t["accident_object_name"].map(OBJECT_CODE)

# ---- 장소: 공백 제거 후 폴더명 표기와 맞춤
t["accident_place_name"] = t["place_text"].map(nospace).replace("", pd.NA).ffill()
t["accident_place"] = t["accident_place_name"].map(PLACE_CODE)

for c in ["rate_a", "rate_b"]:
    t[c] = pd.to_numeric(t[c], errors="coerce").astype("Int64")

# ---- 비교용 정규화 글자: 공백 제거, 괄호 [] 《》 → (), 가운뎃점·마침표 제거, PDF 오타 수정
TYPO = {"좌회진": "좌회전"}

def norm_key(s):
    s = nospace(str(s))
    s = s.translate(str.maketrans({"[": "(", "]": ")", "《": "(", "》": ")", "·": None, ".": None}))
    for wrong, right in TYPO.items():
        s = s.replace(wrong, right)
    return s

for c in ["place_feature", "a_progress", "b_progress"]:
    t[f"{c}_key"] = t[c].map(norm_key)

# 저장할 열 (pdf_object는 아래 검증에만 쓰고 저장하지 않음)
cols = ["accident_type", "accident_object", "accident_object_name", "accident_place", "accident_place_name",
        "place_feature", "a_progress", "b_progress", "place_feature_key", "a_progress_key", "b_progress_key",
        "rate_a", "rate_b", "object_source", "pdf_page"]

# ---- 검증
problems = []
missing = sorted(set(range(434)) - set(t.accident_type))
if missing: problems.append(f"빠진 유형 번호: {missing}")
dup = t.accident_type[t.accident_type.duplicated()].tolist()
if dup: problems.append(f"중복 유형 번호: {dup}")
for c in ["place_feature", "a_progress", "b_progress", "accident_place", "accident_object", "rate_a", "rate_b"]:
    bad = t.loc[t[c].isna() | (t[c].astype(str).str.strip() == ""), "accident_type"].tolist()
    if bad: problems.append(f"{c} 비어 있음: {bad}")
bad = t.loc[(t.rate_a + t.rate_b) != 100, "accident_type"].tolist()
if bad: problems.append(f"A+B != 100: {bad}")
combo = ["accident_object", "accident_place", "place_feature_key", "a_progress_key", "b_progress_key"]
dup_combo = t[t.duplicated(combo, keep=False)].accident_type.tolist()
if dup_combo: problems.append(f"다섯 가지 조합이 같은 유형: {dup_combo}")
diff = t.loc[(t.object_source == "data") & (t.accident_object_name != t.pdf_object),
             ["accident_type", "pdf_object", "accident_object_name"]]
print("검증 문제:", problems or "없음")
print("PDF 사고대상과 데이터 다수결이 다른 유형:\n", diff.to_string(index=False) if len(diff) else "없음")
print(t.groupby(["accident_object_name", "accident_place_name"]).accident_type.agg(["min", "max", "size"]).to_string())

t[cols].to_csv(OUT, index=False, encoding="utf-8-sig")
print("saved:", OUT, len(t), "행", len(cols), "열")
