"""라벨 데이터 + rules/accident_types.csv → rules/code_maps.json (코드 → 이름 사전)

- accident_object, accident_place: 유형표의 코드·이름 그대로 (유형표가 라벨 폴더명 다수결로 정한 값)
- accident_place_feature, vehicle_a_progress_info, vehicle_b_progress_info: 공식 코드 정의(별첨 ②)가 없어 역추적한다
    1. 사고 대상 4종 전체 라벨 중 유형표의 사고 대상·장소가 라벨과 일치하는 파일만 쓴다
    2. 유형마다 라벨의 대표 코드(최빈값)와 유형표 글자를 짝짓는다
    3. 코드마다 파일 수 가중 다수결로 글자 하나를 고른다 (글자 비교는 유형표의 *_key 열)
- 데이터에 대표 코드로 나오지 않는 코드(-1 포함)는 사전에 넣지 않는다

필요: pandas
사용 (저장소 루트에서):
    python rules/build_code_maps.py data/labels rules/accident_types.csv rules/code_maps.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

LABEL_DIR, TYPES_CSV, OUT = map(Path, sys.argv[1:4])

CODE_COLS = {                      # 라벨 컬럼 → 유형표 글자 컬럼
    "accident_place_feature": "place_feature",
    "vehicle_a_progress_info": "a_progress",
    "vehicle_b_progress_info": "b_progress",
}

types = pd.read_csv(TYPES_CSV)

# ---- 라벨 (사고 대상 4종 전체)
rows = []
for p in LABEL_DIR.glob("*/*/*.json"):
    v = json.loads(p.read_text(encoding="utf-8"))["video"]
    rows.append({"traffic_accident_type": v.get("traffic_accident_type", v.get("accident_type")),
                 "accident_object": v["accident_object"], "accident_place": v["accident_place"],
                 **{c: v[c] for c in CODE_COLS}})
lab_all = pd.DataFrame(rows)

lab = lab_all.merge(
    types[["accident_type", "accident_object", "accident_place"]]
    .rename(columns={"accident_type": "traffic_accident_type", "accident_object": "t_obj", "accident_place": "t_place"}),
    on="traffic_accident_type", how="left")
lab = lab[(lab["accident_object"] == lab["t_obj"]) & (lab["accident_place"] == lab["t_place"])]
print(f"역추적 대상: {len(lab)} / {len(lab_all)}건")


def derive(code_col, text_col):
    g = lab.groupby("traffic_accident_type")[code_col]
    per = pd.DataFrame({"code": g.agg(lambda s: s.mode().iat[0]), "n": g.size()})
    per = per.join(types.set_index("accident_type")[[text_col, f"{text_col}_key"]].set_axis(["text", "key"], axis=1))
    per = per.sort_values("n", ascending=False)          # 같은 key면 파일이 많은 유형의 표기를 대표로
    votes = (per.reset_index().groupby(["code", "key"])
             .agg(text=("text", "first"), n_files=("n", "sum"), n_types=("n", "size"),
                  types=("traffic_accident_type", lambda s: sorted(int(x) for x in s)))
             .reset_index())
    votes["share"] = (votes["n_files"] / votes.groupby("code")["n_files"].transform("sum")).round(4)
    votes = votes.sort_values(["code", "n_files"], ascending=[True, False])
    best = votes.drop_duplicates("code")
    lost = votes.drop(best.index)                        # 다수결에서 진 짝 (라벨 오류 후보)
    return best.set_index("code"), lost


def names(code_col, name_col):
    return {int(c): n for c, n in types.groupby(code_col)[name_col].first().items()}


code_maps = {
    "source": "AI Hub 교통사고 영상 라벨 + rules/accident_types.csv",
    "built_by": "rules/build_code_maps.py",
    "note": "accident_object/place는 라벨 폴더명 다수결, 나머지는 사고 유형 ↔ 대표 코드 역추적 (공식 별첨 아님)",
    "accident_object": names("accident_object", "accident_object_name"),
    "accident_place": names("accident_place", "accident_place_name"),
}

problems = []
for code_col, text_col in CODE_COLS.items():
    best, lost = derive(code_col, text_col)
    code_maps[code_col] = {
        int(c): {"text": r.text, "key": r.key, "n_files": int(r.n_files), "n_types": int(r.n_types),
                 "share": float(r.share), "types": r.types}
        for c, r in best.iterrows()
    }
    dup_key = best[best["key"].duplicated(keep=False)]
    if len(dup_key):
        problems.append(f"{code_col}: 같은 글자가 여러 코드에 붙음 {dup_key.index.tolist()}")
    undecoded = sorted(int(x) for x in set(lab_all[code_col].unique()) - set(best.index))
    coverage = lab_all[code_col].isin(best.index).mean()
    print(f"\n[{code_col}] 해석 {len(best)} / 데이터 코드 {lab_all[code_col].nunique()}, "
          f"파일 커버리지 {coverage:.2%}, 미해석 {undecoded}")
    for _, r in lost.iterrows():
        print(f"  다수결에서 진 짝: 코드 {r.code} = '{r.text}' ({r.n_files}건, 유형 {r.types})")

print("\n검증 문제:", problems or "없음")
OUT.write_text(json.dumps(code_maps, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved:", OUT)
