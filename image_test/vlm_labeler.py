"""모델 응답에서 사물명과 속성을 추출한다."""
import json
import re


def _repair_truncated_json(t):
    """닫히지 않은 문자열/괄호를 닫아 파싱 재시도(2차 방어). 실패 시 None."""
    s = t
    if len(re.findall(r'(?<!\\)"', s)) % 2 == 1:   # 미닫힌 문자열
        s += '"'
    s += "]" * max(0, s.count("[") - s.count("]"))
    s += "}" * max(0, s.count("{") - s.count("}"))
    try:
        return json.loads(s)
    except Exception:
        return None


def _extract_json(text):
    t = text.strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(t[start:end + 1])
        except Exception:
            pass
    if t.startswith("{"):
        return _repair_truncated_json(t)
    return None


UNIDENTIFIED = "미상"

# 불확실한 VLM이 내놓는 총칭. 그래프에 클래스로 실리면 아무 정보가 없고, 특히 '사물'은
# 온톨로지 루트 클래스라 정상 분류처럼 보여 조용히 오염된다 → UNIDENTIFIED로 정규화.
# 정확 일치만 본다: '사물함'(locker)처럼 총칭을 포함하는 진짜 사물을 죽이지 않기 위함.
GENERIC_CLASSES = frozenset({
    "사물", "물건", "물체", "개체", "대상",
    "object", "objects", "thing", "things", "item", "items",
})


def _normalize_class(cls):
    """총칭이면 UNIDENTIFIED로. 정확 일치(trim·소문자)만 — 부분일치 금지."""
    return UNIDENTIFIED if cls.strip().lower() in GENERIC_CLASSES else cls


def parse_label_response(text):
    """VLM 텍스트 응답 → {class, description, attributes, confidence, raw}. JSON 우선, 실패 시 휴리스틱.
    총칭 class는 UNIDENTIFIED로 정규화한다(description·confidence는 보존)."""
    raw = text if isinstance(text, str) else str(text)
    obj = _extract_json(raw)
    if isinstance(obj, dict):
        cls = obj.get("class") or obj.get("label") or "unknown"
        desc = obj.get("description")
        attrs = obj.get("attributes") or {}
        if not isinstance(attrs, dict):
            attrs = {"value": attrs}
        conf = obj.get("confidence")
        try:
            conf = float(conf) if conf is not None else None
        except (TypeError, ValueError):
            conf = None
        return {"class": _normalize_class(str(cls)),
                "description": (str(desc) if desc is not None else None),
                "attributes": attrs, "confidence": conf, "raw": raw}
    # JSON 복구 실패: 원문 블롭을 class에 넣지 않는다(따옴표 값 우선 회수).
    m = re.search(r'"class"\s*:\s*"([^"]+)"', raw)
    if not m:
        m = re.search(r"class\s*[:=]\s*([A-Za-z0-9_ \-가-힣]+)", raw, re.IGNORECASE)
    cls = m.group(1).strip() if m else "unknown"
    dm = re.search(r'"description"\s*:\s*"([^"]*)', raw)
    desc = dm.group(1).strip() if (dm and dm.group(1).strip()) else None
    return {"class": _normalize_class(cls), "description": desc,
            "attributes": {}, "confidence": None, "raw": raw}


def parse_scene_response(text):
    """VLM 장면 서술 응답 → {objects, description, raw}. JSON 실패 시 원문을 서술로."""
    raw = text if isinstance(text, str) else str(text)
    obj = _extract_json(raw)
    if isinstance(obj, dict):
        objs = obj.get("objects") or []
        if not isinstance(objs, list):
            objs = [objs]
        desc = obj.get("description")
        return {"objects": [str(o) for o in objs],
                "description": (str(desc) if desc else ""), "raw": raw}
    fallback = "" if raw.strip().startswith("{") else raw.strip()   # 잘린 JSON 조각은 서술로 흘리지 않음
    return {"objects": [], "description": fallback, "raw": raw}
