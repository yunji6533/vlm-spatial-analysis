"""누락 후보 재검색과 마스크 기반 검출 결과 병합."""
from collections import Counter

from vocab_validation import norm_label
from .attached_parts import box_area, separate_masks
from .label_mapping import canonical_name


def label_verdict(term, exclude):
    blocked = {norm_label(item) for item in exclude}
    return "kept" if term.strip() and norm_label(term) not in blocked else "excluded"


def focused_queries(space, vocab, exclude, rows):
    """긴 팩에서 누락되기 쉬운 시설을 짧은 검색어 묶음으로 보충한다."""
    if len(vocab) <= 4:
        return
    if space in {"마트", "대형마트", "슈퍼마켓", "슈퍼"}:
        groups = [{"안내판": "hanging sign", "쇼핑 카트": "shopping cart", "진열대": "supermarket shelf"}]
    elif space in {"놀이터", "어린이 놀이터"}:
        groups = [{"흔들말": "animal spring rider", "놀이기구": "rocking playground toy"}, {"벤치": "park bench"}]
    else:
        return
    seen = {row.get("class_ko") for row in rows if row.get("verdict") != "excluded"
            and (row.get("class_ko") != "벤치" or (row.get("score") or 0) >= .4)}
    for group in groups:
        query = {ko: en for ko, en in group.items() if ko in vocab
                 and all(label_verdict(term, exclude) == "kept" for term in (ko, en, vocab[ko]))}
        if query and not seen.issuperset(query):
            yield query


def merge_scene_detections(frame, extra, vocab, *, focused=False):
    """검출기에 다시 잡힌 위치만 받아들이고, 서로 다른 위치의 같은 종류는 유지한다."""
    if (frame["width"], frame["height"]) != (extra["width"], extra["height"]):
        raise ValueError("재검출 사진 크기 불일치")
    rows = frame["detections"]
    for row in sorted(extra["detections"], key=lambda x: x.get("score") or 0, reverse=True):
        # 긴 목록의 약한 컴퓨터 후보와 위치가 완전히 같으면 더 강한 모니터 후보를 한 번만 판독한다.
        if row.get("class_en") == "computer monitor" and row.get("class_ko") == "모니터":
            for i, old in enumerate(rows):
                if (old.get("class_en") == "desktop computer" and old["box"] == row["box"]
                        and (old.get("score") or 0) < .4 and (row.get("score") or 0) > (old.get("score") or 0)):
                    rows[i] = {**row, "source": "recheck"}
        # 같은 영역을 다른 검색어로 다시 검출하면 위치를 중복 추가하지 않고 판독 근거만 보존한다.
        if focused and row.get("class_ko") and box_area(row["box"]):
            same = next((old for old in rows if old["box"] == row["box"]
                         and not separate_masks(frame, row, old)), None)
            if same is not None:
                if same.get("class_ko") != row["class_ko"]:
                    same.setdefault("focused_names", []).append(row["class_ko"])
                continue
        if not box_area(row["box"]) or any(
                _covered(row["box"], None, [other], phrase=row.get("class_en"))
                and not separate_masks(frame, row, other) for other in rows):
            continue
        name = row.get("class_ko")
        rows.append({**row, "source": "recheck" if name in vocab else "photo"})


def concentrated(rows):
    """같은 검색어가 반복되어 다른 종류가 묻힌 장면만 재검색한다."""
    counts = Counter(norm_label(r.get("class_en") or r.get("class_ko") or "") for r in rows)
    counts.pop("", None)
    top = [n for _, n in counts.most_common(3)]
    # 소수 상품처럼 다른 종류도 많은 장면은 전체 사진의 누락 탐색을 유지한다.
    return bool(top and top[0] >= 8 and 3 * top[0] >= 2 * len(rows)
                and sum(top) >= len(rows) * 0.85)


_FITTINGS = {"frame", "handle", "knob", "lid", "cap", "hinge", "leg", "backrest", "shade", "base", "wheel", "rope"}


def _fitting_parent(phrase):
    parent, _, head = norm_label(phrase or "").rpartition(" ")
    return parent if head in _FITTINGS else ""


def _same_fixture(box, name, phrase, other, row, intersection):
    """겹친 본체와 부속 영역만 비교한다. 가까이 놓인 동종 사물은 별개다."""
    other_en = norm_label(row.get("class_en") or "")
    parent = _fitting_parent(phrase)
    small = min(box_area(box), box_area(other))
    if parent and (parent == other_en or other_en.endswith(" " + parent)):
        # 마스크 없이 장면에서만 제안한 틀은 본체보다 넓거나 양옆으로 갈라져 잡히기도 한다.
        return intersection >= 0.35 * small or (parent in {"door", "window"} and phrase.endswith(" frame"))
    # 갓·발 등 끝부분만 잡힌 포괄명은 본체의 짧은 축을 대부분 덮을 때만 통합한다.
    ko = row.get("class_ko") or ""
    if not (ko.endswith(" " + name) or (phrase and other_en.endswith(" " + norm_label(phrase)))):
        return False
    if intersection < 0.20 * small or box_area(box) >= box_area(other):
        return False
    axis = 0 if other[2] - other[0] <= other[3] - other[1] else 1
    span = other[axis+2] - other[axis]
    overlap = min(box[axis+2], other[axis+2]) - max(box[axis], other[axis])
    return overlap >= 0.8 * span and box[axis+2] - box[axis] <= 1.5 * span


def _covered(box, name, rows, *, phrase=None):
    for row in rows:
        other = row["box"]
        intersection = box_area((max(box[0], other[0]), max(box[1], other[1]),
                                 min(box[2], other[2]), min(box[3], other[3])))
        if name and _same_fixture(box, name, phrase, other, row, intersection):
            return True
        same_phrase = phrase and f" {norm_label(phrase)} " in f" {norm_label(row.get('class_en') or '')} "
        if (name and (canonical_name(row.get("class_ko") or "") == canonical_name(name) or same_phrase)
                and intersection >= 0.5 * min(box_area(box), box_area(other))):
            return True
        union = box_area(box) + box_area(other) - intersection
        if intersection / union >= 0.65:
            return True
        if name and intersection >= 0.9 * box_area(other) and box_area(other) >= 0.27 * box_area(box):
            return True
        if row.get("source") in ("photo", "recheck") and (name or phrase and phrase == row.get("class_en")):
            small, big = sorted((box_area(box), box_area(other)))
            # 점수순 재검출에서 같은 검색어의 더 느슨한 외곽 박스가 본체를 다시 감싸는 경우.
            if (not name and box_area(box) > small and intersection >= 0.9 * small
                    and small >= 0.25 * big):
                return True
            if name and intersection >= 0.9 * box_area(box) and box_area(box) >= 0.2 * big:
                return True
            if intersection >= 0.8 * small and small >= 0.35 * big:
                return True
            # 장면 보충 박스는 넓게 잡힐 수 있다. 같은 검색 구절까지 겹치는 경우만 통합한다.
            if (name and phrase and intersection >= 0.6 * small and small >= 0.35 * big
                    and f" {norm_label(phrase)} " in f" {norm_label(row.get('class_en') or '')} "):
                return True
    return False


def enclosing_object(box, rows):
    """부분 검출에 본체 문맥을 제공한다. 위치만으로 부품을 확정하지 않는다."""
    matches = []
    for row in rows:
        if "scene_crop" not in row:
            continue
        # 판독을 위해 확장한 여백에는 옆 물체도 들어온다. 실제 본체 좌표만 사용한다.
        left, top, right, bottom = row["box"]
        if (left <= box[0] and top <= box[1] and right >= box[2] and bottom >= box[3]
                and box_area(box) < 0.45 * box_area((left, top, right, bottom))):
            matches.append(row)
    return matches[0] if len(matches) == 1 else None
