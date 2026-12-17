"""검출기가 합쳐서 반환한 영어 검색어를 해당 요청의 한글 어휘에 연결한다."""
import re

from vocab_validation import norm_label
from object_names import scan_name, standard_name


def _tokens(value):
    return tuple(re.findall(r"[^\W_]+", norm_label(value or "")))


def detector_phrase(phrase):
    """검출기가 같은 단어만 반복해 반환한 경우 한 번만 사용한다."""
    words = (phrase or "").split()
    if len(words) > 1 and len({w.casefold() for w in words}) == 1:
        return words[0]
    return phrase


def _key(name):
    return norm_label(name).replace(" ", "")


_RELATED = {
    "자동차": {"승용차", "승합차", "트럭", "버스", "suv", "세단", "화물차"},
    "주차된차": {"자동차", "승용차", "승합차", "트럭", "버스", "suv", "세단", "화물차"},
    "승용차": {"세단", "suv"},
    "독립식조명기둥": {"가로등"},
    "비치의자": {"비치라운지의자", "선베드"},
    "책장": {"책꽂이"},
    "의자": {"바의자"},
    "컵": {"머그컵"},
    "수납장": {"서랍장"},
}


def canonical_name(name):
    return _key(standard_name(name))


def compatible_readings(first, second):
    """같은 영역에서 두 번 읽은 이름을 비교한다. 서로 다른 차종은 구분한다."""
    a, b = canonical_name(first), canonical_name(second)
    if a == b or {a, b} in ({"칠판", "전자칠판"}, {"천장조명", "펜던트조명"}):
        return True
    return any(specific in _RELATED.get(general, ()) and general in {"자동차", "책장", "의자", "컵"}
               for general, specific in ((a, b), (b, a)))


def _relation(left, right):
    a, b = _key(left), _key(right)
    if a == b:
        return "exact"
    a, b = canonical_name(left), canonical_name(right)
    if a == b:
        return "alias"
    if b in _RELATED.get(a, ()) or a in _RELATED.get(b, ()):
        return "related"
    return "different"


class LabelMap:
    def __init__(self, pack):
        self.names = {}
        self.preferred = {}
        self.words = set()
        for ko, en in pack.items():
            self.preferred.setdefault(canonical_name(ko), scan_name(ko))
            tokens = _tokens(en)
            if tokens:
                self.names.setdefault(tokens, []).append(ko)
                self.words.update(tokens)
        self.longest = max(map(len, self.names), default=0)

    def display_name(self, reading):
        return self.preferred.get(canonical_name(reading), standard_name(reading))

    def resolve(self, phrase):
        """완전한 단어 단위로 긴 이름을 우선한다. 일부만 복원되면 후보로만 쓴다."""
        tokens = _tokens(detector_phrase(phrase))
        # vehicle은 독립된 명사다. vehicle gate, vehicle detector 등으로 확장하지 않는다.
        if tokens in (("vehicle",), ("vehicles",)) and tokens not in self.names:
            return [self.preferred.get("자동차", "차량")], True
        names, fragments = [], []
        i = 0
        while i < len(tokens):
            for end in range(min(len(tokens), i + self.longest), i, -1):
                match = self.names.get(tokens[i:end])
                if match:
                    names.extend(match)
                    i = end
                    break
            else:
                fragments.append(tokens[i])
                i += 1
        unique = list(dict.fromkeys(names))
        # 검출기가 storage cabinet에서 뒷단어만 반환해도 세부 용도까지 추측하지 않는다.
        if tokens == ("cabinet",) and not unique and "수납장" in self.names.get(("storage", "cabinet"), ()):
            return ["수납장"], True
        # 잘린 구절은 완성된 번역으로 단정하지 않는다. 일치하는 후보만 비교에 쓴다.
        if not unique and tokens and len(tokens[0]) >= 4:
            partial = [ko for phrase, labels in self.names.items()
                       if phrase[:len(tokens)] == tokens for ko in labels]
            if partial:
                return partial, True
        if len(unique) < 2 and any(word not in self.words for word in fragments):
            return [], False
        return unique, bool(fragments) or len(unique) > 1

    def compare(self, detection, reading):
        names = detection.get("label_candidates") or [detection.get("class_ko")]
        if not names[0] or not reading or _key(reading) in ("미상", "unknown"):
            return None
        translated = self.names.get(_tokens(reading), [])
        if len(translated) == 1 and not re.search("[가-힣]", reading):
            reading = translated[0]
        relations = {_relation(name, reading) for name in names}
        if detection.get("uncertain_label"):
            if relations & {"exact", "alias"}:
                return "candidate"
            return "candidate_related" if "related" in relations else "ambiguous"
        return relations.pop()
