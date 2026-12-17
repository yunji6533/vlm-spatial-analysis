"""어휘 생성과 사진 판독에서 함께 쓰는 한국어 이름 기준."""
import re

CLASSROOMS = {"학교", "교실", "학교 교실", "강의실"}

_STANDARD = {
    name.replace(" ", ""): group[0]
    for group in (
        ("벤치", "나무 벤치", "목재 벤치", "공원 벤치"),
        ("조형물", "감성적인 조형물"), ("라바콘", "안전 라바콘"),
        ("자동차", "차량", "주차 차량"), ("라바콘", "교통콘", "교통안전콘", "안전콘"),
        ("쓰레기통", "휴지통"), ("모니터", "컴퓨터 모니터"),
        ("노트북", "노트북 컴퓨터"), ("구급함", "구급상자"),
        ("파라솔", "비치 파라솔"), ("비치 의자", "비치 체어"),
        ("싱크볼", "싱크대 볼", "싱크대 개수대", "개수대"),
        ("레인지 후드", "환기 후드", "배기 후드", "주방 후드", "렌지 후드"),
        ("수전", "수도꼭지"),
        ("자전거 자물쇠", "자전거 락", "자전거 잠금장치"),
        ("안내판", "안내용 팻말", "안내 팻말"),
        ("책상", "학생 책상", "학생용 책상", "학교 책상", "사무용 책상"),
        ("칠판", "흑판", "녹색 칠판"), ("화이트보드", "백판"),
        ("빔 스크린", "프로젝터 스크린", "영사막"),
        ("천장 조명", "천장등", "천정 조명"),
    )
    for name in group
}


_SCAN_NAMES = {
    "화분": "식물", "식물화분": "식물", "화분식물": "식물", "실내식물": "식물",
    "관엽식물": "식물", "화초": "식물",
    "사무용의자": "의자", "책상의자": "의자", "사무실의자": "의자",
    "나무의자": "의자", "플라스틱의자": "의자", "테이블의자": "의자", "식탁의자": "의자",
    "바스툴": "바 의자", "바체어": "바 의자",
}


def scan_name(name):
    """같은 종류로 묶되 빈 화분, 휠체어 등은 별개로 둔다."""
    return _SCAN_NAMES.get("".join(name.split()), name)


def standard_name(name):
    name = scan_name(name or "")
    return _STANDARD.get("".join(name.split()), name.strip())


# 짧은 영문 검색어가 여러 대상을 가리킬 때 원래 한글 명칭으로 뜻을 좁힌다.
_VISUAL_PHRASES = {
    ("흔들말", "spring rider"): "animal spring rider", ("가격표", "price tag"): "price label",
    ("모니터", "monitor"): "computer monitor",
    ("라바콘", "cone"): "traffic cone", ("가로등", "light"): "streetlight",
    ("레인지 후드", "hood"): "range hood", ("식물", "plant"): "potted plant",
    ("서가", "shelf"): "bookshelf", ("수납장", "cabinet"): "storage cabinet",
    ("가스레인지", "stove"): "gas stove", ("칠판", "board"): "blackboard",
}


def visual_phrase(name, phrase, space=""):
    if name == "책상" and phrase == "desk" and space.strip() in CLASSROOMS:
        return "student desk"
    if name == "책상" and phrase == "desk" and space.strip() in {"사무실", "오피스", "공유 오피스"}:
        return "office desk"
    return _VISUAL_PHRASES.get((standard_name(name), phrase.strip().casefold()), phrase)


def is_cable(name, english=""):
    """연결선 자체만 제외한다. 멀티탭, 전선관, 케이블 릴 등은 독립 물체다."""
    key = "".join((name or "").casefold().split())
    phrase = " ".join((english or name or "").casefold().replace("-", " ").split())
    return (key.endswith(("전선", "케이블", "전원선", "충전선", "연결선", "전원코드", "랜선", "배선"))
            or bool(re.fullmatch(r"(?:(?:power|electric|electrical|charging|usb|hdmi|ethernet|network|"
                                 r"data|monitor|computer|extension|connection) )*(?:cable|wire|cord)s?", phrase)))


def is_room_light(name, english=""):
    """일반 조명류만 제외한다. 독립 시설과 신호·안전 표시는 남긴다."""
    key = "".join((name or "").casefold().split())
    if key.endswith(("가로등", "보안등", "신호등", "경광등", "표시등", "유도등", "비상등", "손전등")):
        return False
    if key.endswith(("조명", "조명등", "조명기구", "조명장치", "조명시설", "조명등기구", "등기구", "전등",
                     "형광등", "천장등", "천정등", "펜던트등", "매입등", "직부등", "매립등", "led등",
                     "전구", "백열등", "샹들리에", "다운라이트", "스포트라이트", "스탠드램프", "벽등", "독서등")):
        return True
    phrase = " ".join((english or name or "").casefold().replace("-", " ").split())
    return key in {"램프", "펜던트램프", "탁상램프", "테이블램프", "플로어램프", "책상스탠드", "탁상스탠드"} or bool(
        re.fullmatch(r"(?:(?:ceiling|pendant|desk|table|reading|floor|wall|hanging|recessed|overhead|track|linear|"
                     r"fluorescent|tube|led|indoor|strip|spot|panel|office|task|decorative|mounted) )*"
                     r"(?:light|lighting|lamp|light fixture|lighting fixture|light bulb|bulb|chandelier|downlight|spotlight)s?", phrase))
