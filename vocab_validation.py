"""독립 실행용 라벨 비교 기준."""
def norm_label(value: str) -> str:
    return " ".join(value.casefold().split())
