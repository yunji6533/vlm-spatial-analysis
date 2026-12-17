# VLM 공간 분석 | 사물 재검색과 중복 판독

**더픽트 기업부설연구소 · AI 개발 인턴 · 팀 프로젝트**<br>
Python · Grounding DINO · SAM · Gemma · Ollama · NumPy · OpenCV

주방 사진에서 후드가 빠졌습니다. 어휘팩에는 이미 `후드 → range hood`가 있었습니다. 긴 목록으로 검색할 때 후보 영역을 찾지 못한 경우와, 후보를 찾은 뒤 부품으로 판정해 제외한 경우를 나눠 추적했습니다.

## 한 장을 따라가기

![첫 판독에서 같은 컵의 중복을 빼고, 재검색한 조명을 더해 사물 네 개를 채택하는 모식도](docs/scene.svg)

그림에서 A와 B는 한 컵을 가리킵니다. C는 같은 종류지만 다른 위치에 놓인 컵입니다. 재검색한 조명 G를 추가한 뒤에도 컵은 두 개로 유지합니다.

## 담당 범위

공간 이름에서 한영 어휘팩을 만들고, 팀의 검출 서버와 SAM 마스크를 활용해 사진을 다시 검색하는 테스트 환경을 개발했습니다. 원본 이미지와 분리한 영역을 함께 비교하고, 판독명이 어긋나는 후보만 다시 확인했습니다.

| 상황 | 제가 구현한 처리 |
|---|---|
| 검출기가 여러 검색어를 한 구절로 반환 | [긴 어휘부터 대조하고 모호한 후보 유지](image_test/label_mapping.py) |
| 같은 종류의 의자가 서로 겹쳐 보임 | [마스크 교집합과 판독명을 비교해 별도 사물 보존](image_test/attached_parts.py) |
| 긴 어휘 목록에서 사물이 빠짐 | [누락 후보를 짧은 검색어로 재검색하고 기존 영역과 병합](image_test/scene_review.py) |
| 일괄 판독에서 영역과 답변의 순서가 섞임 | [후보 이미지에 번호 부여](image_test/batch_review.py) · [VLM 응답 파싱](image_test/vlm_labeler.py) |

## 검출에서 최종 판독까지

```mermaid
flowchart LR
    A["장소별 한영 어휘팩"] --> B["팀 검출 서버 · SAM"]
    B --> C["원본과 마스크 영역 비교"]
    C --> D["후보 묶음 판독"]
    D -->|이름 불일치| E["개별 재판독"]
    D -->|일치| F["마스크 중복 확인"]
    E --> F
    F --> G["최종 사물 목록"]
    G -->|누락 후보| H["검색어를 좁혀 재검색"]
    H --> B
```

그림은 팀 시스템의 처리 순서입니다. 공개판에서 직접 실행할 수 있는 부분은 검색어 선택, 마스크 비교, 후보 이미지 배치, 모델 응답 해석과 병합입니다.

## 박스가 겹쳐도 다른 물건일 수 있습니다

`separate_masks`는 두 박스가 겹치는 위치에서 실제 마스크의 공통 픽셀을 셉니다. 마스크가 충분히 크고 교집합이 작은 쪽 면적의 10% 미만이면 별개 후보로 보존합니다. [겹친 의자 두 개를 구분하는 테스트](test_image_flow.py#L36)에서 이 경로를 확인할 수 있습니다.

아래 코드는 그림에서 컵과 조명만 가져온 예입니다. 같은 위치의 컵 한 건은 합치고 오른쪽에 있는 다른 컵은 남깁니다.

```sh
python -m pip install -r requirements.txt
```

```python
from image_test.label_mapping import LabelMap
from image_test.scene_review import merge_scene_detections

labels = LabelMap({"창문": "window", "창틀": "window frame"})
print(labels.resolve("Window FRAME"))

cup = {"box": [10, 20, 30, 50], "class_ko": "컵"}
frame = {"width": 120, "height": 80, "detections": [cup]}
extra = dict(frame, detections=[
    dict(cup), dict(cup, box=[65, 20, 85, 50]),
    {"box": [90, 5, 117, 60], "class_ko": "조명"},
])
merge_scene_detections(frame, extra, {"컵": "cup", "조명": "lamp"}, focused=True)
print([row["class_ko"] for row in frame["detections"]])
```

```text
(['창틀'], False)
['컵', '컵', '조명']
```

## 두 가지 실험

| 실험 | 비교 조건 | 결과 |
|---|---|---|
| 재검색을 포함한 최종 판독량 | 5개 공간의 동일 사진 8장과 어휘팩 | **분당 37.3 → 45.3건** · 장당 19.7 → 21.7초 |
| 순차 판독과 혼합 판독 | 동일 12B 모델과 어휘팩, 사진 10장 | **장당 46.4 → 35.9초** · 두 방식 모두 표본 50개 중 35개 일치 |

두 번째 실험에서는 후보 6개를 묶어 판독하고, 불확실한 항목만 다시 확인했습니다. 두 실험은 사진 구성과 비교 대상이 달라 각각 같은 행 안에서 비교했습니다.

공개 코드의 회귀 테스트는 GPU 없이 합성 마스크와 로컬 이미지로 실행됩니다.

```sh
python -m unittest discover -v
```
