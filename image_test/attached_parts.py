"""같은 프레임의 검출 마스크와 이름을 함께 사용해 부품의 본체 후보를 찾는다."""
from collections import defaultdict

import numpy as np

from .mask_rle import decode_rle, encode_rle
from .label_mapping import canonical_name, compatible_readings

SAME_TARGET_IOU = 0.85


def box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def mask_pixels(row, width, height):
    runs = row.get("rle")
    if not runs or min(runs) < 0 or sum(runs) != height * width:
        return 0
    return sum(runs[1::2])


def fit_mask_box(row, width, height):
    """실제 마스크 범위를 쓰되 멀리 떨어진 소량의 픽셀이 박스를 늘리지 않게 한다."""
    pixels = mask_pixels(row, width, height)
    if pixels < 64 or "scene_crop" in row:
        return row["box"]
    mask = decode_rle(row["rle"], height, width)
    import cv2
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    r, b = x+w, y+h
    if pixels < .8*w*h:
        # 가려진 본체와 가느다란 다리는 남긴다. 작은 점들이 흩어진 경우만 주 영역을 따른다.
        stats = cv2.connectedComponentsWithStats(mask[y:b, x:r].view(np.uint8))[2][1:]
        if len(stats) > 1:
            main = stats[stats[:, 4].argmax()]
            cutoff = .03 if main[4] >= .9*pixels else .005
            keep = stats[(stats[:, 4] >= cutoff*pixels) | (stats[:, 2] >= .3*w) | (stats[:, 3] >= .3*h)]
            # 확대 경계에 붙은 별개 조각이 본체 옆 빈 공간까지 박스를 늘리는 경우.
            if row.get("source") == "tile" and main[4] >= .9 * pixels:
                gap = np.maximum(main[0] - keep[:, 0] - keep[:, 2], keep[:, 0] - main[0] - main[2])
                edge = (x + keep[:, 0] == 0) | (x + keep[:, 0] + keep[:, 2] == width)
                keep = keep[~(edge & (gap > .25 * w))]
            if len(keep) and keep[:, 4].sum() >= .9*pixels:
                r, b = x+int((keep[:, 0]+keep[:, 2]).max()), y+int((keep[:, 1]+keep[:, 3]).max())
                x, y = x+int(keep[:, 0].min()), y+int(keep[:, 1].min())
    box = [x, y, r, b]
    a = row["box"]
    overlap = box_area([max(x,a[0]), max(y,a[1]), min(r,a[2]), min(b,a[3])])
    if (box == a or min(r-x, b-y) < 4 or overlap < .5 * box_area(box)
            or overlap < .25 * box_area(a)):
        return row["box"]
    return box


def isolate_tile_vehicle(frame, dets):
    """확대 마스크가 나란한 두 차를 포함하면 원본에서 따로 잡힌 차를 빼고 판독한다."""
    import cv2

    w, h = frame["width"], frame["height"]
    rows = list(frame["detections"])
    vehicles = [i for i, d in enumerate(dets) if d.get("class_ko")
                and compatible_readings("자동차", d["class_ko"]) and mask_pixels(rows[i], w, h)]
    originals = [i for i in vehicles if not rows[i].get("source")]
    for i in vehicles:
        if not originals or rows[i].get("source") != "tile":
            continue
        mask = decode_rle(rows[i]["rle"], h, w)
        x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
        roi = mask[y:y+height, x:x+width]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(roi.view(np.uint8))
        large = np.flatnonzero(stats[1:, 4] >= max(64, .2 * roi.sum())) + 1
        if len(large) != 2:
            continue
        left, right = sorted(large, key=lambda k: stats[k, 0])
        a, b = stats[left], stats[right]
        if (a[0]+a[2] >= b[0] or min(a[3], b[3]) < .6 * max(a[3], b[3])
                or abs(a[1]-b[1]) > .25 * height or min(a[2], b[2]) < .2 * width):
            continue
        matched = set()
        for j in originals:
            if rows[j].get("tile_i") == i:
                continue
            size = mask_pixels(rows[j], w, h)
            for k in large:
                area = stats[k, 4]
                if .7 * area <= size <= 1.3 * area:
                    other = decode_rle(rows[j]["rle"], h, w)[y:y+height, x:x+width]
                    if (other & (labels == k)).sum() >= .85 * min(size, area):
                        matched.add(k)
        if len(matched) == 1:
            k = right if left in matched else left
            dx, dy, bw, bh = map(int, stats[k, :4])
            box = [x+dx, y+dy, x+dx+bw, y+dy+bh]
            roi[:] = labels == k
            rows[i] = {**rows[i], "box": box, "rle": encode_rle(mask)}
            dets[i]["box"] = box
    return {**frame, "detections": rows}


def display_boxes(frame, dets):
    """원본과 확대본에서 같은 본체의 픽셀이 확인되면 잘린 쪽을 보완한다."""
    width, height = frame["width"], frame["height"]
    rows = frame["detections"]
    boxes = [fit_mask_box(row, width, height) for row in rows]
    for i, row in enumerate(rows):
        j = row.get("tile_i")
        if j is None or not row.get("class_ko") or not rows[j].get("class_ko"):
            continue
        if not compatible_readings(row["class_ko"], rows[j]["class_ko"]):
            continue
        a, b = boxes[i], boxes[j]
        if not box_area(b) < box_area(a) <= 1.6 * box_area(b):
            continue
        common = box_area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
        if common < .95 * box_area(b) or sum(abs(x-y) <= 3 for x,y in zip(a,b)) < 3:
            continue
        small, big = mask_pixels(rows[j], width, height), mask_pixels(row, width, height)
        if not 0 < small < big <= 2 * small:
            continue
        tile = decode_rle(rows[j]["rle"], height, width)
        if (tile & decode_rle(row["rle"], height, width)).sum() >= .95 * small:
            boxes[j] = a
    return [{**d, "box": box} for d, box in zip(dets, boxes)]


def separate_masks(frame, first, second):
    """박스가 겹쳐도 두 마스크의 실제 물체 픽셀이 거의 겹치지 않으면 따로 판독한다."""
    w, h = frame["width"], frame["height"]
    a, b = first["box"], second["box"]
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    if right <= left or bottom <= top:
        return True
    sizes = [mask_pixels(row, w, h) for row in (first, second)]
    if any(size < max(36, .15 * box_area(box)) for size, box in zip(sizes, (a, b))):
        return False
    masks = [decode_rle(row["rle"], h, w)[top:bottom, left:right] for row in (first, second)]
    return (masks[0] & masks[1]).sum() < .1 * min(sizes)


def contained_fragment(a, b):
    area = box_area(a)
    if not area or area > 0.5 * box_area(b):
        return False
    intersection = box_area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return intersection >= 0.95 * area


_BOOKS = {"책", "도서", "잡지", "책자", "간행물", "정기간행물"}
_SHELVES = {"서가", "책장", "책꽂이", "도서진열대", "책진열대", "자료진열대", "잡지꽂이", "잡지진열대"}
_DISPLAYS = {"선반", "진열대", "전시대", "전시용선반"}


def fence_posts(box, rows):
    """울타리 가로대에 걸친 가느다란 지주가 반복될 때만 한 구조물로 본다."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if width < 2 * height or height <= 0:
        return []
    posts = []
    for row in rows:
        if row.get("class_ko") not in {"기둥", "울타리 기둥", "지주"}:
            continue
        x, y, end, base = row["box"]
        if (0 < end-x <= width * .06 and 2 * (end-x) <= base-y <= height * 1.5
                and left - (end-x) <= (x+end)/2 <= right + (end-x)
                and min(bottom, base) - max(top, y) >= .45 * (base-y)):
            posts.append(row)
    if len(posts) >= 3 and max(r["box"][0] for r in posts) - min(r["box"][0] for r in posts) >= .35 * width:
        return [r["i"] for r in posts]
    return []


def shelf_parent(row, shelves):
    """먼저 확인한 서가 안의 책과 잡지, 선반 조각만 생략한다."""
    names = row.get("label_candidates") or [row.get("class_ko")]
    if not all(canonical_name(n) in _BOOKS | _SHELVES | _DISPLAYS for n in names):
        return None
    return next((i for i, box in shelves.items() if contained_fragment(row["box"], box)), None)


def shelved_books(name, description):
    """서가 밖에 펼쳐 놓은 책과 선반 위의 책 묶음을 구분한다."""
    text = description or ""
    if canonical_name(name) in _SHELVES:
        return "일부" in text and "꽂혀" in text
    return (canonical_name(name) in _BOOKS and any(k in text for k in ("서가", "책장", "책꽂이", "선반", "진열대"))
            and any(k in text for k in ("꽂혀", "꽂힌", "여러 권", "수많은", "책들", "잡지들")))


def is_bookcase(row, name, description, rows, verified=None):
    """가구 전체를 책으로 읽은 경우에는 수납 가구 검출과 여러 단의 책을 함께 확인한다."""
    key = canonical_name(name)
    if key in _SHELVES:
        return not shelved_books(name, description)
    if key in _DISPLAYS:
        return any(word in (description or "") for word in ("책", "잡지", "도서", "간행물"))
    names = row.get("label_candidates") or [row.get("class_ko")]
    if verified and canonical_name(verified) not in _SHELVES | _BOOKS:
        return False
    confirmed = canonical_name(verified) in _SHELVES and shelved_books(name, description)
    if key not in _BOOKS or not (confirmed or any(canonical_name(n) in _SHELVES | _DISPLAYS for n in names)):
        return False
    box = row["box"]
    min_width = (0.35 if shelved_books(name, description) else 0.45) * (box[2]-box[0])
    bands = []
    for other in rows:
        a, b, c, d = other["box"]
        if ((not confirmed and c-a < min_width)
                or c-a <= d-b or not contained_fragment(other["box"], box)):
            continue
        if any(canonical_name(n) in _BOOKS for n in other.get("label_candidates") or [other.get("class_ko")]):
            # 원근 때문에 인접한 두 단의 검출 상자가 일부 겹칠 수 있다.
            if any(min(d, bottom) - max(b, top) <= 0.25 * min(d-b, bottom-top)
                   for top, bottom in bands):
                return True
            bands.append((b, d))
    return False


def split_silhouette(mask):
    """작은 노이즈를 제외하고도 높이의 10% 이상이 통째로 빈 마스크."""
    lines = np.flatnonzero(mask.sum(axis=1) >= max(1, mask.shape[1] * .02))
    return len(lines) > 1 and np.diff(lines).max() - 1 >= max(3, mask.shape[0] * .1)


def touching_parts(frame, dets, ignored, confirm):
    """맞닿은 두 마스크를 함께 보고 한 본체로 확인된 경우만 판독 전에 합친다."""
    w, h = frame["width"], frame["height"]
    rows = frame["detections"]
    groups = defaultdict(list)
    for d in dets:
        i = d["i"]
        if (i not in ignored and d["verdict"] == "kept" and d["class_ko"]
                and "tile_i" not in rows[i] and not rows[i].get("region_only")
                and mask_pixels(rows[i], w, h) and box_area(d["box"])):
            groups[canonical_name(d["class_ko"])].append(i)
    parts = {}
    for indices in groups.values():
        indices.sort(key=lambda i: -box_area(dets[i]["box"]))
        for k, i in enumerate(indices):
            if i in parts:
                continue
            for j in indices[k+1:]:
                if j in parts:
                    continue
                a, b = dets[i]["box"], dets[j]["box"]
                # 한 축에서 두 끝이 만나고 다른 축에서는 짧은 쪽의 대부분을 공유해야 한다.
                for axis in (0, 1):
                    cross = 1 - axis
                    first, last = sorted((a, b), key=lambda box: box[axis])
                    seam = first[axis+2]
                    band = max(2, round(.06 * min(t[axis+2]-t[axis] for t in (a, b))))
                    lo, hi = max(a[cross], b[cross]), min(a[cross+2], b[cross+2])
                    if (abs(seam-last[axis]) > band or min(seam-first[axis], last[axis+2]-last[axis]) < 5
                            or hi-lo < max(6, .85 * min(t[cross+2]-t[cross] for t in (a, b)))):
                        continue
                    masks = [decode_rle(rows[n]["rle"], h, w) for n in (i, j)]
                    edges = [np.moveaxis(m, 1-axis, 0)[max(0, seam-band):seam+band+1, lo:hi].any(0)
                             for m in masks]
                    if (edges[0] & edges[1]).sum() < .65 * (hi-lo):
                        continue
                    box = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    if confirm(box, dets[i]["class_ko"], axis):
                        rows[i] = {**rows[i], "box": box, "rle": encode_rle(masks[0] | masks[1])}
                        dets[i]["box"] = box
                        parts[j] = i
                    break
    return parts


def chair_parts(frame, dets):
    """의자 윗단과 연결된 머리받침을 찾아 판독 전에 본체 크롭과 마스크에 포함한다."""
    w, h = frame["width"], frame["height"]
    rows = list(frame.get("detections", []))
    chairs, headphones = {}, {}
    for d in dets:
        name = canonical_name(d["class_ko"] or "")
        if d["verdict"] != "kept" or name not in {"의자", "헤드셋", "헤드폰", "머리받침", "헤드레스트"}:
            continue
        i = d["i"]
        if mask_pixels(rows[i], w, h):
            group = headphones if name in {"헤드셋", "헤드폰"} else chairs
            group[i] = d["box"]

    parts, regions = {}, set()
    candidates = {**chairs, **headphones}
    for j, box in sorted(chairs.items(), key=lambda item: -box_area(item[1])):
        x, y, r, b = box
        if j in parts or canonical_name(dets[j]["class_ko"]) != "의자" or b-y < r-x:
            continue
        body = None
        band = max(2, round((b-y) * .04))
        for i, a in candidates.items():
            l, t, u, v = a
            if i in parts or not (x <= l < u <= r and 0 < v-t <= .28*(b-y)):
                continue
            # 별도 헤드셋은 위치만으로 배제하지 않는다. 본체 상단과 픽셀까지 같은 경우만 묶는다.
            inside = i in headphones
            if inside:
                if not (y <= t < v <= y+.3*(b-y)):
                    continue
            elif not (t < y and abs(v-y) <= band and u-l <= .48*(r-x)):
                continue
            if body is None:
                body = decode_rle(rows[j]["rle"], h, w)
            child = decode_rle(rows[i]["rle"], h, w)
            if inside:
                if (body & child).sum() >= .95 * child.sum():
                    parts[i] = j
                continue
            # 경계 양쪽의 실루엣이 같은 열에서 이어져야 한다. 옆자리 등받이는 제외한다.
            contact = body[y:y+band, l:u].any(0) & child[max(t, v-band):v, l:u].any(0)
            if contact.sum() < .65 * (u-l):
                continue
            parts[i] = j
            body |= child
            dets[j]["box"] = [x, min(t, dets[j]["box"][1]), r, b]
        if dets[j]["box"] != box:
            rows[j] = {**rows[j], "box": dets[j]["box"], "rle": encode_rle(body)}
            # 머리받침과 아래쪽 다른 가구를 한 마스크로 묶은 재검출은 본체에 더하지 않는다.
            for i, (l, t, u, v) in chairs.items():
                if not (t < y < v and v-y > .4*(b-y) and min(u, r)-max(x, l) > .5*(u-l)):
                    continue
                mask = decode_rle(rows[i]["rle"], h, w)
                if split_silhouette(mask[t:v, l:u]) and mask[t:y, l:u].any() and mask[y:v, l:u].any():
                    regions.add(i)
    return {**frame, "detections": rows}, parts, regions


def whole_first(rows):
    """본체 안의 작은 동종 후보만 뒤로 보낸다. 나머지는 원래 검출 순위를 유지한다."""
    groups = defaultdict(list)
    for row in rows:
        if row["class_ko"]:
            groups[canonical_name(row["class_ko"])].append(row["box"])
    return sorted(rows, key=lambda row: any(contained_fragment(row["box"], box)
                  for box in groups.get(canonical_name(row["class_ko"] or ""), ())))


def same_target(frame, index, pixels, reviewed, *, reading=None, confirmed_fragment=False):
    """다른 어휘 배치의 동일 대상만 연결한다. 박스가 겹쳐도 마스크가 다르면 별개다."""
    height, width = frame["height"], frame["width"]
    rows = frame["detections"]
    row = rows[index]
    runs = row["rle"]
    a = row["box"]
    mask = None
    for j, (other_pixels, _) in reviewed.items():
        b = rows[j]["box"]
        if reading is not None:
            tiled = "tile" in (row.get("source"), rows[j].get("source"))
            if not (compatible_readings(reading, reviewed[j][1]) if tiled else
                    canonical_name(reading) == canonical_name(reviewed[j][1])):
                continue
            # 같은 본체를 서로 다른 명칭으로 검출한 경우에도 판독명과 실제 픽셀을 함께 비교한다.
            small, big = sorted((pixels, other_pixels))
            common = box_area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
            if not common:
                continue
            tight = common >= 0.75 * max(box_area(a), box_area(b))
            nested = (common >= 0.95 * min(box_area(a), box_area(b))
                      and common >= 0.5 * max(box_area(a), box_area(b)))
            fragment = (contained_fragment(a, b) and row.get("class_ko") and rows[j].get("class_ko")
                        and canonical_name(row["class_ko"]) == canonical_name(rows[j]["class_ko"])
                        and 0.25 * other_pixels <= pixels < other_pixels)
            verified = confirmed_fragment and contained_fragment(a, b) and pixels < other_pixels
            # 원본과 확대 결과가 한 축을 공유하고 세 변이 일치하는 조각.
            # 박스가 겹쳐도 마스크가 분리되면 두 사물로 남긴다.
            aligned = (tiled and row.get("class_ko") == rows[j].get("class_ko")
                       and common >= .95 * min(box_area(a), box_area(b))
                       and sum(abs(u-v) <= 3 for u, v in zip(a, b)) >= 3)
            # 확대본의 검출 경계가 이동했어도 양쪽에서 본체 픽셀 대부분이 같을 때만 합친다.
            seats = tiled and compatible_readings(reading, "의자") and compatible_readings(reviewed[j][1], "의자")
            shifted = (tiled and common >= (.65 if seats else .70) * max(box_area(a), box_area(b))
                       and (seats or canonical_name(reading) == canonical_name(reviewed[j][1])))
            if not (tight or fragment or verified or nested or aligned or shifted):
                continue
            if mask is None:
                mask = decode_rle(runs, height, width)
            threshold = 0.65 if aligned else 0.90 if nested and not tight and not tiled else 0.80
            overlap = (mask & decode_rle(rows[j]["rle"], height, width)).sum()
            if shifted and overlap >= .65 * small and overlap >= .50 * big:
                return j
            if (tight or fragment or verified or nested or aligned) and overlap >= threshold * small:
                return j
            continue
        # 재검출로 본체가 드러난 경우, 그 안에 완전히 들어가는 최초 조각도 비교한다.
        fragment = (not row.get("source") and rows[j].get("source") in ("photo", "recheck")
                    and 0.15 * other_pixels <= pixels < other_pixels
                    and b[0] <= a[0] and b[1] <= a[1] and b[2] >= a[2] and b[3] >= a[3]
                    and box_area(b) < width * height * 0.15)
        # 두 마스크의 크기 비율은 가능한 최대 IoU다.
        small, big = sorted((pixels, other_pixels))
        if not fragment and small < 0.80 * big:
            continue
        if max(a[0], b[0]) >= min(a[2], b[2]) or max(a[1], b[1]) >= min(a[3], b[3]):
            continue
        other = rows[j]["rle"]
        if runs == other:
            return j
        if mask is None:
            mask = decode_rle(runs, height, width)
        overlap = int((mask & decode_rle(other, height, width)).sum())
        if (overlap >= SAME_TARGET_IOU * (pixels + other_pixels - overlap)
                or (small >= 0.80 * big and overlap >= 0.97 * small)
                or (fragment and overlap >= 0.95 * pixels)):
            return j
    return None


def spans_background(frame, index):
    """배경 검색어가 서로 떨어진 사물들을 한 영역으로 감싼 경우만 거른다."""
    row = frame["detections"][index]
    phrase = (row.get("class_en") or "").strip().casefold().split()
    if not phrase or phrase[-1] not in {"interior", "floor", "flooring", "pavement", "lane", "path", "walkway", "ground"}:
        return False
    x, y, right, bottom = row["box"]
    if right - x < .65 * frame["width"] and bottom - y < .65 * frame["height"]:
        return False
    area = box_area(row["box"])
    separate = []
    for other in frame["detections"]:
        a, b, c, d = other["box"]
        if not (x <= a < c <= right and y <= b < d <= bottom and box_area(other["box"]) < .25 * area):
            continue
        if any(a < r and l < c and b < h and t < d for l, t, r, h in separate):
            continue
        separate.append(other["box"])
        if len(separate) == 3:
            return True
    return False


_PLANTS = {"식물", "실내식물", "화분", "식물화분", "화초", "관엽식물"}


def spans_plant_row(box, name, rows):
    """가로로 이어진 녹지 안에 떨어진 식물들이 보이면 화분 하나로 세지 않는다."""
    if canonical_name(name or "") not in _PLANTS or box[2]-box[0] < 3 * (box[3]-box[1]):
        return False
    return spans_instances(box, name, rows, family=_PLANTS)


def spans_instances(box, name, rows, *, family=None, expanded=False):
    """한 판독 박스에 떨어진 동종 사물이 여러 개 있으면 개별 박스를 우선한다."""
    x, y, right, bottom = box
    names = family or {canonical_name(name)}
    regions = []
    for row in rows:
        other = row["box"]
        if (not row.get("class_ko") or canonical_name(row["class_ko"]) not in names
                or box_area(other) > (.6 if expanded else .4) * box_area(box)):
            continue
        a, b, c, d = other
        if not (x <= (a+c)/2 <= right and y <= (b+d)/2 <= bottom):
            continue
        # 원근 때문에 가까운 사물과 그 뒤 사물의 박스가 일부 겹칠 수 있다.
        if any(c <= l or r <= a or d <= t or h <= b or (expanded and
                box_area((max(a, l), max(b, t), min(c, r), min(d, h))) <
                .35 * min(box_area(other), box_area((l, t, r, h)))
                and abs((a+c)-(l+r)) >= .5 * (right-x))
               for l, t, r, h in regions):
            return True
        regions.append(other)
    return False


def mixed_seat(frame, index, pixels, reviewed):
    """기존 좌석과 상판의 마스크를 함께 잘라 온 확대 조각은 새 의자가 아니다."""
    row = frame["detections"][index]
    x, y, r, b = row["box"]
    chair = table = None
    mask = None
    for i, (_, name) in reviewed.items():
        seat = compatible_readings(name, "의자")
        if not seat and name not in {"테이블", "탁자", "식탁", "책상"}:
            continue
        other = frame["detections"][i]
        if not other.get("rle"):
            continue
        l, t, right, bottom = other["box"]
        if r <= l or right <= x or b <= t or bottom <= y:
            continue
        if mask is None:
            mask = decode_rle(row["rle"], frame["height"], frame["width"])
        overlap = decode_rle(other["rle"], frame["height"], frame["width"])[y:b, x:r] & mask[y:b, x:r]
        if overlap.sum() < .25 * pixels:
            continue
        if seat:
            if chair is None or overlap.sum() > chair.sum():
                chair = overlap
        elif table is None or overlap.sum() > table.sum():
            table = overlap
    return chair is not None and table is not None and (chair | table).sum() >= .7 * pixels


def supported_table(box, mask, dets):
    """좌석 여러 개를 가로지르는 상판과 그 아래로 이어진 지지대가 모두 있어야 한다."""
    h, w = mask.shape
    if h < 12 or w < 2*h or not spans_instances(box, "의자", dets, family={"의자", "바의자"}):
        return None
    if (mask[:h//3].mean(axis=1) >= .75).sum() < max(2, h*.025):
        return None
    if not (mask[h//3:].mean(axis=0) >= .5).any():
        return None
    # 바닥·벽면처럼 내부까지 채워진 영역은 제외한다.
    if mask[h//3:].mean() > .35:
        return None
    candidates = [r for r in dets if r.get("class_ko") in {"테이블", "식탁", "책상", "탁자"}
                  and r.get("verdict") == "kept"
                  and all(abs(r["box"][i] - box[i]) <= max(3, w*.03) for i in (0, 2))
                  and abs(r["box"][1]-box[1]) <= max(3, h*.08)]
    return max(candidates, key=lambda r: r.get("score") or 0)["class_ko"] if candidates else None


def covers_instances(frame, index):
    """큰 마스크가 같은 검출명의 분리된 여러 마스크로 설명되는지 확인한다."""
    rows = frame["detections"]
    row = rows[index]
    width, height = frame["width"], frame["height"]
    pixels = mask_pixels(row, width, height)
    if not pixels or not row.get("class_en"):
        return False
    x, y, right, bottom = row["box"]
    remaining = None
    parts = 0
    for other in rows:
        if other.get("class_en") != row["class_en"]:
            continue
        a, b, c, d = other["box"]
        if not (x <= a < c <= right and y <= b < d <= bottom):
            continue
        size = mask_pixels(other, width, height)
        if not 0 < size <= 0.65 * pixels:
            continue
        if remaining is None:
            remaining = decode_rle(row["rle"], height, width).astype(bool)
        mask = decode_rle(other["rle"], height, width).astype(bool)
        if (remaining & mask).sum() >= 0.90 * size:
            remaining[mask] = False
            parts += 1
            if parts >= 2 and remaining.sum() <= 0.38 * pixels:
                return True
    return False


def attached_parents(frame, classify, mapped=None):
    rows = frame["detections"]
    masks = {}
    candidates = defaultdict(list)
    occluded = defaultdict(list)

    def mask(i):
        if i not in masks:
            row = rows[i]
            x, y, right, bottom = row["box"]
            counts = row.get("rle")
            if (not counts or sum(counts) != frame["height"] * frame["width"]
                    or min(counts) < 0):
                masks[i] = None
            else:
                bitmap = decode_rle(counts, frame["height"], frame["width"])
                masks[i] = bitmap[y:bottom, x:right].copy()
        return masks[i]

    for i, child in enumerate(rows):
        a = child["box"]
        area = box_area(a)
        if not area or not child.get("class_ko"):
            continue
        for j, parent in enumerate(rows):
            b = parent["box"]
            names = [parent["class_ko"]] if parent.get("class_ko") else (mapped or {}).get(j, ())
            if (not names or child["class_ko"] in names
                    or area > 0.45 * box_area(b)):
                continue
            left, top = max(a[0], b[0]), max(a[1], b[1])
            right, bottom = min(a[2], b[2]), min(a[3], b[3])
            # 작은 부품은 본체 경계에서 1~2픽셀만 벗어나도 기존 80%를 밑돈다.
            # 본체 일치와 종류 관계 판정은 그대로 요구한다.
            edge = area <= 0.08 * box_area(b) and min(a[2]-a[0], a[3]-a[1]) <= 16
            required = 0.55 if edge else 0.80
            if box_area((left, top, right, bottom)) < required * area:
                continue
            child_mask, parent_mask = mask(i), mask(j)
            if child_mask is None or parent_mask is None:
                continue
            pixels = child_mask.sum()
            if not pixels:
                continue
            part = child_mask[top-a[1]:bottom-a[1], left-a[0]:right-a[0]]
            whole = parent_mask[top-b[1]:bottom-b[1], left-b[0]:right-b[0]]
            overlap = (part & whole).sum() / pixels
            pairs = tuple((child["class_ko"], name) for name in names)
            if overlap >= required:
                candidates[pairs].append((i, j, overlap))
            elif edge and overlap >= 0.30 and box_area((left, top, right, bottom)) == area:
                # 가려진 작은 부품은 같은 사진에서 동일한 관계가 뚜렷하게 확인된 경우만 보완한다.
                occluded[pairs].append((i, j, overlap))
    parents = defaultdict(list)
    if candidates:
        confirmed = set(classify(list(dict.fromkeys(p for group in candidates for p in group))))
        for group, matches in candidates.items():
            # 합쳐진 검출 문구는 가능한 본체 이름이 모두 부품 관계일 때만 허용한다.
            if not confirmed.issuperset(group):
                continue
            for child, parent, overlap in matches + occluded.get(group, []):
                parents[child].append((overlap, parent))
    return {child: [j for _, j in sorted(matches, reverse=True)] for child, matches in parents.items()}
