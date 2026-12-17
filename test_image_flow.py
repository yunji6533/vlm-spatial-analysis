import base64
import io
import unittest

import numpy as np
from PIL import Image

from image_test.batch_review import numbered_sheet
from image_test.mask_rle import encode_rle, decode_rle
from image_test.vlm_labeler import parse_label_response


class ImageFlowTest(unittest.TestCase):
    def test_focused_queries_respect_pack_exclusions_and_existing_detections(self):
        from image_test.scene_review import focused_queries
        pack = {"안내판": "information board", "쇼핑 카트": "shopping cart", "진열대": "display rack",
                "과일": "fruit", "빵": "bread"}
        seen = [{"class_ko": "쇼핑 카트"}]
        self.assertEqual(list(focused_queries("마트", pack, ["안내판", "display rack"], seen)), [])
        self.assertEqual(list(focused_queries("마트", pack, ["shopping cart", "hanging sign"], [])),
                         [{"진열대": "supermarket shelf"}])
        self.assertEqual(list(focused_queries("사무실", pack, [], [])), [])
        self.assertEqual(list(focused_queries("마트", {"과일": "fruit"}, [], [])), [])

    def test_focused_search_preserves_alternative_only_for_same_box(self):
        from image_test.scene_review import merge_scene_detections
        original = {"box": [2, 2, 22, 30], "class_ko": "팻말"}
        target = dict(original, class_ko="흔들말")
        frame = dict(width=100, height=80, detections=[original])
        extra = dict(frame, detections=[target, dict(target, box=[53, 2, 73, 30])])
        merge_scene_detections(frame, extra, {"흔들말": "spring rider"}, focused=True)
        self.assertEqual(len(frame["detections"]), 2)
        self.assertEqual(original["focused_names"], ["흔들말"])
        self.assertEqual(original["class_ko"], "팻말")

    def test_overlap_does_not_hide_a_separate_mask(self):
        from image_test.scene_review import merge_scene_detections
        mask = np.zeros((80, 80), bool)
        mask[10:70, 10:38] = True
        first = dict(box=[10, 10, 65, 70], class_ko="의자", class_en="chair", rle=encode_rle(mask))
        frame = dict(width=80, height=80, detections=[first])
        second = dict(first, box=[15, 10, 70, 70], rle=encode_rle(np.fliplr(mask)))
        extra = dict(width=80, height=80, detections=[second, first])
        merge_scene_detections(frame, extra, {"의자": "chair"})
        self.assertEqual(len(frame["detections"]), 2)
        self.assertEqual(frame["detections"][1]["box"], second["box"])

    def test_label_mapping_preserves_ambiguity_and_specific_objects(self):
        from image_test.label_mapping import LabelMap
        labels = LabelMap({"차량": "car", "삼륜차": "three-wheeled vehicle", "창문": "window",
                           "창틀": "window frame", "가로등": "streetlight", "전봇대": "utility pole",
                           "독립식 조명 기둥": "standalone light pole", "라바콘": "traffic cone"})
        self.assertEqual(labels.resolve("Window FRAME"), (["창틀"], False))
        self.assertEqual(labels.resolve("window shopping"), ([], False))
        self.assertEqual(labels.resolve("windowpane"), ([], False))
        self.assertEqual(labels.resolve("car three -"), (["차량"], True))
        names, uncertain = labels.resolve("car three - wheeled vehicle")
        self.assertEqual(names, ["차량", "삼륜차"])
        mixed = dict(label_candidates=names, uncertain_label=uncertain)
        self.assertEqual(labels.compare(mixed, "승용차"), "candidate_related")
        self.assertEqual(labels.compare(mixed, "삼륜차"), "candidate")
        self.assertEqual(labels.compare(mixed, "의자"), "ambiguous")
        self.assertEqual(labels.resolve("parking standalone light pole street utility pole"),
                         (["독립식 조명 기둥", "전봇대"], True))
        for left, right, expected in [
                ("차량", "자동차", "alias"), ("차량", "승용차", "related"),
                ("라바콘", "교통 안전 콘", "alias"), ("라바콘", "Traffic Cone", "exact"),
                ("전봇대", "가로등", "different"), ("SUV", "트럭", "different"),
                ("산소 마스크", "마스크", "different"), ("전기차 충전기", "충전기", "different"),
                ("독립식 조명 기둥", "독립식 조명기둥", "exact"), ("차량", "미상", None)]:
            self.assertEqual(labels.compare({"class_ko": left}, right), expected)
        self.assertIsNone(labels.compare({"class_en": "missing"}, "의자"))

    def test_foreground_first_round_trip(self):
        for mask in [np.ones((2, 4)), np.zeros((2, 4)), np.eye(4)]:
            np.testing.assert_array_equal(decode_rle(encode_rle(mask), *mask.shape), mask)

    def test_invalid_runs(self):
        for counts in [[1, 2], [-1, 5], [4.0]]:
            with self.assertRaises(ValueError):
                decode_rle(counts, 2, 2)

    def test_two_columns(self):
        stream = io.BytesIO()
        Image.new("RGB", (20, 25), "white").save(stream, format="PNG")
        crop = base64.b64encode(stream.getvalue()).decode()
        with Image.open(io.BytesIO(numbered_sheet([crop, crop], 2))) as sheet:
            self.assertEqual(sheet.width, sheet.height * 2)
        with self.assertRaises(ValueError):
            numbered_sheet([crop], 0)

    def test_truncated_reply(self):
        reply = parse_label_response('{"class": "머그컵", "attributes": {')
        self.assertEqual(reply["class"], "머그컵")
        self.assertEqual(parse_label_response("???")["class"], "unknown")
        self.assertEqual(parse_label_response('{"class":"물건"}')["class"], "미상")
