import torch
import numpy as np
from django.urls import reverse
from unittest.mock import patch
from django.test import SimpleTestCase

from ..services import lab

RULE = {"temperature": 1.0, "threshold": 0.1}
SURE = [9.0] + [0.0] * 9
UNSURE = [1.0] + [0.0] * 9


class LabTests(SimpleTestCase):
    url = reverse("lab_image")

    def request(self, query, logits):
        with (
            patch.object(lab, "load_model"),
            patch.object(lab, "lab_ready", return_value=True),
            patch.object(lab, "read_result", return_value=RULE),
            patch.object(lab, "load_test_images", return_value=[(torch.rand(3, 32, 32), 0)] * 4),
            patch.object(lab.training, "predict_logits", return_value=np.array(logits)),
        ):
            return self.client.get(self.url, query)

    def test_every_severity_gets_an_image_and_a_decision(self):
        logits = [SURE] * 3 + [UNSURE] * 3
        data = self.request({"shift": "gaussian_noise", "index": 2}, logits).json()
        decisions = [level["decision"] for level in data["levels"]]

        self.assertEqual(data["index"], 2)
        self.assertEqual(data["truth"], "airplane")
        self.assertEqual(decisions, ["answer"] * 3 + ["defer"] * 3)
        self.assertEqual(len({level["image"] for level in data["levels"]}), 6)
        self.assertTrue(all(level["correct"] for level in data["levels"]))

    def test_an_image_number_past_the_end_wraps_around(self):
        self.assertEqual(self.request({"index": 6}, [SURE] * 6).json()["index"], 2)

    def test_bad_input_is_refused(self):
        for query in ({"shift": "rain"}, {"index": "cat"}):
            with self.subTest(query=query):
                self.assertEqual(self.request(query, [SURE] * 6).status_code, 400)

    def test_a_missing_model_is_reported(self):
        with patch.object(lab, "lab_ready", return_value=False):
            self.assertEqual(self.client.get(self.url).status_code, 503)

    def test_post_is_not_allowed(self):
        self.assertEqual(self.client.post(self.url).status_code, 405)
