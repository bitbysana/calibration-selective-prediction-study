import tempfile
from pathlib import Path
from django.urls import reverse
from unittest.mock import patch
from django.test import SimpleTestCase

import constants

PAGES = ("overview", "paper", "shift", "lab", "about")


class PageTests(SimpleTestCase):
    def test_every_page_opens(self):
        for name in PAGES:
            with self.subTest(page=name):
                response = self.client.get(reverse(name))

                self.assertEqual(response.status_code, 200)
                self.assertContains(response, 'aria-current="page"')

    def test_pages_explain_what_to_run_when_nothing_is_measured(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(constants, "RESULTS_DIR", Path(directory)):
                self.assertContains(self.client.get(reverse("overview")), "pipeline.train")
                self.assertContains(self.client.get(reverse("paper")), "pipeline.evaluate")
                self.assertContains(self.client.get(reverse("shift")), "shift_experiment")
                self.assertContains(self.client.get(reverse("lab")), "shift_experiment")
