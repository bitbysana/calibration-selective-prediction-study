import torch
import numpy as np
from django.test import SimpleTestCase

import constants
from shared.enums import Shift
from src.resnet import CifarResNet
from src import calibration, selective, shifts


class CalibrationTests(SimpleTestCase):
    def test_ece_is_the_gap_between_confidence_and_accuracy(self):
        probs = np.array([[0.9, 0.1]] * 10)
        labels = np.array([0] * 6 + [1] * 4)

        self.assertAlmostEqual(calibration.expected_calibration_error(probs, labels), 0.3)

    def test_temperature_changes_confidence_but_not_the_answer(self):
        logits = np.array([[4.0, 0.0, 1.0], [0.5, 2.0, 0.0]])
        raw = calibration.softmax(logits)
        scaled = calibration.softmax(logits, 2.0)

        self.assertTrue((scaled.max(axis=1) < raw.max(axis=1)).all())
        self.assertEqual(scaled.argmax(axis=1).tolist(), raw.argmax(axis=1).tolist())

    def test_temperature_softens_an_overconfident_model(self):
        logits = np.array([[4.0, 0.0]] * 10)
        labels = np.array([0] * 7 + [1] * 3)
        temperature = calibration.fit_temperature(logits, labels)

        self.assertAlmostEqual(calibration.softmax(logits, temperature)[0, 0], 0.7, places=3)


class SelectiveTests(SimpleTestCase):
    def test_surest_images_are_answered_first(self):
        uncertainty = np.array([0.9, 0.1, 0.5, 0.2])
        correct = np.array([False, True, False, True])
        coverage, risk = selective.risk_coverage_curve(uncertainty, correct)

        np.testing.assert_allclose(coverage, [0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(risk, [0.0, 0.0, 1 / 3, 0.5])
        self.assertEqual(selective.accuracy_at_coverage(risk, 0.5), 1.0)

    def test_the_limit_defers_the_requested_share(self):
        uncertainty = np.linspace(0, 1, 1001)
        threshold = selective.threshold_for_defer_rate(uncertainty, 0.1)

        self.assertAlmostEqual((uncertainty > threshold).mean(), 0.1, places=3)


class ShiftTests(SimpleTestCase):
    images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))

    def test_severity_zero_changes_nothing(self):
        for shift in Shift:
            self.assertTrue(torch.equal(shifts.apply(self.images, shift, 0), self.images))

    def test_damage_grows_with_severity(self):
        for shift in Shift:
            damage = [
                (shifts.apply(self.images, shift, severity) - self.images).abs().mean().item()
                for severity in range(constants.MAX_SEVERITY + 1)
            ]

            with self.subTest(shift=shift):
                self.assertEqual(damage, sorted(damage))

    def test_noise_repeats_and_stays_in_range(self):
        first = shifts.apply(self.images, Shift.GAUSSIAN_NOISE, 5)
        second = shifts.apply(self.images, Shift.GAUSSIAN_NOISE, 5)

        self.assertTrue(torch.equal(first, second))
        self.assertTrue(((first >= 0) & (first <= 1)).all())


class ModelTests(SimpleTestCase):
    def test_resnet_20_has_the_published_size(self):
        model = CifarResNet(20)

        self.assertEqual(model(torch.zeros(2, 3, 32, 32)).shape, (2, 10))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 269_722)

    def test_an_impossible_depth_is_refused(self):
        with self.assertRaises(ValueError):
            CifarResNet(21)
