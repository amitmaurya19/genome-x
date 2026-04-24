from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .models import AnalysisRun, GuideCandidate
from .services import load_model


class DummyModel:
    def predict(self, feature_rows):
        predictions = []
        for row in feature_rows:
            gc_content = row[0]
            normalized_gc = max(0.0, 1 - abs(gc_content - 50) / 50)
            predictions.append(round(0.55 + (normalized_gc * 0.4), 4))
        return predictions


class GenomeXFlowTests(TestCase):
    def tearDown(self):
        load_model.cache_clear()

    def test_homepage_renders_platform_copy(self):
        response = self.client.get(reverse("home"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Genome-X Command Center")

    @patch("dashboard.services.load_model", return_value=DummyModel())
    def test_successful_upload_persists_analysis_and_candidates(self, _mocked_model):
        fasta = b">seq1\nAAAACCCCGGGGAAAACCCCTGGAAAACCCCGGGGAAAACCCCTGG\n"
        uploaded = SimpleUploadedFile("screen.fasta", fasta, content_type="text/plain")

        response = self.client.post(reverse("home"), {"fasta_file": uploaded})

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "dashboard.html")
        self.assertContains(response, "High-priority guide set")
        self.assertEqual(AnalysisRun.objects.count(), 1)
        self.assertGreaterEqual(GuideCandidate.objects.count(), 1)
        self.assertIn("results_csv", self.client.session)

    def test_invalid_extension_is_rejected(self):
        uploaded = SimpleUploadedFile("screen.csv", b"bad", content_type="text/csv")

        response = self.client.post(reverse("home"), {"fasta_file": uploaded})

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "index.html")
        self.assertContains(response, "Upload a FASTA-compatible file")

    @patch("dashboard.services.load_model", return_value=DummyModel())
    def test_download_endpoint_returns_csv_after_analysis(self, _mocked_model):
        fasta = b">seq1\nAAAACCCCGGGGAAAACCCCTGGAAAACCCCGGGGAAAACCCCTGG\n"
        uploaded = SimpleUploadedFile("screen.fasta", fasta, content_type="text/plain")
        self.client.post(reverse("home"), {"fasta_file": uploaded})

        response = self.client.get(reverse("download_csv"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "text/csv")
        self.assertIn("Predicted_Efficiency", response.content.decode("utf-8"))
