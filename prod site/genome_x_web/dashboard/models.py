from django.db import models


class AnalysisRun(models.Model):
    STATUS_COMPLETED = "completed"
    STATUS_FAILED = "failed"
    STATUS_CHOICES = [
        (STATUS_COMPLETED, "Completed"),
        (STATUS_FAILED, "Failed"),
    ]

    uploaded_filename = models.CharField(max_length=255)
    record_count = models.PositiveIntegerField(default=0)
    candidate_count = models.PositiveIntegerField(default=0)
    qualified_count = models.PositiveIntegerField(default=0)
    mean_efficiency = models.FloatField(default=0.0)
    top_efficiency = models.FloatField(default=0.0)
    mean_gc_content = models.FloatField(default=0.0)
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=STATUS_COMPLETED)
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.uploaded_filename} ({self.created_at:%Y-%m-%d %H:%M})"


class GuideCandidate(models.Model):
    analysis_run = models.ForeignKey(
        AnalysisRun,
        on_delete=models.CASCADE,
        related_name="guide_candidates",
    )
    source_record = models.CharField(max_length=255)
    rank = models.PositiveIntegerField()
    position = models.PositiveIntegerField()
    sequence = models.CharField(max_length=32)
    pam = models.CharField(max_length=8)
    gc_content = models.FloatField()
    predicted_efficiency = models.FloatField()
    composite_score = models.FloatField()
    specificity_score = models.FloatField()
    risk_level = models.CharField(max_length=16)
    rationale = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["rank", "-predicted_efficiency"]

    def __str__(self):
        return f"{self.sequence} ({self.risk_level})"
