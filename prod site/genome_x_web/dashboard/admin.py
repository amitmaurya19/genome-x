from django.contrib import admin

from .models import AnalysisRun, GuideCandidate


class GuideCandidateInline(admin.TabularInline):
    model = GuideCandidate
    extra = 0
    readonly_fields = (
        "rank",
        "source_record",
        "position",
        "sequence",
        "pam",
        "gc_content",
        "predicted_efficiency",
        "composite_score",
        "specificity_score",
        "risk_level",
        "rationale",
        "created_at",
    )


@admin.register(AnalysisRun)
class AnalysisRunAdmin(admin.ModelAdmin):
    list_display = (
        "uploaded_filename",
        "status",
        "record_count",
        "candidate_count",
        "qualified_count",
        "top_efficiency",
        "created_at",
    )
    list_filter = ("status", "created_at")
    search_fields = ("uploaded_filename", "notes")
    readonly_fields = (
        "uploaded_filename",
        "record_count",
        "candidate_count",
        "qualified_count",
        "mean_efficiency",
        "top_efficiency",
        "mean_gc_content",
        "status",
        "notes",
        "created_at",
    )
    inlines = [GuideCandidateInline]
