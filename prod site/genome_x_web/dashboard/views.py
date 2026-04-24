from django.shortcuts import render
from django.http import HttpResponse
from .forms import FASTAUploadForm
from .models import AnalysisRun
from .services import AnalysisError, run_analysis


def home(request):
    form = FASTAUploadForm(request.POST or None, request.FILES or None)

    if request.method == "POST":
        if form.is_valid():
            try:
                analysis = run_analysis(form.cleaned_data["fasta_file"])
            except AnalysisError as exc:
                form.add_error("fasta_file", str(exc))
            except Exception:
                form.add_error(None, "The analysis pipeline encountered an unexpected error. Please retry the run.")
            else:
                request.session["results_csv"] = analysis["report_csv"]
                return render(
                    request,
                    "dashboard.html",
                    {
                        "form": FASTAUploadForm(),
                        "candidates": analysis["qualified_candidates"],
                        "charts": analysis["charts"],
                        "analysis_run": analysis["analysis_run"],
                        "summary": analysis["summary"],
                    },
                )

    recent_runs = list(AnalysisRun.objects.all()[:3])

    return render(
        request,
        "index.html",
        {
            "form": form,
            "recent_runs": recent_runs,
        },
    )

def download_csv(request):
    csv_data = request.session.get("results_csv")
    if csv_data:
        response = HttpResponse(csv_data, content_type="text/csv")
        response['Content-Disposition'] = 'attachment; filename="genome_x_report.csv"'
        return response
    return HttpResponse("No data available.")
