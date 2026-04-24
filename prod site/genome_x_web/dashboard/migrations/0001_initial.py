from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name='AnalysisRun',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('uploaded_filename', models.CharField(max_length=255)),
                ('record_count', models.PositiveIntegerField(default=0)),
                ('candidate_count', models.PositiveIntegerField(default=0)),
                ('qualified_count', models.PositiveIntegerField(default=0)),
                ('mean_efficiency', models.FloatField(default=0.0)),
                ('top_efficiency', models.FloatField(default=0.0)),
                ('mean_gc_content', models.FloatField(default=0.0)),
                ('status', models.CharField(choices=[('completed', 'Completed'), ('failed', 'Failed')], default='completed', max_length=16)),
                ('notes', models.TextField(blank=True)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
            ],
            options={'ordering': ['-created_at']},
        ),
        migrations.CreateModel(
            name='GuideCandidate',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('rank', models.PositiveIntegerField()),
                ('position', models.PositiveIntegerField()),
                ('sequence', models.CharField(max_length=32)),
                ('pam', models.CharField(max_length=8)),
                ('gc_content', models.FloatField()),
                ('predicted_efficiency', models.FloatField()),
                ('composite_score', models.FloatField()),
                ('specificity_score', models.FloatField()),
                ('risk_level', models.CharField(max_length=16)),
                ('rationale', models.CharField(max_length=255)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('analysis_run', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='guide_candidates', to='dashboard.analysisrun')),
                ('source_record', models.CharField(max_length=255)),
            ],
            options={'ordering': ['rank', '-predicted_efficiency']},
        ),
    ]
