from django import forms


class FASTAUploadForm(forms.Form):
    fasta_file = forms.FileField(
        label="Genome sequence",
        help_text="Upload a FASTA file containing DNA records for guide discovery.",
    )

    max_file_size = 5 * 1024 * 1024
    valid_extensions = {".fasta", ".fa", ".fna", ".txt"}

    def clean_fasta_file(self):
        uploaded_file = self.cleaned_data["fasta_file"]
        filename = uploaded_file.name.lower()

        if not any(filename.endswith(ext) for ext in self.valid_extensions):
            raise forms.ValidationError("Upload a FASTA-compatible file (.fasta, .fa, .fna, or .txt).")

        if uploaded_file.size > self.max_file_size:
            raise forms.ValidationError("File is too large. Keep uploads under 5 MB for interactive analysis.")

        return uploaded_file
