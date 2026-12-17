# Round 2 defense

[Presentation](Round_2_Defense.pdf) · [Timed notes and Q&A](talk.md)

Run the following in this directory with TeX Live. The four PDF figures are included. The slide source includes English speaker notes hidden during projection. The theme comes from the previous Group 2 Beamer presentation.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build Round_2_Defense.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build Round_2_Defense.tex
Copy-Item -LiteralPath build/Round_2_Defense.pdf -Destination Round_2_Defense.pdf
```

Optional figure regeneration requires the project checkout, Python, NumPy, Matplotlib and Arial. Run `python figures.py` here. Source counts come from the original baseline and attempt 005 aggregate results. The script includes the rounded confidence limits from the paired audit documented in [the report](../../../results/research/FINAL_RESEARCH_REPORT.md). It does not read any question text.
