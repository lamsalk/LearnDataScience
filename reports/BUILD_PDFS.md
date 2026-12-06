# Building the PDFs with Pandoc + Eisvogel

Requirements: Pandoc 3.x, a TeX distribution with XeLaTeX (TeX Live / MiKTeX), the Inter font,
and the Eisvogel template (`eisvogel.latex`, included here; v2.4.2).

Run from the `reports/` folder (the Markdown files use `figures/...` image paths):

```bash
# Report (A4, Eisvogel title page and table of contents)
pandoc Capstone_Report.md -o Capstone_Report_Eisvogel.pdf \
  --from markdown --template eisvogel.latex --pdf-engine=xelatex --listings

# Slides (16:9 Beamer, metropolis theme)
pandoc Capstone_Slides.md -o Capstone_Slides_Eisvogel.pdf \
  --from markdown --to beamer --template eisvogel.latex --pdf-engine=xelatex \
  --slide-level=2 --columns=30
```

Edit the `[Your Name]`, `[Your ID]` and `[your-username]` placeholders in both Markdown files first.
