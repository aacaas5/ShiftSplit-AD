# Building the ShiftSplit-AD Paper

MiKTeX or another LaTeX distribution is required.

Main manuscript:

```text
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

arXiv manuscript:

```text
cd paper/arxiv
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The paper uses only local source files and figures. Datasets are not needed to compile the manuscript, and Python is not required to compile the final source. The `arxiv` folder is self-contained.
