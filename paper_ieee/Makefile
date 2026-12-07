# IEEEtran conference template (IEEEtran.cls 1.8b and IEEEtran.bst from CTAN).
LATEXMK ?= latexmk

.PHONY: pdf figures clean

pdf:
	$(LATEXMK) -pdf -interaction=nonstopmode -file-line-error -outdir=build main.tex

figures:      # all four figures
	cd .. && python scripts/plot_nrx_ieee_figures.py

clean:
	rm -rf build
