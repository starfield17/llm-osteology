LATEXMK = latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error
DEPS = layout.tex refs.bib $(wildcard ../figures/*.png)

.PHONY: all en zh clean
all: en zh
en: llm_osteology_en.pdf
zh: llm_osteology_zh.pdf

llm_osteology_en.pdf: main_en.tex $(DEPS)
	$(LATEXMK) -jobname=llm_osteology_en main_en.tex

llm_osteology_zh.pdf: main_zh.tex $(DEPS)
	$(LATEXMK) -jobname=llm_osteology_zh main_zh.tex

clean:
	latexmk -c -jobname=llm_osteology_en main_en.tex
	latexmk -c -jobname=llm_osteology_zh main_zh.tex
	$(RM) $(foreach edition,en zh,$(addprefix llm_osteology_$(edition),.bbl .bcf-SAVE-ERROR .bbl-SAVE-ERROR .synctex.gz))
