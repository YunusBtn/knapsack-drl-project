.PHONY: experiment paper clean

experiment:
	python experiments/run_experiments.py --episodes 500 --test-size 300 --validation-size 100

paper:
	cd latex && latexmk -pdf -interaction=nonstopmode main.tex
	cp latex/main.pdf paper.pdf

clean:
	rm -f latex/*.aux latex/*.bbl latex/*.blg latex/*.fls latex/*.fdb_latexmk latex/*.log latex/*.out latex/*.synctex.gz
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
