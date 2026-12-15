# Fonte do relatório (formato SBC)

`relatorio.tex` usa o estilo oficial `sbc-template.sty` (com `sbc.bst` para a bibliografia). O PDF final é `../relatorio.pdf`.

```bash
cd relatorio
pdflatex relatorio.tex && bibtex relatorio && pdflatex relatorio.tex && pdflatex relatorio.tex
```

O exemplo oficial usa `\usepackage[brazil]{babel}`. Se a instalação TeX não tiver o suporte de português do `babel`
(arquivo `brazilian.ldf`), o fonte aplica um fallback: nomes em português definidos manualmente e sem hifenização.
O PDF versionado foi gerado com esse fallback. Em uma instalação com `babel-portuges`, o fonte usa `[brazil]` automaticamente.
O `caption2.sty` do pacote oficial não é necessário (o estilo usa o pacote `caption`).
