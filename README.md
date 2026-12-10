# trab-prog-nao-linear-js-daniel

Trabalho computacional de Programação Não Linear do PPGCC/IFCE.
O [registro do experimento](relatorio.md) reúne a formulação, os parâmetros e os resultados para o relatório.

## Reproduzir o experimento de gradiente descendente

Com Python 3.10 ou superior, execute na raiz do repositório.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experimentos_gradiente.py
```

O script imprime os resultados numéricos e gera duas versões de cada figura em `resultados/gradiente/`. Os arquivos com sufixo `-com-tentativas` incluem os passos intermediários da busca em reta.
