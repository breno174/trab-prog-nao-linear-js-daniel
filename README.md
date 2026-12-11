# trab-prog-nao-linear-js-daniel

Trabalho computacional de Programação Não Linear do PPGCC/IFCE.
O [registro do experimento](relatorio.md) reúne a formulação, os parâmetros e os resultados para o relatório.

## Estrutura

- [metodos/](metodos/) reúne um módulo por algoritmo. Os métodos de descida compartilham as regras de busca em reta.
- [experimentos/](experimentos/) reúne um script por método, as funções do livro e a geração de figuras.
- [resultados/](resultados/) reúne as figuras por método.
- [laboratorio/](laboratorio/) reúne a interface local para testar parâmetros.
- [overleaf/](overleaf/) contém o projeto LaTeX do artigo.

## Artigo no Overleaf

Importe [artigo-overleaf.zip](artigo-overleaf.zip) pelo menu **New Project → Upload Project**. O arquivo principal é [main.tex](overleaf/main.tex), com o campo de autoria no preâmbulo. O texto é organizado por seção em [overleaf/secoes/](overleaf/secoes/).

## Abrir o laboratório

Com o ambiente virtual e as dependências do trabalho instalados, execute na raiz.

```powershell
.\.venv\Scripts\python.exe -m laboratorio
```

Abra [o laboratório no navegador](http://127.0.0.1:8765/) e mantenha o terminal aberto enquanto usa a interface. Use Ctrl+C para encerrar o servidor. A opção `--porta 8766` permite escolher outra porta.

O laboratório abre na instância da Parte 2 e inclui o exemplo didático com $x_1+x_2=1$, a quadrática e a exponencial. É possível ajustar a função, o ponto inicial ou a semente, os parâmetros de busca e parada e os elementos de $P$. O botão **Fixar como referência** permite comparar o resumo com outra execução na mesma aba. Os testes do laboratório são executados em memória.

## Reproduzir os experimentos

Com Python 3.10 ou superior, execute na raiz do repositório.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m experimentos.gradiente_descendente
.\.venv\Scripts\python.exe -m experimentos.descida_mais_ingreme
.\.venv\Scripts\python.exe -m experimentos.newton
.\.venv\Scripts\python.exe -m experimentos.newton_com_igualdades
```

Cada comando imprime os resultados numéricos e gera duas versões das figuras na pasta do método, em `resultados/`. Os arquivos com sufixo `-com-tentativas` incluem os passos intermediários da busca em reta.

O último comando roda a Parte 2. A semente 42 reproduz a matriz e o ponto inicial. As 150 coordenadas das duas soluções ficam em [solucoes.txt](resultados/newton-com-igualdades/solucoes.txt).
