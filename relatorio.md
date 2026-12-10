# Trabalho computacional de Programação Não Linear

PPGCC/IFCE · Semestre 2026.2

## Parte 1 — Gradiente descendente

### Objetivo

Comparar o efeito da busca em reta exata e da busca por retrocesso na trajetória e no erro do gradiente descendente. Os casos de referência vêm das páginas 469 e 470 de Boyd e Vandenberghe.

### Funções, gradientes e Hessianas

#### Quadrática (p. 469)

$$
f(x)=\frac{x_1^2+\gamma x_2^2}{2},\qquad \gamma>0.
$$

Derivando em relação a cada coordenada, obtêm-se $\partial_1 f=x_1$ e $\partial_2 f=\gamma x_2$. Derivando novamente, as derivadas mistas são nulas.

$$
\nabla f(x)=\begin{bmatrix}x_1\\\gamma x_2\end{bmatrix},\qquad
H=\nabla^2f(x)=\begin{bmatrix}1&0\\0&\gamma\end{bmatrix}.
$$

O gradiente se anula em $x^\star=(0,0)$, com $f^\star=0$. A Hessiana é definida positiva e tem número de condição $\kappa_2(H)=\max(\gamma,1/\gamma)$.

#### Exponencial (p. 470)

Sejam $u=e^{x_1+3x_2-0{,}1}$, $v=e^{x_1-3x_2-0{,}1}$ e $w=e^{-x_1-0{,}1}$. Assim, $f=u+v+w$. Pela regra da cadeia, $\partial_1u=u$, $\partial_1v=v$, $\partial_1w=-w$, $\partial_2u=3u$, $\partial_2v=-3v$ e $\partial_2w=0$. Essas relações também permitem diferenciar o gradiente e obter a Hessiana.

$$
\nabla f(x)=\begin{bmatrix}u+v-w\\3(u-v)\end{bmatrix},\qquad
\nabla^2 f(x)=\begin{bmatrix}u+v+w&3(u-v)\\3(u-v)&9(u+v)\end{bmatrix}.
$$

A segunda componente do gradiente se anula quando $u=v$, o que implica $x_2=0$. Com $x_2=0$, a primeira componente fornece $2e^{x_1}=e^{-x_1}$. Portanto, $x^\star=(-\tfrac12\log 2,0)$ e $f^\star=2\sqrt{2}\,e^{-0{,}1}$. A Hessiana é definida positiva porque é a soma de produtos externos dos vetores dos expoentes, ponderados por $u$, $v$ e $w$, e esses vetores geram $\mathbb{R}^2$.

### Método e parâmetros

Em cada iteração, calcula-se $d=-\nabla f(x)$ e atualiza-se $x$ para $x+td$. Cada execução registra os pontos e os valores da função.

- **Busca em reta exata.** Na quadrática, o passo vem da solução analítica $t=-(\nabla f(x)^\top d)/(d^\top H d)$. Na exponencial, dobra-se o limite superior, iniciando em $1$, até delimitar uma raiz de $\phi'(t)=\nabla f(x+td)^\top d$. A bisseção localiza a raiz com tolerância de $10^{-12}\max(1,t)$ na largura do intervalo, abaixo da tolerância externa do gradiente.
- **Busca por retrocesso.** Testa-se $t=1$ e reduz-se o passo por um fator $\beta$ até satisfazer $f(x+td)\le f(x)+\alpha t\nabla f(x)^\top d$. Usa-se $\alpha=0{,}1$ e $\beta=0{,}7$, os valores do exemplo exponencial, também mantidos na quadrática para evitar variar a regra do retrocesso entre os casos.
- **Parada.** Usa-se $\|\nabla f(x)\|_2\le10^{-6}$ para comparar as buscas com a mesma exigência de estacionariedade. O limite de 3000 iterações serve como proteção. Os ótimos analíticos são usados para medir o erro $f(x^{(k)})-f^\star$ nos gráficos.

### Configurações

| Função | Caso de referência | Variação |
|---|---|---|
| Quadrática | $\gamma=10$, $x^{(0)}=(10,1)$ | $\gamma=50$, com o mesmo ponto inicial, para observar o efeito do condicionamento. |
| Exponencial | $x^{(0)}=(-1,1)$, conforme o código oficial das figuras | $x^{(0)}=(1,1)$, com a mesma função e os mesmos parâmetros de busca. |

### Resultados

Executado com Python 3.11.6, NumPy 2.4.6 e Matplotlib 3.11.2. As oito execuções atingiram a tolerância do gradiente.

| Caso | $\kappa_2(H(x^{(0)}))$ | Iterações (exata / retrocesso) | Erro final (exata / retrocesso) |
|---|---:|---:|---:|
| Quadrática, $\gamma=10$ | 10 | 83 / 82 | $1{,}877\times10^{-13}$ / $1{,}169\times10^{-13}$ |
| Quadrática, $\gamma=50$ | 50 | 75 / 404 | $2{,}119\times10^{-13}$ / $1{,}390\times10^{-13}$ |
| Exponencial, $x^{(0)}=(-1,1)$ | 29,66 | 14 / 36 | $3{,}730\times10^{-14}$ / $4{,}352\times10^{-14}$ |
| Exponencial, $x^{(0)}=(1,1)$ | 668,75 | 21 / 36 | $1{,}510\times10^{-14}$ / $2{,}220\times10^{-14}$ |

![Curvas de nível, trajetórias e erro da quadrática com gama 10](resultados/gradiente/quadratica-gama10.png)

![Curvas de nível, trajetórias e erro da quadrática com gama 50](resultados/gradiente/quadratica-gama50.png)

![Curvas de nível, trajetórias e erro da exponencial com o início do livro](resultados/gradiente/exponencial-livro.png)

![Curvas de nível, trajetórias e erro da exponencial com o início alternativo](resultados/gradiente/exponencial-inicio-alternativo.png)

#### Figuras com tentativas da busca em reta

As figuras acima mostram os iterados aceitos. Nas versões abaixo, as cruzes laranja marcam os passos rejeitados pelo retrocesso e as cruzes azuis marcam as sondagens da busca exata por bisseção. Na quadrática, a busca exata determina o passo pela fórmula analítica. Na exponencial, o custo das sondagens é calculado para a figura. A busca usa o gradiente nesses pontos para localizar o passo.

Na coluna esquerda, os pontos aparecem pelas suas coordenadas, com uma ampliação na região das trajetórias aceitas. Na direita, cada ponto mostra $f(x)-f^\star$. Os inteiros no eixo horizontal marcam os iterados aceitos e as posições entre eles representam a ordem das tentativas da busca em reta.

- [Quadrática com $\gamma=10$ — com tentativas](resultados/gradiente/quadratica-gama10-com-tentativas.png)
- [Quadrática com $\gamma=50$ — com tentativas](resultados/gradiente/quadratica-gama50-com-tentativas.png)
- [Exponencial com o ponto inicial do livro — com tentativas](resultados/gradiente/exponencial-livro-com-tentativas.png)
- [Exponencial com ponto inicial alternativo — com tentativas](resultados/gradiente/exponencial-inicio-alternativo-com-tentativas.png)

### Discussão desta etapa

Na quadrática com $\gamma=10$, os dois métodos precisaram de praticamente o mesmo número de iterações. Com a busca exata, os iterados e os valores de $f$ coincidiram com as expressões analíticas da página 469, dentro de uma tolerância relativa de $10^{-12}$.

Ao aumentar $\gamma$ de 10 para 50, o retrocesso passou de 82 para 404 iterações. A busca exata passou de 83 para 75. Mantivemos $x^{(0)}=(10,1)$, de modo que a mudança de $\gamma$ alterou tanto a curvatura quanto a direção inicial do gradiente. O número de condição caracteriza a anisotropia da quadrática e entra no limite de pior caso. O desempenho de um percurso específico depende também da orientação dos passos.

Na exponencial, a busca exata exigiu menos iterações nos dois pontos iniciais. Com o ponto alternativo, a Hessiana começou mais mal condicionada e a busca exata exigiu sete iterações adicionais. Ambos os trajetos chegam à região do ótimo, onde $\kappa_2(H(x^\star))=4{,}5$. A comparação é por número de iterações. Na exponencial, uma iteração da busca exata inclui várias avaliações do gradiente para delimitar a raiz e fazer a bisseção.

### Código

- [Implementação do gradiente descendente](metodos/gradiente_descendente.py)
- [Execução dos experimentos](experimentos/gradiente_descendente.py)

## Parte 1 — Descida mais íngreme com norma quadrática

### Direção e busca em reta

A norma $\|d\|_P=\sqrt{d^\top P d}$ usa uma matriz $P$ simétrica e definida positiva. Para encontrar a direção unitária de maior redução linear do custo, minimiza-se $g^\top d$ sob $\|d\|_P\le 1$, com $g=\nabla f(x)$. Na variável $u=P^{1/2}d$, a restrição é $\|u\|_2\le 1$ e o custo linear é $(P^{-1/2}g)^\top u$. Pela desigualdade de Cauchy–Schwarz, o mínimo ocorre na direção oposta a $P^{-1/2}g$. Voltando a $d$, a direção unitária é $-P^{-1}g/\sqrt{g^\top P^{-1}g}$.

O algoritmo usa a direção sem normalização do livro, obtida pelo sistema $Pd=-g$. Para $g\ne0$, vale $g^\top d=-g^\top P^{-1}g<0$. A busca começa em $t=1$ e testa o retrocesso com $\alpha=0{,}1$ e $\beta=0{,}7$, como no exemplo da página 481. Para comparar com as execuções anteriores, mantivemos a tolerância $\|\nabla f(x)\|_2\le10^{-6}$ e o limite de 3000 iterações.

### Matrizes e condicionamento

Na quadrática, usamos a matriz identidade $P=I$ como referência, a Hessiana $P=H=\operatorname{diag}(1,\gamma)$ para ajustar a escala à curvatura e $P=\operatorname{diag}(4,1)$, com peso 4 em $x_1$ e 1 em $x_2$, para acentuar a diferença de curvatura entre os eixos. Na exponencial, começamos com $P_1=\operatorname{diag}(2,8)$ e $P_2=\operatorname{diag}(8,2)$, da página 481. Também usamos $P=H(x^\star)$ como referência experimental, já que o ponto ótimo desta função é conhecido analiticamente.

A mudança de coordenadas $\bar x=P^{1/2}x$ produz a Hessiana transformada $\bar H=P^{-1/2}HP^{-1/2}$. A tabela mostra $\kappa_2(\bar H)$ no ponto inicial e no ótimo. A Hessiana original tem número de condição 10 ou 50 nas quadráticas. Na exponencial, ele vale 29,655 em $(-1,1)$, 668,755 em $(1,1)$ e 4,5 no ótimo.

| Caso | $P$ | $\kappa_2(P)$ | $\kappa_2(\bar H)$ início / ótimo | Iterações | Erro final |
|---|---|---:|---:|---:|---:|
| Quadrática, $\gamma=10$ | $I$ | 1 | 10 / 10 | 82 | $1{,}169\times10^{-13}$ |
| Quadrática, $\gamma=10$ | $H$ | 10 | 1 / 1 | 1 | 0 |
| Quadrática, $\gamma=10$ | $\operatorname{diag}(4,1)$ | 4 | 40 / 40 | 319 | $2{,}605\times10^{-13}$ |
| Quadrática, $\gamma=50$ | $I$ | 1 | 50 / 50 | 404 | $1{,}390\times10^{-13}$ |
| Quadrática, $\gamma=50$ | $H$ | 50 | 1 / 1 | 1 | 0 |
| Quadrática, $\gamma=50$ | $\operatorname{diag}(4,1)$ | 4 | 200 / 200 | 1588 | $3{,}552\times10^{-13}$ |
| Exponencial, $x^{(0)}=(-1,1)$ | $P_1$ | 4 | 13,355 / 1,125 | 20 | $1{,}554\times10^{-14}$ |
| Exponencial, $x^{(0)}=(-1,1)$ | $P_2$ | 4 | 100,915 / 18 | 131 | $8{,}660\times10^{-14}$ |
| Exponencial, $x^{(0)}=(-1,1)$ | $H(x^\star)$ | 4,5 | 12,965 / 1 | 6 | $8{,}882\times10^{-16}$ |
| Exponencial, $x^{(0)}=(1,1)$ | $P_1$ | 4 | 282,182 / 1,125 | 17 | $2{,}132\times10^{-14}$ |
| Exponencial, $x^{(0)}=(1,1)$ | $P_2$ | 4 | 2291,413 / 18 | 147 | $1{,}474\times10^{-13}$ |
| Exponencial, $x^{(0)}=(1,1)$ | $H(x^\star)$ | 4,5 | 270,505 / 1 | 6 | 0 |

### Figuras

| Caso | Iterados aceitos | Com tentativas do retrocesso |
|---|---|---|
| Quadrática, $\gamma=10$ | [Figura](resultados/descida-mais-ingreme/quadratica-gama10.png) | [Figura detalhada](resultados/descida-mais-ingreme/quadratica-gama10-com-tentativas.png) |
| Quadrática, $\gamma=50$ | [Figura](resultados/descida-mais-ingreme/quadratica-gama50.png) | [Figura detalhada](resultados/descida-mais-ingreme/quadratica-gama50-com-tentativas.png) |
| Exponencial do livro | [Figura](resultados/descida-mais-ingreme/exponencial-livro.png) | [Figura detalhada](resultados/descida-mais-ingreme/exponencial-livro-com-tentativas.png) |
| Exponencial com outro ponto inicial | [Figura](resultados/descida-mais-ingreme/exponencial-inicio-alternativo.png) | [Figura detalhada](resultados/descida-mais-ingreme/exponencial-inicio-alternativo-com-tentativas.png) |

### Discussão desta etapa

Com $P=I$, resolver $Pd=-g$ dá a direção do gradiente descendente e reproduz seus iterados com retrocesso. Nas quadráticas, $g=Hx$ e $P=H$ dão $d=-x$. O retrocesso aceita $t=1$ e o método chega ao ótimo em um passo.

Na exponencial com a configuração do livro, $P_1$ exigiu 20 iterações e $P_2$, 131. Embora ambas as matrizes tenham $\kappa_2(P)=4$, elas escalam eixos diferentes. Perto do ótimo, a Hessiana transformada tem número de condição 1,125 com $P_1$ e 18 com $P_2$. A diferença está de acordo com as trajetórias e as curvas de erro observadas. A escolha $P=H(x^\star)$ deixa a Hessiana transformada igual à identidade no ótimo e levou seis iterações nos dois pontos iniciais testados.

### Código

- [Implementação da descida mais íngreme](metodos/descida_mais_ingreme.py)
- [Execução dos experimentos](experimentos/descida_mais_ingreme.py)

## Referências

- BOYD, S.; VANDENBERGHE, L. *Convex Optimization*. Cambridge University Press, 2004. Seções 9.2 a 9.4. [Livro](https://web.stanford.edu/~boyd/cvxbook/)
- [Código original das figuras 9.3 a 9.5 e 9.11 a 9.15](https://web.stanford.edu/~boyd/cvxbook/cvxbook_examples/chap9/figure_9_3.m)
