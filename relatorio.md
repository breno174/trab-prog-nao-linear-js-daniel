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

#### Quadrática com busca exata para três valores de gama

Partimos de $x^{(0)}=(10,1)$ e mantivemos a busca em reta exata e a tolerância $\|\nabla f(x)\|_2\le10^{-6}$. O caso $\gamma=10$ reproduz a página 469 do livro. Os casos $\gamma=2$ e $\gamma=50$ mudam o peso de $x_2^2$ na função e a relação entre as curvaturas dos dois eixos. O ponto ótimo é $(0,0)$ e o custo mínimo é zero nos três casos.

| $\gamma$ | Custo inicial | Primeiro passo $t_0$ | Custo após o primeiro passo | Redução no primeiro passo | Iterações até erro $\le10^{-8}$ | Iterações até a parada |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 51 | 0,96296 | 0,92593 | 98,18% | 6 | 9 |
| 10 | 55 | 0,18182 | 36,81818 | 33,06% | 56 | 83 |
| 50 | 75 | 0,02078 | 47,98161 | 36,02% | 51 | 75 |

![Três trajetórias nas curvas de nível e comparação do erro por iteração](resultados/gradiente/quadratica-busca-exata-gamas-2-10-50.png)

Os painéis de trajetória usam os mesmos limites nos eixos e os mesmos níveis de custo. O círculo vazado mostra o ponto aceito após o primeiro passo. No painel de baixo, o erro é $f(x^{(k)})-f^\star$, igual ao custo porque $f^\star=0$.

No início, $x_1=10$ contribui com 50 unidades de custo em todos os casos. A direção inicial é $(-10,-\gamma)$, enquanto a direção do início até o ótimo é $(-10,-1)$. Para $\gamma=2$, a busca exata aproveita o alinhamento entre essas direções e leva $x_1$ de 10 a aproximadamente 0,37 em um passo. A contribuição de $x_1$ cai de 50 para cerca de 0,069. Nesse ponto, $x_2\approx-0{,}93$ responde por quase todo o custo restante, de aproximadamente 0,926. Para $\gamma=10$ e $\gamma=50$, o primeiro passo se concentra mais em mover $x_2$. A primeira coordenada ainda fica perto de 8,18 e 9,79, respectivamente.

Com $\gamma=50$, a Hessiana é mais mal condicionada que com $\gamma=10$, mas o custo caiu cerca de 36% por passo neste percurso, ante 33% para $\gamma=10$. Com $\gamma=50$, o segundo passo já leva $x_1$ de aproximadamente 9,79 a 6,40 depois de o primeiro ter reduzido $x_2$ quase a zero. O condicionamento informa sobre o pior caso, enquanto a redução efetiva depende do ponto inicial e das direções visitadas.

Na seção 9.3.2 do livro, Boyd e Vandenberghe usam $x^{(0)}=(\gamma,1)$ na derivação da taxa de convergência e escolhem $\gamma=10$ para ilustrar a trajetória na Figura 9.2. A página 470 afirma que a busca exata chega ao ótimo em um passo com $\gamma=1$. Nesse caso, as curvas de nível são circulares e o gradiente negativo aponta para a origem de qualquer ponto inicial diferente dela. A tabela deste experimento mantém $x^{(0)}=(10,1)$ para isolar o efeito de variar $\gamma$. Na execução com $\gamma=50$, mudar somente o ponto inicial para $(50,1)$, como na derivação do livro, elevou o total de 75 para 452 iterações. Com $\gamma=10$ e início em $(10,0)$, a busca exata chegou à origem em uma única iteração. [Boyd e Vandenberghe, páginas 469–470](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=483)

### Código

- [Implementação do gradiente descendente](metodos/gradiente_descendente.py)
- [Execução dos experimentos](experimentos/gradiente_descendente.py)

## Parte 1 — Descida mais íngreme com norma quadrática

### Direção e busca em reta

A norma $\|d\|_P=\sqrt{d^\top P d}$ usa uma matriz $P$ simétrica e definida positiva. Para encontrar a direção unitária de maior redução linear do custo, minimiza-se $g^\top d$ sob $\|d\|_P\le 1$, com $g=\nabla f(x)$. Na variável $u=P^{1/2}d$, a restrição é $\|u\|_2\le 1$ e o custo linear é $(P^{-1/2}g)^\top u$. Pela desigualdade de Cauchy–Schwarz, o mínimo ocorre na direção oposta a $P^{-1/2}g$. Voltando a $d$, a direção unitária é $-P^{-1}g/\sqrt{g^\top P^{-1}g}$.

O algoritmo usa a direção sem normalização do livro, obtida pelo sistema $Pd=-g$. Para $g\ne0$, vale $g^\top d=-g^\top P^{-1}g<0$. A busca começa em $t=1$ e testa o retrocesso com $\alpha=0{,}1$ e $\beta=0{,}7$, como no exemplo da página 481. Para comparar com as execuções anteriores, mantivemos a tolerância $\|\nabla f(x)\|_2\le10^{-6}$ e o limite de 3000 iterações.

### Matrizes e condicionamento

Para atender à orientação da página 2 do enunciado, cada comparação mantém a função, o ponto inicial, a tolerância e os parâmetros de retrocesso fixos. A matriz $P$ é a variável experimental. Os casos com outro $\gamma$ ou outro ponto inicial são comparações independentes, nas quais repetimos o teste das matrizes.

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

Os três painéis superiores mostram as curvas de nível e os iterados em $\bar x=P^{1/2}x$, com a mesma proporção entre os eixos dentro de cada painel. As curvas mantêm os níveis de custo da função original. Os painéis inferiores comparam as trajetórias em $x$ e o erro por iteração. Na versão com tentativas, as cruzes indicam os passos rejeitados nas coordenadas originais e na curva de erro.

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

## Parte 1 — Método de Newton com retrocesso

### Passo de Newton e critério de parada

A seção 9.5 do livro apresenta, na página 484, a aproximação quadrática de Taylor de $f$ em $x$.

$$
q_x(d) = f(x) + \nabla f(x)^\top d + \tfrac12 d^\top \nabla^2 f(x)d.
$$

Para minimizar $q_x$, igualamos seu gradiente em relação a $d$ a zero. Isso dá o sistema $\nabla^2 f(x)d=-\nabla f(x)$, que resolvemos a cada iteração com o gradiente e a Hessiana analíticos das duas funções. A Hessiana é definida positiva nesses problemas, então $d$ é uma direção de descida sempre que $\nabla f(x)\ne0$.

O Algoritmo 9.5, na página 487, usa $\lambda^2/2=-\tfrac12\nabla f(x)^\top d$ como estimativa da diferença entre o custo atual e o mínimo do modelo quadrático. Reproduzimos a tolerância do código das figuras 9.19 e 9.20, com $\lambda^2/2\le5\times10^{-9}$. Na busca em reta, começamos com $t=1$ e usamos os parâmetros do exemplo da página 492, $\alpha=0{,}1$ e $\beta=0{,}7$. A atualização é $x\gets x+td$ e o limite é de 3000 iterações.

O requisito específico de Newton no enunciado é a busca por retrocesso. A direção usa a Hessiana avaliada no iterado atual, que é constante nas quadráticas e muda ao longo da trajetória na exponencial.

### Resultados

Mantivemos os pontos iniciais, as funções e as variações usados nos experimentos anteriores.

| Caso | Iterações | Tentativas rejeitadas | Erro final $f(x)-f^\star$ | $\kappa_2(H)$ início / final |
|---|---:|---:|---:|---:|
| Quadrática, $\gamma=10$ | 1 | 0 | 0 | 10 / 10 |
| Quadrática, $\gamma=50$ | 1 | 0 | 0 | 50 / 50 |
| Exponencial, $x^{(0)}=(-1,1)$ | 5 | 0 | $7{,}863\times10^{-12}$ | 29,655 / 4,500 |
| Exponencial, $x^{(0)}=(1,1)$ | 7 | 0 | $3{,}912\times10^{-11}$ | 668,755 / 4,500 |

### Figuras

No plano original, as elipses mostram o conjunto $v^\top H_k v=1$ centrado em $x^{(k)}$ para $k=0,1$, como na Figura 9.19 do livro. O painel de convergência compara o erro real com $\lambda^2/2$ e indica a tolerância usada na parada. Os painéis inferiores mostram a aproximação quadrática de Taylor ao longo do primeiro passo e os valores de $t$ aceitos pelo retrocesso.

| Caso | Iterados aceitos | Com tentativas do retrocesso |
|---|---|---|
| Quadrática, $\gamma=10$ | [Figura](resultados/newton/quadratica-gama10.png) | [Figura detalhada](resultados/newton/quadratica-gama10-com-tentativas.png) |
| Quadrática, $\gamma=50$ | [Figura](resultados/newton/quadratica-gama50.png) | [Figura detalhada](resultados/newton/quadratica-gama50-com-tentativas.png) |
| Exponencial do livro | [Figura](resultados/newton/exponencial-livro.png) | [Figura detalhada](resultados/newton/exponencial-livro-com-tentativas.png) |
| Exponencial com outro ponto inicial | [Figura](resultados/newton/exponencial-inicio-alternativo.png) | [Figura detalhada](resultados/newton/exponencial-inicio-alternativo-com-tentativas.png) |

### Discussão desta etapa

Para a quadrática, o modelo de Taylor coincide com a função, e $\nabla f(x)=Hx$ dá $d=-x$. Com $t=1$, o método chega à origem em uma iteração para ambos os valores de $\gamma$. Na exponencial com o ponto inicial do livro, o erro caiu de $5{,}615\times10^{-6}$ para $7{,}863\times10^{-12}$ no último passo, comportamento compatível com a convergência quadrática perto do ótimo.

O teste de Armijo aceitou $t=1$ em todas as atualizações dos quatro casos. Para verificar a redução do passo, usamos também o teste unidimensional $f(x)=e^x-x$ com início em $x=-3$. O retrocesso rejeitou as cinco primeiras tentativas da primeira iteração e aceitou $t=0{,}7^5=0{,}16807$.

### Efeito do passo inicial, dos parâmetros de Armijo e da tolerância

Fixamos a quadrática com $\gamma=50$ e $x^{(0)}=(10,1)$, cujo custo inicial é 75 e cujo ótimo está em $(0,0)$. Usamos $(t_{\mathrm{inicial}},\alpha,\beta)=(1,0{,}1,0{,}7)$ e tolerância de $5\times10^{-9}$ como referência. Em cada comparação, apenas o parâmetro de interesse muda entre as duas configurações. Contamos como iteração cada atualização aceita e somamos as tentativas rejeitadas em todas as atualizações.

| Passo inicial | $\alpha$ | $\beta$ | Tolerância | Primeiro passo aceito | Iterações | Rejeições | Custo final |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,1 | 0,7 | $5\times10^{-9}$ | 1 | 1 | 0 | 0 |
| 0,5 | 0,1 | 0,7 | $5\times10^{-9}$ | 0,5 | 17 | 0 | $4{,}366\times10^{-9}$ |
| 1,5 | 0,1 | 0,7 | $5\times10^{-9}$ | 1,5 | 17 | 0 | $4{,}366\times10^{-9}$ |
| 80 | 0,1 | 0,7 | $5\times10^{-9}$ | 1,58186 | 22 | 242 | $3{,}366\times10^{-9}$ |
| 2 | 0,1 | 0,7 | $5\times10^{-9}$ | 1,4 | 13 | 13 | $3{,}378\times10^{-9}$ |
| 2 | 0,1 | 0,5 | $5\times10^{-9}$ | 1 | 1 | 1 | 0 |
| 1,5 | 0,4 | 0,7 | $5\times10^{-9}$ | 1,05 | 4 | 4 | $2{,}930\times10^{-9}$ |
| 0,5 | 0,1 | 0,7 | $10^{-6}$ | 0,5 | 14 | 0 | $2{,}794\times10^{-7}$ |
| 0,5 | 0,1 | 0,7 | $10^{-12}$ | 0,5 | 24 | 0 | $2{,}665\times10^{-13}$ |

![Primeiros iterados, erro de custo e tentativas com diferentes passos iniciais](resultados/newton/parametros/newton-passo-inicial.png)

Nesta quadrática, a direção de Newton é $d=-x$, de modo que $x^{(k+1)}=(1-t)x^{(k)}$. Com $t=1$, o iterado chega à origem. Com $t=0{,}5$, o iterado fica a meia distância da origem, do mesmo lado. Com $t=1{,}5$, fica à mesma distância que no caso anterior, do lado oposto. Os dois passos dividem o custo por quatro e produzem a mesma curva de convergência. Os sinais de $x_1^{(k)}$ distinguem as trajetórias. Com passo inicial 80, o retrocesso reinicia em 80 a cada iteração e rejeita onze candidatos antes de aceitar $t\approx1{,}58186$. Esse passo cruza a origem, e o custo fica em cerca de 33,86% do valor anterior.

![Efeitos de beta, alfa e da tolerância](resultados/newton/parametros/newton-retrocesso-e-parada.png)

Para esta função, $f(x+td)=(1-t)^2f(x)$ e $\nabla f(x)^\top d=-2f(x)$. Em um iterado com custo positivo, o critério de Armijo equivale a $0<t\le 2(1-\alpha)$. Com $\alpha=0{,}1$, o limite de aceitação é 1,8. Partindo de $t=2$, ambos os testes rejeitam o primeiro candidato. A escolha de $\beta$ determina o próximo candidato, 1,4 com $\beta=0{,}7$ e 1 com $\beta=0{,}5$. Para isolar o efeito de $\alpha$, partimos de $t=1{,}5$ e mantemos $\beta=0{,}7$. Ao aumentar $\alpha$ para 0,4, o limite de aceitação cai para 1,2. Isso faz a busca rejeitar 1,5 e aceitar 1,05.

Os três testes de tolerância, com passo inicial 0,5, percorrem a mesma sequência de iterados até que cada um atinja seu limiar de parada. Como $\lambda^2/2=f(x)$ nesta quadrática, o erro de custo no último ponto fica abaixo do limiar escolhido. Os marcadores do último painel localizam a parada na mesma curva.

Reproduza os testes com `python -m experimentos.newton_parametros`. [Código do experimento](experimentos/newton_parametros.py)

### Comparação com o mesmo erro objetivo

Como os métodos usam critérios de parada diferentes, a tabela compara o primeiro iterado com $f(x^{(k)})-f^\star\le10^{-8}$. A coluna de descida mais íngreme usa $P=H$ nas quadráticas e $P_1=\operatorname{diag}(2,8)$ na exponencial.

| Caso | Gradiente com busca exata | Gradiente com retrocesso | Descida mais íngreme | Newton |
|---|---:|---:|---:|---:|
| Quadrática, $\gamma=10$ | 56 | 55 | 1 | 1 |
| Quadrática, $\gamma=50$ | 51 | 270 | 1 | 1 |
| Exponencial do livro | 9 | 24 | 12 | 5 |
| Exponencial com outro ponto inicial | 13 | 23 | 10 | 7 |

Newton atingiu o alvo com menos iterações na exponencial. Cada iteração envolve avaliar a Hessiana e resolver um sistema linear. A comparação mede a quantidade de atualizações até o alvo.

### Código

- [Implementação do método de Newton](metodos/newton.py)
- [Execução dos experimentos](experimentos/newton.py)

## Parte 2 — Newton com início factível

### Problema e geração da instância

O enunciado pede minimizar $f(x)=\sum_{i=1}^{150}x_i\log x_i$ sujeito a $Ax=b$, com $x_i>0$. A semente 42 gera uma matriz $A\in\mathbb{R}^{40\times150}$ com entradas normais padrão independentes e um vetor $\hat x$ com componentes uniformes em $(0,1]$. O código verifica que $\operatorname{posto}(A)=40$. A definição $b=A\hat x$ garante que $x^{(0)}=\hat x$ satisfaz a igualdade e o domínio positivo.

Para cada termo, a primeira derivada é $1+\log x_i$ e a segunda é $1/x_i$. As derivadas mistas são zero, de modo que

$$
\nabla f(x)=\begin{bmatrix}1+\log x_1\\ \vdots\\1+\log x_{150}\end{bmatrix},\qquad
\nabla^2 f(x)=\operatorname{diag}(1/x_1,\ldots,1/x_{150}).
$$

### Passo de Newton e parâmetros

Aplicamos o Algoritmo 10.1 da página 528 do livro. Em cada iterado, resolvemos o sistema da equação (10.11), na página 526.

$$
\begin{bmatrix}
H(x)&A^\top\\ A&0
\end{bmatrix}
\begin{bmatrix}d\\w\end{bmatrix}
=
\begin{bmatrix}-\nabla f(x)\\0\end{bmatrix}.
$$

A segunda linha dá $Ad=0$, então $A(x+td)=Ax=b$, a menos de arredondamento numérico. A atualização usa retrocesso a partir de $t=1$, com $\alpha=0{,}1$ e $\beta=0{,}7$, os mesmos valores da Parte 1. O passo vai sendo multiplicado por $\beta$ até que todas as coordenadas permaneçam positivas e a condição de Armijo seja satisfeita. Usamos $d^\top H(x)d/2\le10^{-14}$ como critério de parada para obter precisão na comparação das soluções. O limite de 100 iterações protege a execução caso o critério não seja atingido.

### Verificação pelo problema dual

Para obter uma referência na mesma instância, também resolvemos o dual, como no item (c) do exercício 10.15 do livro. Ao minimizar o lagrangiano em $x$ com $\nu$ fixo, obtemos $x_i(\nu)=\exp(-1-(A^\top\nu)_i)$. A função dual é $g(\nu)=-b^\top\nu-\sum_i x_i(\nu)$. Aplicamos o Newton sem restrições da Parte 1 à função $-g$ com início em $\nu=0$ e a mesma tolerância de decremento. O gradiente de $-g$ é $b-Ax(\nu)$ e sua Hessiana é $A\operatorname{diag}(x(\nu))A^\top$.

### Resultados da instância com semente 42

| Medida | Valor |
|---|---:|
| Custo de $\hat x$ | $-37{,}643665626777$ |
| Custo final de Newton com início factível | $-49{,}973731057776$ |
| Custo de $x$ recuperado pelo dual | $-49{,}973731057776$ |
| Iterações, Newton factível / Newton dual | 7 / 5 |
| Maior $\|Ax^{(k)}-b\|_2$ ao longo dos iterados factíveis | $2{,}43\times10^{-14}$ |
| $\|Ax-b\|_2$ no ponto final factível | $1{,}91\times10^{-14}$ |
| $\|\nabla f(x)+A^\top w\|_2$ no ponto final factível | $1{,}36\times10^{-13}$ |
| Distância entre as duas soluções primais | $7{,}73\times10^{-14}$ |
| Distância entre os multiplicadores | $6{,}87\times10^{-15}$ |
| Menor coordenada do ponto final factível | $0{,}1810$ |
| $\kappa_2(H)$ no início / no ponto final factível | 111,040 / 6,416 |
| $\lambda^2/2$ no ponto final factível | $3{,}85\times10^{-27}$ |

Na primeira atualização, os candidatos com $t=1$ e $t=0{,}7$ saíram do domínio positivo. O método aceitou $t=0{,}49$ no primeiro passo e $t=1$ nas seis atualizações seguintes. A igualdade permaneceu satisfeita dentro da precisão numérica, e todas as coordenadas aceitas foram estritamente positivas.

A concordância dos pontos, custos e multiplicadores sustenta a solução encontrada. A diferença assinada entre o custo factível e o limite dual calculado foi $-7{,}1\times10^{-15}$, da ordem do arredondamento em dupla precisão. O gráfico usa o módulo dessa diferença. O Newton factível resolve um sistema de ordem 190 por iteração, e o Newton dual trabalha com uma Hessiana de ordem 40. As contagens da tabela medem iterações.

### Discussão sobre a solução da Parte 2

**O ponto ótimo e seu custo.** As 40 equações admitem muitos vetores factíveis. Para a instância de semente 42, o ponto ótimo $x^\star$ é um único vetor de 150 coordenadas, e $f^\star\approx-49{,}973731$ é o custo desse vetor. A unicidade decorre da convexidade estrita. Se dois vetores factíveis distintos atingissem o mesmo mínimo, o ponto médio ainda satisfaria $Ax=b$ e teria todas as coordenadas positivas, com custo estritamente menor.

**Como ler os resultados.** O resíduo $\|Ax-b\|_2$ mede o desvio das 40 igualdades, e a menor coordenada informa se o vetor inteiro ficou no domínio positivo. O resíduo de estacionariedade mede quanto falta para o gradiente do custo ser equilibrado pelos multiplicadores das restrições. A distância entre os vetores calculados pelas duas formulações confirma a concordância das coordenadas, além da igualdade dos custos nas casas exibidas. Nesta função, $\kappa_2(H)=\max_i x_i/\min_i x_i$, de modo que a queda de 111,040 para 6,416 indica curvaturas mais equilibradas no ponto final.

**Como o dual recupera 150 coordenadas com 40 multiplicadores.** Cada linha de $A$ fornece uma igualdade e tem um multiplicador $\nu_j$. Para cada coordenada $x_i$, a coluna $i$ de $A$ determina os pesos da soma $(A^\top\nu)_i=\sum_{j=1}^{40}A_{ji}\nu_j$. A condição de estacionariedade do lagrangiano dá $x_i(\nu)=\exp(-1-(A^\top\nu)_i)$. Assim, um palpite para $\nu$ já produz 150 valores positivos. O Newton dual ajusta os 40 multiplicadores para reduzir os desvios de $Ax(\nu)$ em relação a $b$. No Newton factível, as igualdades já são cumpridas desde $\hat x$ e a busca em reta testa se o passo preserva a positividade.

#### Primeiro passo do dual com duas variáveis

Para minimizar $x_1\log x_1+x_2\log x_2$ com $x_1+x_2=1$ e $x_1,x_2>0$, há um multiplicador $\nu$. As duas coordenadas têm o mesmo coeficiente na igualdade, de modo que $x_1(\nu)=x_2(\nu)=e^{-1-\nu}$. O erro da igualdade e sua derivada são

$$
r(\nu)=2e^{-1-\nu}-1,\qquad r'(\nu)=-2e^{-1-\nu}.
$$

Em $\nu^{(0)}=0$, a soma é $2/e\approx0{,}7358$, o erro é $r(0)\approx-0{,}2642$ e a inclinação é $r'(0)\approx-0{,}7358$. O Newton aproxima o erro após o ajuste por $r(0)+r'(0)\Delta\nu$ e iguala essa expressão a zero. Com o passo unitário, obtemos

$$
\nu^{(1)}=0-\frac{r(0)}{r'(0)}=1-\frac{e}{2}\approx-0{,}3591.
$$

Esse valor dá $x_1=x_2\approx0{,}5268$, com soma de aproximadamente 1,0537. A aproximação pela inclinação inicial passa do alvo. Os ajustes seguintes recalculam a inclinação e levam ao multiplicador ótimo $\nu^\star=\log 2-1$, que recupera $x^\star=(0{,}5,0{,}5)$. No problema de 150 variáveis, o mesmo princípio é aplicado aos 40 desvios das igualdades em conjunto.

### Figuras e dados

O painel com curvas de nível mostra uma seção afim que contém o ponto inicial, o primeiro iterado e o ponto final. As direções do plano são factíveis até erro de arredondamento, e as curvas aparecem na região com coordenadas positivas. Os demais painéis usam todos os iterados para mostrar a convergência, os resíduos e o tamanho dos passos.

- [Convergência de Newton com igualdades](resultados/newton-com-igualdades/convergencia.png)
- [Convergência com as tentativas rejeitadas](resultados/newton-com-igualdades/convergencia-com-tentativas.png)
- [Vetor inicial e coordenadas das duas soluções](resultados/newton-com-igualdades/solucoes.txt)
- [Implementação de Newton com início factível](metodos/newton_com_igualdades.py)
- [Geração da instância, comparação dual e figuras](experimentos/newton_com_igualdades.py)

## Síntese das discussões da Parte 1

- **Erro de custo e tentativas.** A ordenada $f(x^{(k)})-f^\star$ mede a diferença entre custos. Armijo pode rejeitar um candidato que reduz o custo quando a redução fica abaixo da exigida para aquele passo. As figuras com tentativas permitem ver essas avaliações internas entre as atualizações aceitas.
- **Curvatura da quadrática.** Alterar $\gamma$ muda o peso de $x_2^2$ na função. O passo único do gradiente com busca exata em $\gamma=1$ resulta da simetria desse caso. Já o Newton usa a Hessiana para calcular $d=-x$ nesta família de quadráticas e chega à origem com $t=1$ também em $\gamma=10$ e 50.
- **Escolha da matriz $P$.** Uma matriz simétrica definida positiva pode ter elementos fora da diagonal. Na exponencial, $P_1$, $P_2$ e $P_4=\begin{bmatrix}5&3\\3&5\end{bmatrix}$ têm os mesmos autovalores, 2 e 8. As direções que cada matriz privilegia em relação à curvatura da função explicam por que as trajetórias e a contagem de iterações diferem.
- **Passo e retrocesso na exponencial.** O coeficiente 3 que multiplica $x_2$ faz parte da função. O passo inicial $t=3$ é uma escolha da busca em reta. Para o Newton nessa configuração e com início em $(-1,1)$, $\beta=0{,}7$ e $\beta=0{,}5$ deram 14 atualizações cada. As rejeições caíram de 27 para 14 com $\beta=0{,}5$, mostrando que a mesma contagem de atualizações pode envolver quantidades diferentes de avaliações internas.

## Referências

- BOYD, S.; VANDENBERGHE, L. *Convex Optimization*. Cambridge University Press, 2004. Seções 9.2 a 9.5, seção 10.2 e exercício 10.15. [Livro](https://web.stanford.edu/~boyd/cvxbook/)
- [Código original das figuras 9.3 a 9.5, 9.11 a 9.15, 9.19 e 9.20](https://web.stanford.edu/~boyd/cvxbook/cvxbook_examples/chap9/figure_9_3.m)
