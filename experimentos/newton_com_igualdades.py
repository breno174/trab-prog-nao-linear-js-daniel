"""Resolve e verifica a minimização de entropia da Parte 2."""

from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from metodos._descida import Resultado, Vetor
from metodos.newton import newton
from metodos.newton_com_igualdades import ResultadoFactivel, newton_com_igualdades

from .graficos import plt


def entropia_negativa(x: Vetor) -> float:
    if np.any(x <= 0):
        return float("inf")
    return float(np.sum(x * np.log(x)))


def gradiente(x: Vetor) -> Vetor:
    return 1 + np.log(x)


def hessiana(x: Vetor) -> Vetor:
    return np.diag(1 / x)


def gerar_instancia(n: int = 150, p: int = 40, semente: int = 42) -> tuple[Vetor, Vetor, Vetor]:
    rng = np.random.default_rng(semente)
    A = rng.standard_normal((p, n))
    x0 = 1 - rng.random(n)
    return A, A @ x0, x0


def resolver_dual(A: Vetor, b: Vetor, tolerancia: float) -> tuple[Resultado, Vetor]:
    def recuperar_x(nu: Vetor) -> Vetor:
        with np.errstate(over="ignore"):
            return np.exp(-1 - A.T @ nu)

    def objetivo(nu: Vetor) -> float:
        return float(b @ nu + np.sum(recuperar_x(nu)))

    def gradiente_dual(nu: Vetor) -> Vetor:
        return b - A @ recuperar_x(nu)

    def hessiana_dual(nu: Vetor) -> Vetor:
        return (A * recuperar_x(nu)) @ A.T

    resultado = newton(objetivo, gradiente_dual, hessiana_dual, np.zeros_like(b),
                       tolerancia=tolerancia)
    return resultado, recuperar_x(resultado.pontos[-1])


def desenhar_secao(eixo, pontos: Vetor, f_final: float) -> None:
    """Mostra a seção afim que contém os pontos inicial, primeiro e final."""
    selecionados = pontos[[0, 1, -1]]
    deslocamentos = selecionados - selecionados[-1]
    base, _ = np.linalg.qr(deslocamentos[:2].T)
    coordenadas = deslocamentos @ base
    inferior, superior = coordenadas.min(axis=0), coordenadas.max(axis=0)
    raio = np.max(superior - inferior)
    margem = np.maximum(0.25 * (superior - inferior), 0.12 * raio)
    u, v = np.meshgrid(*[
        np.linspace(a, b, 220) for a, b in zip(inferior - margem, superior + margem)
    ])
    amostras = selecionados[-1, :, None] + base @ np.array([u.ravel(), v.ravel()])
    menor_coordenada = amostras.min(axis=0)
    positivas = menor_coordenada > 0
    secao = np.full(u.size, np.nan)
    x_validos = amostras[:, positivas]
    secao[positivas] = np.sum(x_validos * np.log(x_validos), axis=0)
    niveis = f_final + (entropia_negativa(pontos[0]) - f_final) * np.array(
        [0.025, 0.075, 0.2, 0.4, 0.7, 1.0]
    )
    eixo.contour(u, v, secao.reshape(u.shape), levels=niveis, colors="#8295aa",
                 linestyles="solid")
    if menor_coordenada.min() <= 0:
        cor_limite = "#59636e"
        eixo.contour(u, v, menor_coordenada.reshape(u.shape), levels=[0],
                     colors=cor_limite, linestyles="dashed", linewidths=1.0)
        eixo.plot([], [], color=cor_limite, linestyle="--", linewidth=1.0,
                  label="Limite do domínio")
    for xy, marcador, rotulo, cor in zip(
        coordenadas, ("o", "s", "*"), ("Início", "Primeiro iterado", "Iterado final"),
        ("#0072b2", "#b84c00", "#253243"),
    ):
        eixo.scatter(*xy, marker=marcador, color=cor, s=55, label=rotulo, zorder=3)
    eixo.set(title="Curvas de nível em uma seção factível", xlabel="Coordenada do plano 1",
             ylabel="Coordenada do plano 2")
    eixo.legend(loc="best", fontsize=9)


def salvar_figura(
    resultado: ResultadoFactivel,
    limite_dual: float,
    residuos_primal: Vetor,
    residuos_dual: Vetor,
    beta: float,
    tolerancia: float,
    caminho: Path,
    *,
    com_tentativas: bool,
) -> None:
    fig, ((secao, erro), (residuos, passos)) = plt.subplots(
        2, 2, figsize=(11.5, 8), layout="constrained",
    )
    r = resultado.iterados
    k = np.arange(r.iteracoes + 1)
    azul, laranja = "#0072b2", "#b84c00"
    desenhar_secao(secao, r.pontos, r.valores[-1])

    diferenca = np.abs(r.valores - limite_dual)
    erro.plot(k, diferenca, "o-", color=azul, label=r"$|f(x^{(k)})-g(\nu_{\mathrm{ref}})|$")
    erro.plot(k, resultado.medidas_de_parada, "s--", color=laranja, label=r"$\lambda^2/2$")
    erro.axhline(tolerancia, linestyle=":", color="#6b7280", label="Tolerância de parada")
    erro.set(title="Convergência do custo", xlabel=r"Iteração $k$", ylabel="Diferença de custo")
    erro.legend(fontsize=9)

    residuos.plot(k, residuos_primal, "o-", color=azul, label=r"$\|Ax-b\|_2$")
    residuos.plot(k, residuos_dual, "s--", color=laranja,
                  label=r"$\|\nabla f(x)+A^\top w\|_2$")
    residuos.set(title="Resíduos das condições de otimalidade", xlabel=r"Iteração $k$",
                 ylabel="Norma do resíduo")
    residuos.legend(fontsize=9)

    for eixo, series in (
        (erro, (diferenca, resultado.medidas_de_parada)),
        (residuos, (residuos_primal, residuos_dual)),
    ):
        if all(np.all(serie > 0) for serie in series):
            eixo.set_yscale("log")
        else:
            eixo.set_yscale("symlog", linthresh=1e-14)
            eixo.set_ylim(0, 2 * max(np.max(serie) for serie in series))
        eixo.yaxis.get_major_locator().set_params(numticks=9)
        eixo.xaxis.set_major_locator(MaxNLocator(integer=True))
        eixo.grid(True, alpha=0.24)

    aceitos = [beta ** len(grupo) for grupo in r.tentativas]
    passos.plot(k[:-1], aceitos, "o-", color=azul, label="Passo aceito")
    if com_tentativas:
        for i, grupo in enumerate(r.tentativas):
            for j, tentativa in enumerate(grupo):
                fora_dominio = np.any(tentativa.ponto <= 0)
                rotulo = "Fora do domínio" if fora_dominio else "Rejeitado por Armijo"
                cor = laranja if fora_dominio else "#8465a5"
                passos.scatter(i, beta**j, color=cor, marker="x", label=rotulo)
    simbolos, rotulos = passos.get_legend_handles_labels()
    legenda = dict(zip(rotulos, simbolos))
    passos.legend(legenda.values(), legenda.keys(), fontsize=9)
    passos.set(title="Busca em reta por retrocesso", xlabel=r"Atualização $k\ \to\ k+1$",
               ylabel=r"Passo $t$", ylim=(0, 1.12))
    passos.set_xticks(k[:-1])
    passos.grid(True, alpha=0.24)

    detalhe = " · com tentativas de passo" if com_tentativas else ""
    fig.suptitle(f"Newton com início factível · 150 variáveis e 40 igualdades{detalhe}")
    fig.savefig(caminho, dpi=170)
    plt.close(fig)


def main() -> None:
    A, b, x0 = gerar_instancia()
    alfa, beta, tolerancia = 0.1, 0.7, 1e-14
    resultado = newton_com_igualdades(
        entropia_negativa, gradiente, hessiana, A, b, x0,
        alfa=alfa, beta=beta, tolerancia=tolerancia, registrar_tentativas=True,
    )
    r = resultado.iterados
    dual, x_dual = resolver_dual(A, b, tolerancia)
    if not (r.convergiu and dual.convergiu):
        raise RuntimeError("A solução factível e a solução dual devem convergir para a comparação.")

    x_final = r.pontos[-1]
    nu_dual = dual.pontos[-1]
    limite_dual = -dual.valores[-1]
    primal = np.linalg.norm(r.pontos @ A.T - b, axis=1)
    estacionariedade = np.linalg.norm(
        1 + np.log(r.pontos) + resultado.multiplicadores @ A, axis=1,
    )
    distancia = np.linalg.norm(x_final - x_dual)
    diferenca_nu = np.linalg.norm(resultado.multiplicadores[-1] - nu_dual)
    rejeicoes = [len(grupo) for grupo in r.tentativas]
    if np.max(primal) > 1e-9 or estacionariedade[-1] > 1e-6 or distancia > 1e-6:
        raise RuntimeError("A solução não passou na verificação de factibilidade e otimalidade.")

    print(f"A: {A.shape} | posto: {np.linalg.matrix_rank(A)} | semente: 42")
    print(f"Newton factível: {r.iteracoes} iterações | Newton dual: {dual.iteracoes}")
    print(f"Custo inicial: {r.valores[0]:.12f} | custo final: {r.valores[-1]:.12f}")
    print(f"Custo de x recuperado do dual: {entropia_negativa(x_dual):.12f}")
    print(f"Limite dual: {limite_dual:.12f} | diferença primal-dual: {r.valores[-1] - limite_dual:.3e}")
    print(f"Maior resíduo primal: {np.max(primal):.3e} | resíduo primal final: {primal[-1]:.3e}")
    print(f"Resíduo de estacionariedade final: {estacionariedade[-1]:.3e}")
    print(f"Resíduo primal do dual: {np.linalg.norm(A @ x_dual - b):.3e}")
    print(f"Distância entre soluções: {distancia:.3e} | diferença entre multiplicadores: {diferenca_nu:.3e}")
    print(f"Menor coordenada aceita: {np.min(r.pontos):.3e} | menor coordenada final: {np.min(x_final):.3e}")
    print(f"Número de condição da Hessiana no início e no fim: "
          f"{np.max(x0) / np.min(x0):.3f} / {np.max(x_final) / np.min(x_final):.3f}")
    print(f"Medida de parada: {r.medida_parada:.3e} | rejeições por atualização: {rejeicoes}")

    destino = Path(__file__).resolve().parents[1] / "resultados" / "newton-com-igualdades"
    destino.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        destino / "solucoes.txt",
        np.column_stack((np.arange(1, x0.size + 1), x0, x_final, x_dual)),
        fmt=("%3d", "%.16e", "%.16e", "%.16e"),
        header="i      x_inicial                  x_newton_factivel          x_recuperado_do_dual",
    )
    for com_tentativas in (False, True):
        nome = "convergencia-com-tentativas.png" if com_tentativas else "convergencia.png"
        salvar_figura(
            resultado, limite_dual, primal, estacionariedade, beta, tolerancia,
            destino / nome, com_tentativas=com_tentativas,
        )


if __name__ == "__main__":
    main()
