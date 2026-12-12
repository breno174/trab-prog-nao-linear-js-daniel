"""Compara normas quadráticas nos problemas da Parte 1."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from metodos._descida import Resultado, Vetor
from metodos.descida_mais_ingreme import descida_mais_ingreme

from .graficos import ESTILOS, _desenhar_contornos, desenhar_rejeicoes, plt, salvar_graficos
from .problemas import Experimento, exemplos_exponenciais, exemplos_quadraticos


@dataclass
class Variacao:
    nome: str
    resultado: Resultado
    raiz_p: Vetor
    condicao_no_otimo: float


def salvar_comparacao(
    experimento: Experimento, variacoes: list[Variacao], destino: Path, *, com_tentativas: bool
) -> None:
    fig = plt.figure(figsize=(13, 8.3), layout="constrained")
    grade = fig.add_gridspec(2, 2 * len(variacoes))
    eixo_plano = fig.add_subplot(grade[1, :len(variacoes)])
    eixo_erro = fig.add_subplot(grade[1, len(variacoes):])
    resultados = [(v.nome, v.resultado) for v in variacoes]
    f_otimo = experimento.objetivo(experimento.otimo)
    _desenhar_contornos(eixo_plano, experimento, resultados)

    ha_rejeicoes = False
    for i, (variacao, (cor, marcador)) in enumerate(zip(variacoes, ESTILOS)):
        resultado = variacao.resultado
        eixo_transformado = fig.add_subplot(grade[0, 2 * i:2 * i + 2])
        _desenhar_contornos(
            eixo_transformado, experimento, [(variacao.nome, resultado)],
            transformacao=variacao.raiz_p,
        )
        pontos_barra = resultado.pontos @ variacao.raiz_p.T
        eixo_transformado.plot(
            *pontos_barra.T, color=cor, marker=marcador, markersize=2.5,
            markevery=max(1, resultado.iteracoes // 15),
        )
        eixo_transformado.scatter(
            *(variacao.raiz_p @ experimento.x0), color="#253243", s=24, zorder=4,
        )
        eixo_transformado.scatter(
            *(variacao.raiz_p @ experimento.otimo), color="#253243", marker="*", s=65, zorder=4,
        )
        eixo_transformado.set(
            title=variacao.nome + "\n"
            + rf"$\kappa_2(\bar H(\bar x^\star))={variacao.condicao_no_otimo:.4g}$",
            xlabel=r"$\bar x_1$", ylabel=r"$\bar x_2$",
        )

        if com_tentativas and any(resultado.tentativas):
            ha_rejeicoes = True
            desenhar_rejeicoes(eixo_plano, eixo_erro, resultado, f_otimo, cor)
        eixo_plano.plot(
            *resultado.pontos.T, color=cor, marker=marcador, markersize=3,
            markevery=max(1, resultado.iteracoes // 15), label=variacao.nome,
        )
        eixo_erro.plot(
            np.arange(len(resultado.valores)), resultado.valores - f_otimo,
            color=cor, marker=marcador, markersize=3,
            markevery=max(1, resultado.iteracoes // 15), zorder=3,
        )

    eixo_plano.scatter(*experimento.x0, color="#253243", s=28, zorder=4, label="Início")
    eixo_plano.scatter(*experimento.otimo, color="#253243", marker="*", s=70, zorder=4, label="Ótimo")
    if ha_rejeicoes:
        eixo_plano.scatter([], [], color="#6b7280", marker="x", label="Tentativa rejeitada")
    titulo_plano = "Trajetórias e tentativas nas coordenadas originais" if ha_rejeicoes else (
        "Trajetórias nas coordenadas originais"
    )
    eixo_plano.set(title=titulo_plano, xlabel=r"$x_1$", ylabel=r"$x_2$")
    if any(np.any(resultado.valores <= f_otimo) for _, resultado in resultados):
        eixo_erro.set_yscale("symlog", linthresh=1e-13)
    else:
        eixo_erro.set_yscale("log")
    eixo_erro.yaxis.get_major_locator().set_params(numticks=10)
    eixo_erro.set(
        title="Efeito de P na convergência",
        xlabel="Iteração (tentativas entre inteiros)" if ha_rejeicoes else r"Iteração $k$",
        ylabel=r"$f(x)-f(x^\star)$",
    )
    eixo_erro.grid(True, alpha=0.24)
    simbolos, legendas = eixo_plano.get_legend_handles_labels()
    fig.legend(simbolos, legendas, loc="outside lower center", ncols=3, frameon=False)
    detalhe = " · com tentativas" if com_tentativas else ""
    fig.suptitle(
        f"Descida mais íngreme · {experimento.titulo}{detalhe}\n"
        + r"Curvas de nível em $\bar x=P^{1/2}x$ para cada matriz $P$"
    )
    sufixo = "-com-tentativas" if com_tentativas else ""
    fig.savefig(destino / f"{experimento.arquivo}{sufixo}.png", dpi=170)
    plt.close(fig)


def comparar_matrizes(
    experimento: Experimento,
    matrizes: tuple[tuple[str, Vetor], ...],
    destino: Path | None = None,
) -> list[Variacao]:
    H_inicial = experimento.hessiana(experimento.x0)
    H_otimo = experimento.hessiana(experimento.otimo)
    f_otimo = experimento.objetivo(experimento.otimo)
    print(f"{experimento.titulo} | cond(H) início/ótimo: "
          f"{np.linalg.cond(H_inicial):.3f} / {np.linalg.cond(H_otimo):.3f}")

    variacoes = []
    for nome, P in matrizes:
        resultado = descida_mais_ingreme(
            experimento.objetivo, experimento.gradiente, experimento.x0, P,
            registrar_tentativas=True,
        )
        if not resultado.convergiu:
            raise RuntimeError(f"{experimento.titulo}: {nome} atingiu o limite de iterações.")
        autovalores, autovetores = np.linalg.eigh(P)
        raiz_p = (autovetores * np.sqrt(autovalores)) @ autovetores.T
        raiz_inversa = (autovetores / np.sqrt(autovalores)) @ autovetores.T
        cond_inicial = np.linalg.cond(raiz_inversa @ H_inicial @ raiz_inversa)
        cond_otimo = np.linalg.cond(raiz_inversa @ H_otimo @ raiz_inversa)
        variacoes.append(Variacao(nome, resultado, raiz_p, cond_otimo))
        erro = resultado.valores[-1] - f_otimo
        print(
            f"  {nome:<12} {resultado.iteracoes:3d} iterações | erro {erro:.3e}"
            f" | cond(P) {np.linalg.cond(P):.3f}"
            f" | cond(H transformada) início/ótimo: {cond_inicial:.3f} / {cond_otimo:.3f}"
        )

    if destino is not None:
        for com_tentativas in (False, True):
            salvar_comparacao(experimento, variacoes, destino, com_tentativas=com_tentativas)
    return variacoes


def main(*, matrizes_adicionais: bool = False, graficos_adicionais: bool = False) -> None:
    matrizes_livro = (
        ("P1 (2, 8)", np.diag([2.0, 8.0])),
        ("P2 (8, 2)", np.diag([8.0, 2.0])),
    )
    destino = Path(__file__).resolve().parents[1] / "resultados" / "descida-mais-ingreme"
    if matrizes_adicionais or graficos_adicionais:
        matrizes = (
            *matrizes_livro,
            ("P3 (2, 10)", np.diag([2.0, 10.0])),
            ("P4 não diagonal", np.array([[5.0, 3.0], [3.0, 5.0]])),
        )
        destino_adicional = destino / "matrizes-adicionais"
        if graficos_adicionais:
            destino_adicional.mkdir(parents=True, exist_ok=True)
        for experimento in exemplos_exponenciais():
            variacoes = comparar_matrizes(experimento, matrizes)
            if graficos_adicionais:
                resultados = [
                    (f"{v.nome} · {v.resultado.iteracoes} iterações", v.resultado)
                    for v in variacoes
                ]
                plotado = replace(experimento, titulo=f"Descida mais íngreme · {experimento.titulo}")
                salvar_graficos(plotado, resultados, destino_adicional, legenda_externa=True)
        return

    destino.mkdir(parents=True, exist_ok=True)
    for experimento in exemplos_quadraticos():
        matrizes = (
            ("Identidade (P = I)", np.eye(2)),
            ("Hessiana (P = H)", experimento.hessiana(experimento.x0)),
            ("P diagonal (4 em x1, 1 em x2)", np.diag([4.0, 1.0])),
        )
        comparar_matrizes(experimento, matrizes, destino)

    for experimento in exemplos_exponenciais():
        matrizes = (
            *matrizes_livro,
            ("H no ótimo", experimento.hessiana(experimento.otimo)),
        )
        comparar_matrizes(experimento, matrizes, destino)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrizes-adicionais", action="store_true",
        help="compara quatro matrizes nos dois inícios do exemplo exponencial",
    )
    parser.add_argument(
        "--graficos-adicionais", action="store_true",
        help="executa a comparação das quatro matrizes e salva as duas figuras",
    )
    args = parser.parse_args()
    main(matrizes_adicionais=args.matrizes_adicionais, graficos_adicionais=args.graficos_adicionais)
