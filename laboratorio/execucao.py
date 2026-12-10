"""Executa experimentos do trabalho com os parâmetros da interface."""

import math

import numpy as np

from experimentos.newton_com_igualdades import (
    entropia_negativa, gerar_instancia, gradiente, hessiana, resolver_dual,
)
from experimentos.problemas import exponencial, quadratica
from metodos._descida import Resultado
from metodos.descida_mais_ingreme import descida_mais_ingreme
from metodos.gradiente_descendente import gradiente_descendente
from metodos.newton import newton
from metodos.newton_com_igualdades import newton_com_igualdades

from . import graficos


METODOS = {
    "gradiente_exata": "Gradiente · busca exata",
    "gradiente_retrocesso": "Gradiente · retrocesso",
    "ingreme": "Descida mais íngreme",
    "newton": "Newton",
    "newton_factivel": "Newton com início factível",
}


def numero(dados: dict, chave: str, rotulo: str, padrao: float) -> float:
    try:
        valor = float(dados.get(chave, padrao))
    except (TypeError, ValueError, OverflowError) as erro:
        raise ValueError(f"Informe um valor numérico para {rotulo}.") from erro
    if not math.isfinite(valor):
        raise ValueError(f"{rotulo} deve ser finito.")
    return valor


def inteiro(dados: dict, chave: str, rotulo: str, padrao: int, minimo: int, maximo: int) -> int:
    valor = numero(dados, chave, rotulo, padrao)
    if not (valor.is_integer() and minimo <= valor <= maximo):
        raise ValueError(f"{rotulo} deve ser um inteiro de {minimo} a {maximo}.")
    return int(valor)


def opcoes(dados: dict, metodo: str) -> dict:
    factivel = metodo == "newton_factivel"
    tolerancia = 1e-14 if factivel else (5e-9 if metodo == "newton" else 1e-6)
    return {
        "alfa": numero(dados, "alfa", "α", 0.1),
        "beta": numero(dados, "beta", "β", 0.7),
        "passo_inicial": numero(dados, "passo", "passo inicial", 1.0),
        "tolerancia": numero(dados, "tolerancia", "tolerância", tolerancia),
        "max_iteracoes": inteiro(
            dados, "limite", "Limite de iterações", 100 if factivel else 3000, 1, 3000,
        ),
        "registrar_tentativas": True,
    }


def montar_resposta(
    resultado: Resultado,
    referencia: float,
    *,
    titulo: str,
    metodo: str,
    identificador: list,
    rotulo_referencia: str,
    detalhes: list,
    graficos_resultado: list,
    parametros: dict,
) -> dict:
    tabela = [[0, float(resultado.valores[0]), None, None]]
    tabela.extend(
        [k, float(valor), passo, len(grupo)]
        for k, (valor, passo, grupo) in enumerate(
            zip(resultado.valores[1:], resultado.passos_aceitos, resultado.tentativas, strict=True), 1,
        )
    )
    return {
        "titulo": titulo,
        "metodo": METODOS[metodo],
        "problema": identificador,
        "convergiu": resultado.convergiu,
        "resumo": {
            "Iterações": resultado.iteracoes,
            "Custo final": float(resultado.valores[-1]),
            "Diferença até a referência": abs(float(resultado.valores[-1]) - referencia),
            "Tentativas intermediárias": sum(map(len, resultado.tentativas)),
        },
        "detalhes": [
            ["Custo inicial", float(resultado.valores[0])],
            [rotulo_referencia, referencia],
            *detalhes,
        ],
        "graficos": graficos_resultado,
        "iterados": tabela,
        "parametros": parametros,
    }


def executar_sem_restricoes(dados: dict, problema: str, metodo: str, tentativas: bool) -> dict:
    x0 = (
        numero(dados, "x1", "x₁ inicial", 10 if problema == "quadratica" else -1),
        numero(dados, "x2", "x₂ inicial", 1),
    )
    if problema == "quadratica":
        gama = numero(dados, "gama", "γ", 10)
        if gama <= 0:
            raise ValueError("γ deve ser maior que zero.")
        exp = quadratica(gama, "")
        parametro = gama
    else:
        escala = numero(dados, "escala", "coeficiente a", 3)
        if escala <= 0:
            raise ValueError("O coeficiente a deve ser maior que zero.")
        exp = exponencial(x0, "", escala_x2=escala)
        parametro = escala
    inicial = np.array(x0)
    argumentos = opcoes(dados, metodo)
    parametros = {"Ponto inicial": list(x0), "Tolerância": argumentos["tolerancia"]}
    if metodo != "gradiente_exata":
        parametros["α, β, passo inicial"] = [
            argumentos["alfa"], argumentos["beta"], argumentos["passo_inicial"],
        ]
    detalhes_p = []
    if metodo == "ingreme":
        diagonal_1 = numero(dados, "p11", "P₁₁", 2)
        cruzado = numero(dados, "p12", "P₁₂", 0)
        diagonal_2 = numero(dados, "p22", "P₂₂", 8)
        P = np.array([[diagonal_1, cruzado], [cruzado, diagonal_2]])
        parametros["Matriz P"] = P.tolist()
        resultado = descida_mais_ingreme(exp.objetivo, exp.gradiente, inicial, P, **argumentos)
        autovalores, base = np.linalg.eigh(P)
        inv_raiz = (base / np.sqrt(autovalores)) @ base.T
        detalhes_p = [
            ["κ₂ de P", float(np.linalg.cond(P))],
            ["κ₂ da Hessiana transformada no ótimo",
             float(np.linalg.cond(inv_raiz @ exp.hessiana(exp.otimo) @ inv_raiz))],
        ]
    elif metodo == "newton":
        resultado = newton(exp.objetivo, exp.gradiente, exp.hessiana, inicial, **argumentos)
    else:
        busca = "exata" if metodo == "gradiente_exata" else "retrocesso"
        resultado = gradiente_descendente(exp.objetivo, exp.gradiente, inicial,
                                         busca=busca, passo_exato=exp.passo_exato, **argumentos)

    f_otimo = float(exp.objetivo(exp.otimo))
    criterio = "λ²/2 no iterado final" if metodo == "newton" else "Norma do gradiente final"
    return montar_resposta(
        resultado, f_otimo,
        titulo=exp.titulo + (f" · a = {parametro:g}" if problema == "exponencial" else ""),
        metodo=metodo, identificador=[problema, parametro],
        rotulo_referencia="Custo ótimo analítico",
        detalhes=[
            ["Ponto final", resultado.pontos[-1].tolist()],
            [criterio, resultado.medida_parada],
            ["κ₂ da Hessiana inicial", float(np.linalg.cond(exp.hessiana(inicial)))],
            ["κ₂ da Hessiana final", float(np.linalg.cond(exp.hessiana(resultado.pontos[-1])))],
            *detalhes_p,
        ],
        graficos_resultado=[
            ["Convergência", graficos.convergencia(resultado, f_otimo, tentativas)],
            ["Trajetória nas curvas de nível",
             graficos.trajetoria(resultado, exp.objetivo, exp.otimo, f_otimo, tentativas)],
        ],
        parametros=parametros,
    )


def executar_entropia(dados: dict, problema: str, tentativas: bool) -> dict:
    exemplo = problema == "exemplo"
    if exemplo:
        inicio = numero(dados, "x1_exemplo", "x₁ inicial", 0.2)
        if not 0 < inicio < 1:
            raise ValueError("Para x₁ + x₂ = 1, escolha x₁ inicial entre 0 e 1, sem incluir os extremos.")
        A, b, x0 = np.array([[1.0, 1.0]]), np.array([1.0]), np.array([inicio, 1 - inicio])
        identificador = [problema]
        titulo = "Entropia · duas variáveis"
    else:
        n = inteiro(dados, "n", "n", 150, 2, 300)
        p = inteiro(dados, "p", "p", 40, 1, n - 1)
        semente = inteiro(dados, "semente", "Semente", 42, 0, 2**32 - 1)
        A, b, x0 = gerar_instancia(n, p, semente)
        identificador = [problema, n, p, semente]
        titulo = f"Entropia · {n} variáveis e {p} igualdades"
    argumentos = opcoes(dados, "newton_factivel")
    resultado = newton_com_igualdades(entropia_negativa, gradiente, hessiana, A, b, x0, **argumentos)
    r = resultado.iterados
    primal = np.linalg.norm(r.pontos @ A.T - b, axis=1)
    estacionariedade = np.linalg.norm(
        1 + np.log(r.pontos) + resultado.multiplicadores @ A, axis=1,
    )
    detalhes = [
        ["Resíduo final ‖Ax − b‖₂", float(primal[-1])],
        ["Resíduo de estacionariedade", float(estacionariedade[-1])],
        ["Menor coordenada final", float(r.pontos[-1].min())],
        ["λ²/2 no iterado final", r.medida_parada],
        ["Posto de A", int(np.linalg.matrix_rank(A))],
    ]
    parametros = {
        "Tolerância": argumentos["tolerancia"],
        "α, β, passo inicial": [argumentos["alfa"], argumentos["beta"], argumentos["passo_inicial"]],
    }
    if exemplo:
        parametros["Ponto inicial"] = x0.tolist()
        otimo = np.array([0.5, 0.5])
        f_referencia = entropia_negativa(otimo)
        rotulo = "Custo ótimo analítico"
        detalhes.append(["Ponto final", r.pontos[-1].tolist()])

        def entropia_grade(x):
            valores = np.full(x.shape[1], np.nan)
            positivos = np.all(x > 0, axis=0)
            pontos = x[:, positivos]
            valores[positivos] = np.sum(pontos * np.log(pontos), axis=0)
            return valores

        segundo_painel = ["Trajetória sobre a igualdade", graficos.trajetoria(
            r, entropia_grade, otimo, f_referencia, tentativas, reta_factivel=True,
        )]
    else:
        parametros["Semente"] = semente
        dual, _ = resolver_dual(A, b, 1e-14)
        f_referencia = -float(dual.valores[-1])
        rotulo = "Limite dual de referência"
        segundo_painel = ["Factibilidade e estacionariedade",
                          graficos.residuos_factibilidade(primal, estacionariedade)]
    paineis = [["Convergência", graficos.convergencia(r, f_referencia, tentativas)], segundo_painel]
    if tentativas:
        paineis.append(["Tentativas do retrocesso", graficos.retrocesso_factivel(
            r, argumentos["passo_inicial"], argumentos["beta"],
        )])
    return montar_resposta(
        r, f_referencia, titulo=titulo, metodo="newton_factivel", identificador=identificador,
        rotulo_referencia=rotulo, detalhes=detalhes,
        graficos_resultado=paineis, parametros=parametros,
    )


def executar(dados: dict) -> dict:
    problema = dados.get("problema", "entropia")
    tentativas = dados.get("tentativas") is True
    with np.errstate(over="ignore", invalid="ignore"):
        if problema in ("entropia", "exemplo"):
            return executar_entropia(dados, problema, tentativas)
        if problema not in ("quadratica", "exponencial"):
            raise ValueError("Selecione um problema do laboratório.")
        metodo = dados.get("metodo", "gradiente_retrocesso")
        if metodo not in ("gradiente_exata", "gradiente_retrocesso", "ingreme", "newton"):
            raise ValueError("Selecione um método para o problema sem restrições.")
        return executar_sem_restricoes(dados, problema, metodo, tentativas)
