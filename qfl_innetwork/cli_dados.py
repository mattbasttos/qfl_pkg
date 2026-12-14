"""
qfl_innetwork.cli_dados  —  opções de linha de comando para escolher os dados
=============================================================================
Usado por cenario_belem.py e cenario_metrobel.py:

  --dados sintetico            dados sintéticos (padrão, como antes)
  --dados reais                base real INMET + INPE (rode preparar_dados_reais.py antes)
  --base caminho.csv           base diária real (padrão: dados/reais/base_diaria.csv)
  --ano-teste 2025             ano separado para teste (padrão: o último da base)
  --features tmax ur_min ...   entradas do modelo (nº de features = nº de qubits)
  --sem-balancear              não balanceia as classes nas amostras
  --associacao auto|regional|proxima   como cada nó da topologia recebe uma estação
"""

import os

import pandas as pd

from . import data as data_mod

BASE_PADRAO = os.path.join("dados", "reais", "base_diaria.csv")


def adicionar_args(ap):
    from .dados_reais import FEATURES_PADRAO, FAIXAS
    g = ap.add_argument_group("dados")
    g.add_argument("--dados", choices=("sintetico", "reais"), default="sintetico",
                   help="fonte dos dados (padrão: sintetico)")
    g.add_argument("--base", default=BASE_PADRAO, help="base diária real (CSV)")
    g.add_argument("--ano-teste", type=int, default=None,
                   help="ano usado como teste (padrão: o último da base)")
    g.add_argument("--features", nargs="+", default=list(FEATURES_PADRAO), choices=list(FAIXAS),
                   help="entradas do modelo com --dados reais (padrão: tmax ur_min dias_sem_chuva vento)")
    g.add_argument("--sem-balancear", action="store_true",
                   help="não balanceia focos/sem focos nas amostras")
    g.add_argument("--associacao", choices=("auto", "regional", "proxima"), default="auto",
                   help="como ligar nós a estações do INMET: regional (i-ésima mais próxima do "
                        "hub), proxima (a mais perto de cada nó) ou auto (padrão: regional se "
                        "a rede cabe num raio de 50 km, senão proxima)")
    g.add_argument("--min-por-classe", type=int, default=15,
                   help="mínimo de dias com e sem foco no treino para a estação entrar (padrão: 15)")


def criar_fonte(a):
    if a.dados == "sintetico":
        return data_mod.FonteSintetica()
    from .dados_reais import FonteReal
    if not os.path.exists(a.base):
        raise SystemExit(f"Base real não encontrada em '{a.base}'. "
                         "Rode antes: python preparar_dados_reais.py")
    f = FonteReal(a.base, features=a.features, ano_teste=a.ano_teste,
                  balancear=not a.sem_balancear, min_por_classe=a.min_por_classe)
    print(f"  Dados reais: {len(f.ordem)} estações elegíveis, teste = {f.ano_teste}, "
          f"entradas = {', '.join(f.features)}")
    return f


def ajustar_config(cfg, fonte):
    """Nº de qubits = nº de entradas; rótulo dos dados no nome do cenário."""
    cfg.N_QUBITS = len(fonte.features)
    if fonte.nome == "reais" and cfg.CENARIO and not cfg.CENARIO.endswith("_reais"):
        cfg.CENARIO += "_reais"


def salvar_mapeamento(fonte, rotulos_nos, outdir):
    """Grava qual estação do INMET cada nó da rede representa (só para dados reais)."""
    if fonte.nome != "reais":
        return None
    os.makedirs(outdir, exist_ok=True)
    caminho = os.path.join(outdir, "mapeamento_nos_estacoes.csv")
    fonte.mapeamento(rotulos_nos).to_csv(caminho, index=False)
    return caminho


def associar(fonte, topo, modo):
    """Liga cada nó da topologia a uma estação (só dados reais) e informa o resultado."""
    if fonte.nome != "reais":
        return None
    escolhido = fonte.associar(topo, modo)
    print(f"  Associação nó ↔ estação: {escolhido}"
          + (" (automática)" if modo == "auto" else "")
          + f" — rede com nós até {fonte.espalhamento_km:.1f} km do hub (linha reta)")
    repetidas = len(fonte.mapa) - len(set(fonte.mapa))
    if repetidas:
        print(f"  Aviso: {repetidas} nós compartilham estação com outro nó "
              "(as amostras diferem, mas a distribuição é a mesma).")
    return escolhido
