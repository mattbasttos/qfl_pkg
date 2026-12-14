#!/usr/bin/env python3
"""
cenario_belem.py  —  CENÁRIO: Belém e Região Metropolitana
==========================================================
Topologia da rede quântica na escala metropolitana de Belém/PA, com o hub no
GERCOM/UFPA. Distâncias curtas (≤ 17 km) — escala realista de redes quânticas.

Nós:
  GERCOM/UFPA (Hub) ...... 0,2 km
  PCT Guamá .............. 1,5 km
  Museu Emílio Goeldi .... 3,0 km
  SEMAS .................. 5,0 km
  SEMA (Ananindeua) ..... 17,0 km

Saídas:
  resultados_belem/painel_rede_real.png       (4 gráficos — rede real)
  resultados_belem/painel_rede_uniforme.png   (2 gráficos — rede uniforme)
  resultados_belem/csv/*.csv                  (dados para comparação)

Execução:
  python cenario_belem.py                        # dados sintéticos
  python cenario_belem.py --dados reais          # INMET + INPE (rode preparar_dados_reais.py antes)
  python cenario_belem.py --dados reais --seeds 30 --rodadas 8 --runs-net 150 --amostras-por-no 100 --n-teste 300
"""

import argparse

from qfl_innetwork.config import Config
from qfl_innetwork import cli_dados
from qfl_innetwork.qml import VQCModel
from qfl_innetwork.federated import QuantumStateTransmission, FedAvg
from qfl_innetwork import netsquid_backend as net
from qfl_innetwork import experiments, analysis, export, plots

SEP = "═" * 72

# ── Topologia de Belém e Região Metropolitana (rótulo, local, distância_km) ──
TOPOLOGIA_BELEM = [
    ("GERCOM", "GERCOM/UFPA (Hub)",        0.2),
    ("PCT",    "PCT Guamá",                1.5),
    ("MPEG",   "Museu Emílio Goeldi",      3.0),
    ("SEMAS",  "SEMAS",                    5.0),
    ("SEMA",   "SEMA (Ananindeua)",       17.0),
]


def argumentos():
    ap = argparse.ArgumentParser(description="QFL in-network no cenário de Belém (5 nós).")
    ap.add_argument("--outdir", default=None, help="pasta de saída (padrão: resultados_belem)")
    ap.add_argument("--seeds", type=int, default=None, help="sobrescreve N_SEEDS")
    ap.add_argument("--rodadas", type=int, default=None, help="sobrescreve RODADAS")
    ap.add_argument("--runs-net", type=int, default=None, help="sobrescreve N_RUNS_NET")
    ap.add_argument("--amostras-por-no", type=int, default=None, help="sobrescreve N_LOCAL")
    ap.add_argument("--n-teste", type=int, default=None, help="sobrescreve N_TESTE")
    cli_dados.adicionar_args(ap)
    return ap.parse_args()


def main():
    a = argumentos()
    print(SEP); print("  CENÁRIO BELÉM — QFL in-network (NetSquid + PennyLane)"); print(SEP)

    fonte = cli_dados.criar_fonte(a)          # sintética (padrão) ou INMET + INPE
    outdir = a.outdir or ("resultados_belem" if a.dados == "sintetico" else "resultados_belem_reais")
    cfg = Config(TOPOLOGIA=TOPOLOGIA_BELEM, OUTDIR=outdir, CENARIO="belem_5nos")
    for campo, valor in (("N_SEEDS", a.seeds), ("RODADAS", a.rodadas), ("N_RUNS_NET", a.runs_net),
                         ("N_LOCAL", a.amostras_por_no), ("N_TESTE", a.n_teste)):
        if valor:
            setattr(cfg, campo, valor)
    cli_dados.ajustar_config(cfg, fonte)
    mapa = cli_dados.salvar_mapeamento(fonte, [t[0] for t in TOPOLOGIA_BELEM], outdir)
    if mapa:
        print(f"  Nó ↔ estação do INMET também em: {mapa}")

    # Componentes plugáveis
    model       = VQCModel(cfg.N_QUBITS, cfg.N_LAYERS)
    aggregator  = FedAvg()
    transmissao = QuantumStateTransmission()
    cfg.MODELO, cfg.AGREGADOR = type(model).__name__, aggregator.nome

    # PASSO 1 — mede a rede quântica real (NetSquid)
    print("\n[1] Medindo a rede quântica de Belém (NetSquid)...")
    rede = net.levantar_rede(cfg)
    print("    legenda dos gráficos (eles mostram só \"Nó k\"):")
    print("    " + analysis.legenda_nos(rede, fonte).replace("\n", "\n    "))

    # PASSO 2 — experimentos (rede real + varreduras uniformes)
    print("\n[2] Rodando experimentos...")
    d = experiments.coletar(cfg, model, aggregator, transmissao, rede, fonte=fonte)

    # PASSO 3 — teste estatístico
    teste = analysis.teste_estatistico(d)
    print(f"\n[3] Δ(ideal−quântico)={teste['delta']:+.4f}  t={teste['t']:+.3f}  n={teste['n']}")
    print(f"    central={teste['acc_cent']:.4f}  ideal={teste['acc_ideal']:.4f}  quant={teste['acc_quant']:.4f}")

    # PASSO 4 — CSV
    pasta = export.exportar_csv(d, cfg, teste)
    print(f"\n[4] CSVs em: {pasta}/")

    # PASSO 5 — os dois painéis
    plots.gerar_paineis(d, cfg.OUTDIR)
    plots.gerar_avaliacao_por_no(d, cfg.OUTDIR)
    resumo_met = analysis.resumo_metricas(d)
    if resumo_met is not None:
        print("    métricas no teste (média entre seeds):")
        print("    " + resumo_met.round(3).to_string().replace("\n", "\n    "))
    por_no = analysis.tabela_por_no(d)
    if por_no:
        print("    modelo global no teste de cada nó (média entre seeds):")
        print("    " + por_no.replace("\n", "\n    "))
    print(f"[5] Painéis em: {cfg.OUTDIR}/")
    print("      • painel_rede_real.png      (A convergência, B acurácia, C erro/nó, F scatter)")
    print("      • painel_rede_uniforme.png  (D robustez, E heatmap)")
    print("      • avaliacao_por_no.png      (modelo global no teste de cada nó)")
    print("\n" + SEP + "\n")


if __name__ == "__main__":
    main()
