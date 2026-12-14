#!/usr/bin/env python3
"""
cenario_rede.py  —  QFL IN-NETWORK SOBRE A TOPOLOGIA DE QUALQUER REDE
====================================================================
A rede entra só como TOPOLOGIA: quais nós existem e quanta fibra separa cada
nó do hub. O NetSquid transforma essas distâncias na fidelidade de cada enlace
quântico; o aprendizado federado roda em cima dessa rede, com dados sintéticos
ou com dados ambientais REAIS (INMET + INPE).

Topologia (--topologia):
  • KMZ/KML de projeto de fibra (ex.: MetroBel/RNP em Belém, ou outra rede):
      sites = pontos; cabos = linhas; distância = caminho mais curto pelos cabos.
  • CSV de nós (nome, lat, lon[, rotulo, categoria, hub, dist_km]) e, opcional,
    CSV de enlaces (--enlaces: origem, destino[, km]).
  Padrão: dados/Backbone_MetroBelem_1.kmz com hub "POP/PA - BackBone".

Dados (--dados reais): cada nó recebe os dados de uma estação do INMET,
rotulados com focos do INPE (ver preparar_dados_reais.py). A associação
nó ↔ estação (--associacao):
  regional  nó i ↔ i-ésima estação mais próxima do hub (rede metropolitana:
            cada nó agrega um campo de sensores regional; dados não-IID)
  proxima   cada nó ↔ estação mais próxima dele (rede estadual/nacional)
  auto      regional se todos os nós estão a até 50 km do hub; senão, proxima

Exemplos:
  python cenario_rede.py --so-topologia                          # MetroBel
  python cenario_rede.py --dados reais --n-nos 10 30 50          # MetroBel, escala
  python cenario_rede.py --topologia outra_rede.kmz --hub "PoP-CE" --nome fortaleza
  python cenario_rede.py --topologia dados/topologias/exemplo_para_nos.csv \\
      --enlaces dados/topologias/exemplo_para_enlaces.csv --nome para --dados reais
"""

import argparse
import os
import time

import pandas as pd

from qfl_innetwork.config import Config
from qfl_innetwork.qml import VQCModel
from qfl_innetwork.federated import QuantumStateTransmission, FedAvg
from qfl_innetwork.topologia_kmz import carregar_topologia, FATOR_ROTA_PADRAO
from qfl_innetwork import cli_dados
from qfl_innetwork import netsquid_backend as net
from qfl_innetwork import experiments, analysis, export, plots

SEP = "═" * 78
_AQUI = os.path.dirname(os.path.abspath(__file__))
TOPOLOGIA_PADRAO = os.path.join(_AQUI, "dados", "Backbone_MetroBelem_1.kmz")
HUB_PADRAO = "POP/PA - BackBone"


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description="QFL in-network sobre a topologia de uma rede.")
    g = ap.add_argument_group("topologia")
    g.add_argument("--topologia", "--kmz", dest="topologia", default=TOPOLOGIA_PADRAO,
                   help="KMZ/KML do projeto de fibra ou CSV de nós (padrão: MetroBel)")
    g.add_argument("--hub", default=None,
                   help="nome (ou início do nome) do nó hub (padrão MetroBel: 'POP/PA - BackBone')")
    g.add_argument("--enlaces", default=None, help="CSV de enlaces (só com topologia em CSV)")
    g.add_argument("--fator-rota", type=float, default=FATOR_ROTA_PADRAO,
                   help=f"fibra/linha reta quando a distância não é conhecida (padrão {FATOR_ROTA_PADRAO})")
    g.add_argument("--nome", default=None,
                   help="nome curto da rede, usado nas pastas e CSVs (padrão: nome do arquivo)")
    g.add_argument("--excluir", nargs="*", default=["Licitação"],
                   help="cabos cuja pasta/grupo contenha estes textos ficam fora (padrão: Licitação)")
    g.add_argument("--incluir-licitacao", action="store_true",
                   help="atalho para --excluir sem nada (inclui as rotas de licitação)")
    g.add_argument("--padrao-site", default=None,
                   help="expressão regular que identifica os sites no KMZ (estilo, nome ou pasta)")
    g.add_argument("--tolerancia-m", type=float, default=300.0,
                   help="vão máximo entre cabo de acesso e backbone no KMZ (m)")
    g.add_argument("--categorias", nargs="+", default=None,
                   help="restringe os nós a estas categorias (padrão: todas)")
    g.add_argument("--max-km", type=float, default=None,
                   help="só nós até esta distância de fibra (padrão: todos)")
    g.add_argument("--n-nos", type=int, nargs="+", default=None, metavar="N",
                   help="roda com os N nós mais próximos do hub; vários valores = "
                        "estudo de escala (ex.: --n-nos 10 30 50)")

    e = ap.add_argument_group("experimento")
    e.add_argument("--outdir", default=None,
                   help="pasta de saída (padrão: resultados_<nome> ou resultados_<nome>_reais)")
    e.add_argument("--perda-emenda-db", type=float, default=0.0,
                   help="perda por emenda no caminho, em dB (0 = desligado)")
    e.add_argument("--amostras-totais", type=int, default=None,
                   help="fixa o total de amostras de treino e divide entre os nós")
    e.add_argument("--seeds", type=int, default=None, help="sobrescreve N_SEEDS")
    e.add_argument("--rodadas", type=int, default=None, help="sobrescreve RODADAS")
    e.add_argument("--runs-net", type=int, default=None,
                   help="sobrescreve N_RUNS_NET (repetições Monte Carlo por enlace no NetSquid)")
    e.add_argument("--amostras-por-no", type=int, default=None,
                   help="sobrescreve N_LOCAL (ignorado se --amostras-totais for usado)")
    e.add_argument("--n-teste", type=int, default=None,
                   help="sobrescreve N_TESTE (amostras do conjunto de teste global)")
    e.add_argument("--so-topologia", action="store_true",
                   help="só calcula distâncias e mapa (não roda NetSquid nem QFL)")
    cli_dados.adicionar_args(ap)
    a = ap.parse_args(argv)

    padrao = os.path.abspath(a.topologia) == os.path.abspath(TOPOLOGIA_PADRAO)
    if a.hub is None and padrao:
        a.hub = HUB_PADRAO
    if a.nome is None:
        a.nome = "metrobel" if padrao else os.path.splitext(os.path.basename(a.topologia))[0]
    if a.incluir_licitacao:
        a.excluir = []
    if a.outdir is None:
        a.outdir = f"resultados_{a.nome}" + ("_reais" if a.dados == "reais" else "")
    return a


def salvar_topologia(topo, outdir, nome):
    """Tabela de distâncias + mapa colorido pela distância de fibra."""
    os.makedirs(outdir, exist_ok=True)
    tab = pd.DataFrame(topo.tabela())
    for c in ("no_num", "n_emendas", "n_pontes"):
        if c in tab:
            tab[c] = tab[c].astype("Int64")
    tab.to_csv(os.path.join(outdir, f"topologia_{nome}.csv"), index=False)
    plots.gerar_mapa_topologia(topo, None, outdir)
    os.replace(os.path.join(outdir, "mapa_topologia.png"),
               os.path.join(outdir, "mapa_distancias.png"))


def rodar(topo, a, outdir, cenario, fonte):
    """Pipeline completo (NetSquid → QFL → avaliação → CSV → gráficos) para uma topologia."""
    n = len(topo.nos)
    salvar_topologia(topo, outdir, a.nome)

    cfg = Config(TOPOLOGIA=topo.para_config(), OUTDIR=outdir, CENARIO=cenario,
                 PERDA_EMENDA_DB=a.perda_emenda_db)
    for campo, valor in (("N_SEEDS", a.seeds), ("RODADAS", a.rodadas),
                         ("N_RUNS_NET", a.runs_net), ("N_LOCAL", a.amostras_por_no),
                         ("N_TESTE", a.n_teste)):
        if valor:
            setattr(cfg, campo, valor)
    if a.amostras_totais:
        cfg.N_LOCAL = max(10, a.amostras_totais // n)
    cli_dados.ajustar_config(cfg, fonte)          # nº de qubits = nº de entradas
    mapa = cli_dados.salvar_mapeamento(fonte, [x.rotulo for x in topo.nos], outdir)

    model, aggregator = VQCModel(cfg.N_QUBITS, cfg.N_LAYERS), FedAvg()
    transmissao = QuantumStateTransmission()
    cfg.MODELO, cfg.AGREGADOR = type(model).__name__, aggregator.nome

    print(f"\n{SEP}\n  {cenario}: {n} nós (até {topo.nos[-1].dist_km:.2f} km de fibra), "
          f"{cfg.N_LOCAL} amostras/nó, {cfg.N_SEEDS} seeds × {cfg.RODADAS} rodadas, "
          f"dados {fonte.nome}\n{SEP}")
    if mapa:
        print(f"    nó ↔ estação do INMET também em: {mapa}")

    # PASSO 1 — rede quântica (NetSquid)
    print(f"[1] Medindo {n} enlaces no NetSquid ({cfg.N_RUNS_NET} runs cada)...")
    t0 = time.time()
    rede = net.levantar_rede(cfg)
    info = {x.rotulo: x for x in topo.nos}
    for r in rede:                                  # metadados da fibra no CSV
        x = info[r["no"]]
        r.update(categoria=x.categoria, lat_geo=x.lat, lon_geo=x.lon,
                 dist_reta_km=round(x.dist_reta_km, 4), rota=x.rota)
    print("    legenda dos gráficos (eles mostram só \"Nó k\"):")
    print("    " + analysis.legenda_nos(rede, fonte, cfg.N_RUNS_NET).replace("\n", "\n    "))
    bell = sum(r["fid"] <= plots.F_BELL for r in rede)
    sep = sum(r["fid"] <= plots.F_EMARANHAMENTO for r in rede)
    print(f"    {bell} de {n} nós com F ≤ 0,78 (sem violar Bell) e "
          f"{sep} com F ≤ 0,5 (par separável)  ({time.time()-t0:.0f}s)")
    plots.gerar_mapa_topologia(topo, rede, outdir)

    # PASSOS 2-5 — experimentos, avaliação, CSV, gráficos
    t0 = time.time()
    print("[2] Experimentos...")
    d = experiments.coletar(cfg, model, aggregator, transmissao, rede, fonte=fonte)
    teste = analysis.teste_estatistico(d)
    print(f"[3] Δ(ideal−quântico)={teste['delta']:+.4f}  t={teste['t']:+.3f}  n={teste['n']}")
    print(f"    central={teste['acc_cent']:.4f}  ideal={teste['acc_ideal']:.4f}  "
          f"quant={teste['acc_quant']:.4f}")
    resumo_met = analysis.resumo_metricas(d)
    if resumo_met is not None:
        print("    métricas no teste (média entre seeds):")
        print("    " + resumo_met.round(3).to_string().replace("\n", "\n    "))
    por_no = analysis.tabela_por_no(d)
    if por_no:
        print("    modelo global no teste de cada nó (média entre seeds):")
        print("    " + por_no.replace("\n", "\n    "))
    print(f"[4] CSVs em: {export.exportar_csv(d, cfg, teste)}/")
    plots.gerar_paineis(d, outdir)
    plots.gerar_avaliacao_por_no(d, outdir)
    print(f"[5] Gráficos e mapas em: {outdir}/  ({(time.time()-t0)/60:.1f} min)")
    return teste


def main(argv=None):
    a = argumentos(argv)
    print(SEP); print(f"  CENÁRIO {a.nome.upper()} — QFL in-network (NetSquid + PennyLane)"); print(SEP)

    # ── topologia ──
    topo = carregar_topologia(a.topologia, hub=a.hub, enlaces=a.enlaces,
                              fator_rota=a.fator_rota, excluir_grupos=tuple(a.excluir),
                              tolerancia_m=a.tolerancia_m, padrao_site=a.padrao_site)
    if a.categorias or a.max_km:
        topo = topo.filtrar(categorias=a.categorias, max_km=a.max_km)
    if not topo.nos:
        raise SystemExit("Nenhum nó sobrou após os filtros.")

    print(f"\nTopologia lida de {os.path.basename(a.topologia)}")
    print(f"  hub: {topo.hub['nome']}   nós: {len(topo.nos)}   "
          f"excluídos por grupo: {', '.join(topo.grupos_excluidos) or 'nenhum'}")
    print(f"  {'#':>3s} {'rótulo':16s} {'categoria':20s} {'fibra(km)':>9s} {'reta(km)':>9s}")
    for i, x in enumerate(topo.nos, 1):
        print(f"  {i:3d} {x.rotulo:16s} {x.categoria[:20]:20s} {x.dist_km:9.3f} {x.dist_reta_km:9.3f}")
    for e in topo.excluidos:
        print(f"      (fora) {e['nome']}: {e['motivo']}")

    # ── escalas a rodar ──
    escalas = sorted(set(a.n_nos)) if a.n_nos else [len(topo.nos)]
    grandes = [n for n in escalas if n > len(topo.nos)]
    if grandes:
        print(f"\n  Aviso: só há {len(topo.nos)} nós; {grandes} viram {len(topo.nos)}.")
        escalas = sorted({min(n, len(topo.nos)) for n in escalas})
    varias = len(escalas) > 1 or a.n_nos is not None

    if a.so_topologia:
        salvar_topologia(topo, a.outdir, a.nome)
        for n in escalas:
            sub = topo.mais_proximos(n)
            print(f"\n  {n} nós mais próximos: até {sub.nos[-1].dist_km:.2f} km de fibra "
                  f"(último: {sub.nos[-1].rotulo})")
        print(f"\n  → {a.outdir}/topologia_{a.nome}.csv e mapa_distancias.png\n{SEP}\n")
        return

    # ── dados: sintéticos ou reais, associados aos nós da topologia ──
    fonte = cli_dados.criar_fonte(a)
    # associa uma vez, com a maior escala: as escalas menores usam os mesmos pares nó ↔ estação
    cli_dados.associar(fonte, topo.mais_proximos(max(escalas)), a.associacao)

    resumo = []
    for n in escalas:
        sub = topo.mais_proximos(n)
        pasta = os.path.join(a.outdir, f"n{n}") if varias else a.outdir
        teste = rodar(sub, a, pasta, cenario=f"{a.nome}_{n}nos", fonte=fonte)
        resumo.append(dict(n_nos=n, dist_max_km=round(sub.nos[-1].dist_km, 3), **teste))

    if len(resumo) > 1:
        print(f"\n{SEP}\n  RESUMO DO ESTUDO DE ESCALA\n{SEP}")
        for r in resumo:
            print(f"  {r['n_nos']:3d} nós (≤ {r['dist_max_km']:7.2f} km): "
                  f"central={r['acc_cent']:.3f}  ideal={r['acc_ideal']:.3f}  "
                  f"quântico={r['acc_quant']:.3f}")
        print(f"\n  Compare em detalhe com: python comparar_escalas.py {a.outdir}")
    print("\n" + SEP + "\n")


if __name__ == "__main__":
    main()
