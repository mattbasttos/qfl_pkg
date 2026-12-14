#!/usr/bin/env python3
"""
preparar_dados_reais.py  —  BAIXA E PREPARA A BASE AMBIENTAL REAL
================================================================
Rode UMA vez (precisa de internet). Baixa os dados oficiais e grava a base
diária que os cenários usam com `--dados reais`:

  INMET  estações automáticas (horário)  portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip
  INPE   focos de queimada (satélite de referência)
         dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_sat_ref/

Saída: dados/reais/base_diaria.csv — uma linha por estação e dia, com as
entradas (tmax, ur_min, dias_sem_chuva, vento, ...) e o rótulo (+1 se houve
foco a até --raio-km da estação no dia seguinte; −1 se não).

Exemplos:
  python preparar_dados_reais.py                         # 2020–2025, 160 estações
  python preparar_dados_reais.py --anos 2019 2020 2021 2022 2023 2024 2025
  python preparar_dados_reais.py --raio-km 50 --horizonte 0
  python preparar_dados_reais.py --estacoes A201 A202 A215 A227 A226
  python preparar_dados_reais.py --topologia outra_rede.kmz --hub "PoP-CE" \
      --saida dados/reais/base_fortaleza.csv          # dados para outra rede
  python preparar_dados_reais.py --so-baixar             # só o download
  python preparar_dados_reais.py --sem-baixar            # só processa o que já baixou

Tamanho do download: cerca de 60 a 120 MB por ano no INMET e 5 a 10 MB por
ano no INPE. Os arquivos ficam em dados/brutos/ e não são baixados de novo.
"""

import argparse
import os

from qfl_innetwork import dados_reais as dr


def main():
    ap = argparse.ArgumentParser(description="Baixa INMET + INPE e monta a base diária real.")
    ap.add_argument("--anos", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024, 2025],
                    help="anos a usar; o último vira o ano de TESTE (padrão: 2020–2025)")
    ap.add_argument("--pasta", default=os.path.join("dados", "brutos"),
                    help="onde guardar os zips baixados")
    ap.add_argument("--saida", default=os.path.join("dados", "reais", "base_diaria.csv"))
    ap.add_argument("--n-estacoes", type=int, default=160,
                    help="estações mais próximas da referência (padrão: 60, folga para 50 nós)")
    ap.add_argument("--ufs", nargs="+", default=None,
                    help="UFs elegíveis (padrão: Amazônia Legal; com --topologia, todo o Brasil)")
    ap.add_argument("--estacoes", nargs="+", default=None,
                    help="lista explícita de códigos WMO (ignora --n-estacoes e --ufs)")
    ap.add_argument("--referencia", type=float, nargs=2, default=None, metavar=("LAT", "LON"),
                    help="ponto de referência (padrão: hub da --topologia, ou Belém)")
    ap.add_argument("--topologia", default=None,
                    help="KMZ/KML ou CSV da rede: a referência vira o hub e entram também as "
                         "estações mais próximas de cada nó")
    ap.add_argument("--hub", default=None, help="hub da --topologia (nome ou início do nome)")
    ap.add_argument("--enlaces", default=None, help="CSV de enlaces da --topologia (opcional)")
    ap.add_argument("--raio-km", type=float, default=25.0,
                    help="raio em torno da estação para contar focos (padrão: 25 km)")
    ap.add_argument("--horizonte", type=int, default=1,
                    help="dias à frente do rótulo: 1 = prever o dia seguinte (padrão), 0 = mesmo dia")
    ap.add_argument("--min-por-classe", type=int, default=15,
                    help="mínimo de dias com e sem foco no treino para a estação servir (padrão: 15)")
    ap.add_argument("--so-baixar", action="store_true")
    ap.add_argument("--sem-baixar", action="store_true")
    a = ap.parse_args()

    print("═" * 72 + "\n  DADOS REAIS — INMET (meteorologia) + INPE (focos de queimada)\n" + "═" * 72)
    if not a.sem_baixar:
        print(f"\n[1] Download ({a.anos[0]}–{a.anos[-1]}) em {a.pasta}/")
        dr.baixar_tudo(a.anos, a.pasta)
    if a.so_baixar:
        return
    referencia, pontos, ufs = a.referencia, None, a.ufs
    if a.topologia:
        from qfl_innetwork.topologia_kmz import carregar_topologia
        hub = a.hub or ("POP/PA - BackBone" if a.topologia.lower().endswith((".kmz", ".kml")) else None)
        topo = carregar_topologia(a.topologia, hub=hub, enlaces=a.enlaces)
        referencia = referencia or (topo.hub["lat"], topo.hub["lon"])
        pontos = [(n.lat, n.lon) for n in topo.nos]
        print(f"\n    topologia: {os.path.basename(a.topologia)} — hub {topo.hub['nome']}, "
              f"{len(topo.nos)} nós")
    referencia = tuple(referencia or dr.BELEM)
    if ufs is None and not a.topologia:
        ufs = list(dr.UFS_AMAZONIA_LEGAL)
    print(f"\n[2] Montando a base diária (raio {a.raio_km:g} km, horizonte D+{a.horizonte}, "
          f"referência {referencia[0]:.4f}, {referencia[1]:.4f})")
    base = dr.preparar_base(a.anos, a.pasta, a.saida, n_estacoes=a.n_estacoes, ufs=ufs,
                            referencia=referencia, raio_km=a.raio_km,
                            horizonte=a.horizonte, estacoes=a.estacoes, pontos_extra=pontos)

    print("\n[3] Conferindo quantas estações servem para o QFL")
    fonte = dr.FonteReal(a.saida, min_por_classe=a.min_por_classe)
    e = fonte.estacoes
    print(f"    ano de teste: {fonte.ano_teste} | estações elegíveis: {len(fonte.ordem)} de {len(e)}")
    print(f"    (elegível = ao menos {a.min_por_classe} dias com foco e {a.min_por_classe} sem foco "
          "no treino, e as duas classes no teste)")
    if a.topologia:
        try:
            modo = fonte.associar(topo, "auto")
            print(f"    associação com a topologia ({len(topo.nos)} nós): {modo} — ok")
        except ValueError as e:
            print(f"    associação com a topologia: {e}")
    else:
        for n in (10, 30, 50):
            print(f"    {n:2d} nós: {'ok' if n <= len(fonte.ordem) else 'faltam estações'}")
    e.to_csv(os.path.join(os.path.dirname(a.saida), "estacoes.csv"), index=False)
    print(f"\n    → {a.saida}\n    → {os.path.join(os.path.dirname(a.saida), 'estacoes.csv')}")
    print("═" * 72)


if __name__ == "__main__":
    main()
