#!/usr/bin/env python3
"""
comparar_escalas.py  —  COMPARAÇÃO DO ESTUDO DE ESCALA (10 → 30 → 50 nós)
=========================================================================
Lê os CSVs gerados por `cenario_metrobel.py --n-nos ...` (subpastas n10/, n30/,
n50/ ...) e produz:

  comparacao_escalas.csv   uma linha por escala: distância máxima, fidelidade
                           (média, mínima, nós abaixo do limiar), acurácia média
                           ± desvio de cada método, Δ(ideal − quântico), t pareado
                           e erro mediano de recuperação dos parâmetros
  comparacao_escalas.png   4 gráficos:
     (1) acurácia final × nº de nós (média ± desvio entre seeds), por método
     (2) Δ(ideal − quântico) × nº de nós, com intervalo de 95 %
     (3) distribuição das fidelidades dos enlaces em cada escala
     (4) convergência da agregação quântica em cada escala

Uso:
  python comparar_escalas.py resultados_metrobel_reais
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qfl_innetwork.plots import F_BELL, F_EMARANHAMENTO, _BOXLBL

plt.rcParams.update({"figure.dpi": 120, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
CORES = {"centralizado": "#d1242f", "federado_ideal": "#888780", "federado_quantico": "#1f6feb",
         "classico_logreg": "#1a7f37"}
NOMES = {"centralizado": "central", "federado_ideal": "fed-ideal", "federado_quantico": "fed-quânt",
         "classico_logreg": "clássico"}


def ler(base):
    pastas = sorted(glob.glob(os.path.join(base, "n*", "csv")),
                    key=lambda p: int(re.search(r"n(\d+)", p).group(1)))
    if not pastas:
        raise SystemExit(f"Nenhuma subpasta n*/csv em '{base}'. "
                         "Rode antes: python cenario_metrobel.py --n-nos 10 30 50")
    junta = lambda nome: pd.concat([pd.read_csv(os.path.join(p, nome)) for p in pastas],
                                   ignore_index=True)
    return dict(rede=junta("rede.csv"), acc=junta("acuracia_final.csv"),
                conv=junta("convergencia.csv"), erro=junta("erro_por_no.csv"),
                resumo=junta("resumo.csv"))


def tabela(t):
    linhas = []
    for n, rede in t["rede"].groupby("n_nos"):
        acc = t["acc"][t["acc"].n_nos == n]
        piv = acc.pivot(index="seed", columns="metodo", values="acuracia")
        dif = piv["federado_ideal"] - piv["federado_quantico"]
        meia_ic = 1.96 * dif.std(ddof=1) / np.sqrt(len(dif)) if len(dif) > 1 else np.nan
        res = t["resumo"][t["resumo"].n_nos == n].iloc[0]
        linha = dict(n_nos=n, dist_max_km=rede["dist"].max(),
                     fid_media=rede["fid"].mean(), fid_min=rede["fid"].min(),
                     nos_abaixo_bell=int((rede["fid"] <= F_BELL).sum()),
                     nos_separaveis=int((rede["fid"] <= F_EMARANHAMENTO).sum()),
                     erro_mediano_rad=t["erro"][t["erro"].n_nos == n]["erro_mediana"].median(),
                     delta_ideal_quantico=dif.mean(), delta_ic95=meia_ic,
                     t_pareado=res["t_pareado"], n_seeds=len(piv))
        for m in CORES:
            if m not in piv:
                continue
            linha[f"acc_{m}_media"] = piv[m].mean()
            linha[f"acc_{m}_std"] = piv[m].std(ddof=1) if len(piv) > 1 else 0.0
            for met in ("f1", "auc"):
                if met in acc:
                    linha[f"{met}_{m}_media"] = acc[acc.metodo == m][met].mean()
        linhas.append(linha)
    return pd.DataFrame(linhas)


def figura(t, tab, saida):
    ns = tab["n_nos"].tolist()
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))

    ax = axs[0, 0]                                         # (1) acurácia × nós
    for m, cor in CORES.items():
        if f"acc_{m}_media" not in tab:
            continue
        ax.errorbar(ns, tab[f"acc_{m}_media"], yerr=tab[f"acc_{m}_std"], fmt="o-",
                    color=cor, capsize=4, label=NOMES[m])
    ax.set_xticks(ns)
    ax.set_xlabel("nº de nós (os mais próximos do hub)"); ax.set_ylabel("acurácia final")
    ax.set_title("(1) Acurácia final por escala (média ± desvio)"); ax.legend()

    ax = axs[0, 1]                                         # (2) Δ ideal − quântico
    ax.errorbar(ns, tab["delta_ideal_quantico"], yerr=tab["delta_ic95"], fmt="o-",
                color="#7c4dbe", capsize=4)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xticks(ns)
    ax.set_xlabel("nº de nós"); ax.set_ylabel("Δ acurácia (ideal − quântico)")
    ax.set_title("(2) Custo da transmissão quântica (IC 95 %)")

    ax = axs[1, 0]                                         # (3) fidelidades
    grupos = [g["fid"].values for _, g in t["rede"].groupby("n_nos")]
    bp = ax.boxplot(grupos, patch_artist=True, widths=0.5, **{_BOXLBL: [str(n) for n in ns]})
    for patch in bp["boxes"]:
        patch.set_facecolor("#1a7f37"); patch.set_alpha(0.35)
    ax.axhline(F_BELL, color="#888780", ls="--", alpha=0.9, label="Bell-CHSH (≈0,78)")
    ax.axhline(F_EMARANHAMENTO, color="#d1242f", ls=":", alpha=0.9, label="emaranhamento (0,5)")
    for i, r in enumerate(tab.itertuples(), 1):
        ax.annotate(f"{r.nos_abaixo_bell}/{r.n_nos} ≤ Bell\n{r.nos_separaveis}/{r.n_nos} ≤ 0,5",
                    (i, r.fid_min), xytext=(0, -30), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_xlabel("nº de nós"); ax.set_ylabel("fidelidade do enlace (NetSquid)")
    ax.set_title("(3) Fidelidades dos enlaces em cada escala"); ax.legend(loc="upper right")

    ax = axs[1, 1]                                         # (4) convergência quântica
    q = t["conv"][t["conv"].metodo == "quantico"]
    cmap = plt.get_cmap("viridis")
    for i, (n, g) in enumerate(q.groupby("n_nos")):
        m = g.groupby("rodada")["acuracia"].agg(["mean", "std"])
        cor = cmap(i / max(1, len(ns) - 1))
        ax.plot(m.index, m["mean"], "o-", color=cor, label=f"{n} nós")
        ax.fill_between(m.index, m["mean"] - m["std"], m["mean"] + m["std"], color=cor, alpha=0.15)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("rodada federada"); ax.set_ylabel("acurácia global")
    ax.set_title("(4) Convergência da agregação quântica"); ax.legend()

    rede = str(t["rede"]["cenario"].iloc[0]).rsplit("_", 1)[0] if "cenario" in t["rede"] else ""
    rede = re.sub(r"_\d+nos", "", rede)
    fig.suptitle(f"{rede} — estudo de escala do QFL in-network", fontsize=13, y=1.00)
    fig.tight_layout()
    fig.savefig(saida, bbox_inches="tight")
    plt.close(fig)


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "resultados_metrobel"
    t = ler(base)
    tab = tabela(t)
    tab.round(4).to_csv(os.path.join(base, "comparacao_escalas.csv"), index=False)
    figura(t, tab, os.path.join(base, "comparacao_escalas.png"))
    cols = [c for c in ["n_nos", "dist_max_km", "fid_media", "nos_abaixo_bell", "nos_separaveis",
                        "acc_centralizado_media", "acc_federado_ideal_media",
                        "acc_federado_quantico_media", "acc_classico_logreg_media",
                        "delta_ideal_quantico"] if c in tab]
    print(tab[cols].round(3).to_string(index=False))
    print(f"\n→ {base}/comparacao_escalas.csv e comparacao_escalas.png")


if __name__ == "__main__":
    main()
