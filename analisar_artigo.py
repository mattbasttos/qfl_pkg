#!/usr/bin/env python3
"""
Análise estatística dos resultados do artigo (roda depois de rodar_experimentos.sh artigo).

    python analisar_artigo.py resultados_artigo_reais

Lê os CSVs de cada escala (n10/, n30/, n50/) e grava em <pasta>/analise/:

  tabela_principal.csv/.tex  acurácia, F1 e AUC (média ± desvio) por escala e método
  testes_pareados.csv        comparações pareadas por seed, com IC 95 %, teste t,
                             Wilcoxon, tamanho de efeito (d de Cohen) e correção de Holm
  por_no.csv                 por escala: correlação de Spearman entre fidelidade/distância
                             e a perda do canal quântico em cada nó
  limiar_empirico.csv        menor F cuja acurácia não difere da de F = 1 (varredura D)
  diferencas_pareadas.png    as comparações 1–4 com IC 95 % (acurácia, F1 e AUC)
  perda_por_no.png           comparação 5: perda do canal quântico em cada nó × F do enlace

(acurácia × escala, Δ × escala, fidelidades e convergência ficam no comparacao_escalas.png)

As comparações respondem, nesta ordem:
  1. o canal quântico prejudica? .......... federado quântico × federado ideal
  2. federar custa? ....................... federado ideal × centralizado
  3. o modelo quântico perde para o clássico? centralizado (VQC) × regressão logística
  4. o efeito cresce com a escala? ......... as mesmas diferenças em 10, 30 e 50 nós
  5. o efeito depende da distância? ........ correlação por nó
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

METODOS = {"centralizado": "Centralizado (VQC)", "federado_ideal": "Federado ideal",
           "federado_quantico": "Federado quântico", "classico_logreg": "Clássico (reg. logística)"}
COMPARACOES = [  # (A, B, pergunta): diferença = A − B
    ("federado_ideal", "federado_quantico", "custo do canal quântico"),
    ("centralizado", "federado_ideal", "custo de federar"),
    ("centralizado", "classico_logreg", "VQC × clássico"),
]
F_BELL, F_EMARANHAMENTO = (1 + 3 / np.sqrt(2)) / 4, 0.5


def ler(base, arquivo):
    partes = []
    for pasta in sorted(glob.glob(os.path.join(base, "n*")),
                        key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0)):
        caminho = os.path.join(pasta, "csv", arquivo)
        if os.path.exists(caminho):
            t = pd.read_csv(caminho)
            if "n_nos" not in t:
                t["n_nos"] = int(re.sub(r"\D", "", os.path.basename(pasta)))
            partes.append(t)
    if not partes:
        return None
    return pd.concat(partes, ignore_index=True)


def holm(pvals):
    """Correção de Holm-Bonferroni para comparações múltiplas."""
    p = np.asarray(pvals, float)
    ordem = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acum = 0.0
    for k, i in enumerate(ordem):
        acum = max(acum, min(1.0, (m - k) * p[i]))
        ajust[i] = acum
    return ajust


def tabela_principal(acc):
    linhas = []
    for n, g in acc.groupby("n_nos"):
        for m, nome in METODOS.items():
            x = g[g.metodo == m]
            if x.empty:
                continue
            l = {"n_nos": n, "metodo": nome, "n_seeds": len(x)}
            for met in ("acuracia", "f1", "auc"):
                if met in x:
                    l[f"{met}_media"] = x[met].mean()
                    l[f"{met}_dp"] = x[met].std(ddof=1)
            linhas.append(l)
    return pd.DataFrame(linhas)


def testes_pareados(acc, metrica="acuracia"):
    linhas = []
    for n, g in acc.groupby("n_nos"):
        piv = g.pivot(index="seed", columns="metodo", values=metrica)
        for a, b, pergunta in COMPARACOES:
            if a not in piv or b not in piv:
                continue
            d = (piv[a] - piv[b]).dropna()
            k = len(d)
            if k < 2:
                continue
            media, dp = d.mean(), d.std(ddof=1)
            ic = stats.t.ppf(0.975, k - 1) * dp / np.sqrt(k)
            t, p_t = stats.ttest_rel(piv[a], piv[b], nan_policy="omit")
            try:
                p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            except ValueError:
                p_w = np.nan
            linhas.append(dict(n_nos=n, comparacao=f"{METODOS[a]} − {METODOS[b]}",
                               pergunta=pergunta, metrica=metrica, n_seeds=k,
                               diferenca_media=media, ic95_inf=media - ic, ic95_sup=media + ic,
                               d_cohen=media / dp if dp > 0 else np.nan,
                               t=t, p_t=p_t, p_wilcoxon=p_w))
    t = pd.DataFrame(linhas)
    if not t.empty:
        t["p_t_holm"] = holm(t["p_t"].fillna(1.0))
        t["significativo_5pct"] = t["p_t_holm"] < 0.05
    return t


def _perdas_por_no(pn):
    """Média entre seeds da perda (ideal − quântico) em cada nó, por escala."""
    piv = pn.pivot_table(index=["n_nos", "no", "fid", "dist"], columns="metodo",
                         values="acuracia", aggfunc="mean").reset_index()
    piv["perda_quantica"] = piv["federado_ideal"] - piv["federado_quantico"]
    return piv


def por_no(pn):
    if pn is None or "fid" not in pn:
        return None
    linhas = []
    for n, g in pn.groupby("n_nos"):
        piv = _perdas_por_no(g)
        for x in ("fid", "dist"):
            r, p = stats.spearmanr(piv[x], piv["perda_quantica"]) if len(piv) > 2 else (np.nan, np.nan)
            linhas.append(dict(n_nos=n, variavel=x, rho_spearman=r, p=p, n_nos_avaliados=len(piv),
                               perda_media=piv["perda_quantica"].mean(),
                               perda_nos_F_abaixo_bell=piv.loc[piv.fid <= F_BELL, "perda_quantica"].mean(),
                               perda_nos_F_acima_bell=piv.loc[piv.fid > F_BELL, "perda_quantica"].mean()))
    return pd.DataFrame(linhas)


def limiar_empirico(rob, resumo):
    """Menor F (descendo de 1,0) em que a acurácia ainda não é significativamente menor
    que em F = 1 (teste t de Welch unilateral, a partir de média, desvio e nº de seeds)."""
    if rob is None:
        return None
    linhas = []
    for n, g in rob.groupby("n_nos"):
        g = g.sort_values("fidelidade", ascending=False).reset_index(drop=True)
        n_seeds = int(resumo[resumo.n_nos == n]["n_seeds"].iloc[0]) if resumo is not None else 30
        k = max(2, n_seeds // 2)                       # mesmo nº de seeds da varredura (D)
        ref = g.iloc[0]
        ultimo_ok, primeira_queda = ref["fidelidade"], None
        for _, r in g.iloc[1:].iterrows():
            t, p = stats.ttest_ind_from_stats(ref["acuracia_media"], ref["acuracia_std"], k,
                                              r["acuracia_media"], r["acuracia_std"], k,
                                              equal_var=False, alternative="greater")
            if p < 0.05:
                primeira_queda = r["fidelidade"]
                break
            ultimo_ok = r["fidelidade"]
        linhas.append(dict(n_nos=n, seeds_por_ponto=k, F_referencia=ref["fidelidade"],
                           limiar_empirico_F=ultimo_ok, primeira_F_com_queda=primeira_queda,
                           F_bell=round(F_BELL, 4), F_emaranhamento=F_EMARANHAMENTO))
    return pd.DataFrame(linhas)


CORES_N = ["#1f6feb", "#bf8700", "#d1242f", "#1a7f37", "#7c4dbe"]


def figura_diferencas(tst, caminho):
    """Forest plot: diferença pareada média ± IC 95 % para cada comparação, escala e métrica."""
    metricas = [m for m in ("acuracia", "f1", "auc") if m in set(tst.metrica)]
    perguntas = [p for _, _, p in COMPARACOES if p in set(tst.pergunta)]
    escalas = sorted(tst.n_nos.unique())
    fig, axs = plt.subplots(1, len(metricas), figsize=(4.6 * len(metricas), 0.9 + 0.75 * len(perguntas) * len(escalas) / 2),
                            sharey=True, squeeze=False)
    for ax, met in zip(axs[0], metricas):
        y = 0
        ticks, rotulos = [], []
        for p in perguntas:
            for k, n in enumerate(escalas):
                r = tst[(tst.metrica == met) & (tst.pergunta == p) & (tst.n_nos == n)]
                if r.empty:
                    continue
                r = r.iloc[0]
                cor = CORES_N[k % len(CORES_N)]
                ax.errorbar(r.diferenca_media, y, xerr=[[r.diferenca_media - r.ic95_inf], [r.ic95_sup - r.diferenca_media]],
                            fmt="o", color=cor, capsize=3, mfc=cor if r.significativo_5pct else "white",
                            label=f"{n} nós" if (p == perguntas[0] and met == metricas[0]) else None)
                y -= 1
            ticks.append(y + len(escalas) / 2 + 0.5); rotulos.append(p)
            y -= 0.8
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_yticks(ticks, labels=rotulos)
        ax.set_xlabel(f"diferença em {'acurácia' if met == 'acuracia' else met.upper()} (A − B)")
        ax.grid(axis="x", alpha=0.3)
    axs[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Diferenças pareadas por seed (IC 95 %; ponto cheio = significativo após Holm)", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figura_perda_por_no(pn, caminho):
    """Perda do canal quântico em cada nó em função da fidelidade do enlace."""
    piv = _perdas_por_no(pn)
    escalas = sorted(piv.n_nos.unique())
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k, n in enumerate(escalas):
        g = piv[piv.n_nos == n]
        ax.scatter(g.fid, g.perda_quantica, s=28, alpha=0.75, color=CORES_N[k % len(CORES_N)],
                   label=f"{n} nós", zorder=3 - k * 0.1)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.axvline(F_BELL, color="#888780", ls="--", lw=1.2, label="Bell-CHSH (F ≈ 0,78)")
    ax.axvline(F_EMARANHAMENTO, color="#d1242f", ls=":", lw=1.4, label="emaranhamento (F = 0,5)")
    ax.set_xlim(1.02, max(0.2, min(F_EMARANHAMENTO - 0.05, piv.fid.min() - 0.05)))   # limiares sempre visíveis
    ax.set_xlabel("fidelidade do enlace (F)")
    ax.set_ylabel("perda de acurácia no nó\n(federado ideal − quântico)")
    ax.set_title("Perda causada pelo canal quântico em cada nó (média entre seeds)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def latex(tab):
    l = [r"\begin{tabular}{rlccc}", r"\hline",
         r"Nós & Método & Acurácia & F1 & AUC \\", r"\hline"]
    for n, g in tab.groupby("n_nos"):
        for i, r in enumerate(g.itertuples()):
            fmt = lambda m: f"{getattr(r, m + '_media'):.3f} $\\pm$ {getattr(r, m + '_dp'):.3f}"
            l.append(f"{n if i == 0 else ''} & {r.metodo} & {fmt('acuracia')} & {fmt('f1')} & {fmt('auc')} \\\\")
        l.append(r"\hline")
    l.append(r"\end{tabular}")
    return "\n".join(l)


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "resultados_artigo_reais"
    acc = ler(base, "acuracia_final.csv")
    if acc is None:
        sys.exit(f"Nenhum n*/csv/acuracia_final.csv em {base}/")
    saida = os.path.join(base, "analise")
    os.makedirs(saida, exist_ok=True)
    pd.set_option("display.width", 160)

    tab = tabela_principal(acc)
    tab.round(4).to_csv(os.path.join(saida, "tabela_principal.csv"), index=False)
    with open(os.path.join(saida, "tabela_principal.tex"), "w") as f:
        f.write(latex(tab))
    print("\n[1] Desempenho por escala e método (média ± desvio entre seeds)")
    cols = ["n_nos", "metodo", "acuracia_media", "acuracia_dp", "f1_media", "auc_media"]
    print(tab[[c for c in cols if c in tab]].round(3).to_string(index=False))

    partes = [testes_pareados(acc, m) for m in ("acuracia", "f1", "auc") if m in acc]
    tst = pd.concat([p for p in partes if not p.empty], ignore_index=True)
    tst.round(4).to_csv(os.path.join(saida, "testes_pareados.csv"), index=False)
    print("\n[2] Comparações pareadas — acurácia (diferença = A − B; IC 95 %; p corrigido por Holm)")
    a = tst[tst.metrica == "acuracia"]
    print(a[["n_nos", "pergunta", "diferenca_media", "ic95_inf", "ic95_sup", "d_cohen",
             "p_t_holm", "significativo_5pct"]].round(4).to_string(index=False))

    figura_diferencas(tst, os.path.join(saida, "diferencas_pareadas.png"))
    bruto_pn = ler(base, "avaliacao_por_no.csv")
    pn = por_no(bruto_pn)
    if pn is not None and not pn.empty:
        figura_perda_por_no(bruto_pn, os.path.join(saida, "perda_por_no.png"))
        pn.round(4).to_csv(os.path.join(saida, "por_no.csv"), index=False)
        print("\n[3] A perda do canal quântico depende do nó? (Spearman, por escala)")
        print(pn.round(3).to_string(index=False))

    lim = limiar_empirico(ler(base, "robustez.csv"), ler(base, "resumo.csv"))
    if lim is not None:
        lim.to_csv(os.path.join(saida, "limiar_empirico.csv"), index=False)
        print("\n[4] Limiar empírico da varredura (D)")
        print(lim.to_string(index=False))

    print(f"\n→ {saida}/  (tabela_principal.tex pronta para o LaTeX)")


if __name__ == "__main__":
    main()
