"""
qfl_innetwork.plots  —  GRÁFICOS
================================
Dois painéis separados, conforme o tipo de rede usada:

  • gerar_painel_rede_real(d, outdir)     → painel_rede_real.png (4 gráficos)
        (A) convergência, (B) acurácia final, (C) erro por nó, (F) scatter
        — retrato do SISTEMA REAL (fidelidades medidas pelo NetSquid).

  • gerar_painel_rede_uniforme(d, outdir) → painel_rede_uniforme.png (2 gráficos)
        (D) robustez, (E) heatmap
        — EXPERIMENTO CONTROLADO (todos os nós com a mesma fidelidade).

  • gerar_paineis(d, outdir) gera os dois de uma vez.
  • gerar_avaliacao_por_no(d, outdir) → avaliacao_por_no.png
        acurácia do modelo GLOBAL (ideal e quântico) nos dados de teste de cada nó.
  • gerar_mapa_topologia(topo, rede, outdir) → mapa_topologia.png
        cabos de fibra + sites coloridos pela fidelidade medida (cenário com KMZ).

Os visuais são os mesmos de antes. Com muitos nós (> LIMIAR_MUITOS_NOS), o painel
da rede real passa a ter 3 linhas — (C) ocupa a largura toda, com rótulos na
vertical — e o scatter (F) colore os pontos pela fidelidade, com barra de cores,
em vez de uma legenda por nó.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({"figure.dpi": 120, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})

BLUE, GRAY, GREEN, RED = "#1f6feb", "#888780", "#1a7f37", "#d1242f"
# paleta para N nós (cicla se houver mais nós que cores)
PAL_NOS = ["#1f6feb", "#1a7f37", "#bA7517", "#d1242f",
           "#7c4dbe", "#0098a6", "#b5179e", "#5b6b60"]
def _cor_no(k):
    return PAL_NOS[k % len(PAL_NOS)]

LIMIAR_MUITOS_NOS = 12      # acima disso, layout e legendas mudam para caber
# Limiares da literatura para o par emaranhado de fidelidade F (estado de Werner):
#   F > 1/2               → par emaranhado (não separável) e teletransporte acima do
#                            limite clássico de 2/3 [Werner 1989; Horodecki 1999; Massar & Popescu 1995]
#   F > (1 + 3/√2)/4 ≈ 0,78 → par viola a desigualdade de Bell-CHSH [Horodecki 1995]
F_EMARANHAMENTO = 0.5
F_BELL = (1 + 3 / np.sqrt(2)) / 4
F_MINIMO = 0.25             # estado totalmente misturado (fóton perdido)
LIMIAR_FIDELIDADE = F_BELL  # compatibilidade com scripts antigos
AMBER = "#bf8700"

def _cor_fid(f):
    """Verde: viola Bell; âmbar: emaranhado sem violar Bell; vermelho: separável."""
    return GREEN if f > F_BELL else (AMBER if f > F_EMARANHAMENTO else RED)

def _marcar_limiares_cb(cb):
    """Linhas dos dois limiares na barra de cores de fidelidade."""
    cb.ax.axhline(F_BELL, color="k", lw=1, ls="--")
    cb.ax.axhline(F_EMARANHAMENTO, color="k", lw=1, ls=":")

# compat matplotlib >= 3.9 (labels → tick_labels)
_BOXLBL = "tick_labels" if tuple(map(int, matplotlib.__version__.split(".")[:2])) >= (3, 9) else "labels"


# ── desenhos individuais (cada um recebe um eixo `ax`) ───────────────────────
def _plot_convergencia(ax, d):
    R = np.arange(1, d["rodadas"] + 1)
    for arr, cor, lab in [(d["conv_id"], GRAY, "ideal"), (d["conv_q"], BLUE, "quântico")]:
        m, sd = arr.mean(0), arr.std(0)
        ax.plot(R, m, "o-", color=cor, label=lab)
        ax.fill_between(R, m - sd, m + sd, color=cor, alpha=0.18)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # rodadas inteiras
    ax.set_title("(A) Convergência ± desvio (seeds)")
    ax.set_xlabel("rodada federada"); ax.set_ylabel("acurácia global"); ax.legend()

def _plot_boxplot_final(ax, d):
    grupos = [d["final_cent"], d["final_id"], d["final_q"]]
    rotulos, cores = ["central", "fed-ideal", "fed-quânt"], [RED, GRAY, BLUE]
    if d.get("final_classico"):                       # referência clássica, se houver
        grupos.append(d["final_classico"]); rotulos.append("clássico"); cores.append(GREEN)
    bp = ax.boxplot(grupos, patch_artist=True, widths=0.6, **{_BOXLBL: rotulos})
    for patch, cor in zip(bp["boxes"], cores):
        patch.set_facecolor(cor); patch.set_alpha(0.4)
    ax.set_title("(B) Acurácia final — distribuição"); ax.set_ylabel("acurácia")

def _rotulo_no(k, muitos=False):
    """Nó k (1 = mais próximo do hub). Os nomes ficam em rede.csv (coluna no_num)."""
    return f"{k + 1}" if muitos else f"Nó {k + 1}"

def _plot_erro_por_no(ax, d):
    from matplotlib.patches import Patch
    nomes = d["nomes"]
    muitos = len(nomes) > LIMIAR_MUITOS_NOS
    rot = [_rotulo_no(k, muitos) for k in range(len(nomes))]
    bp = ax.boxplot([d["erros"][n] for n in nomes], patch_artist=True, widths=0.6,
                    showfliers=False, **{_BOXLBL: rot})
    fid = {r["no"]: r["fid"] for r in d["rede"]}
    for patch, n in zip(bp["boxes"], nomes):          # cor pelos limiares da literatura
        patch.set_facecolor(_cor_fid(fid[n])); patch.set_alpha(0.4)
    ax.set_title("(C) Erro de recuperação por nó"); ax.set_ylabel("erro angular (rad)")
    ax.set_xlabel("nó (ordem crescente de distância de fibra)")
    ax.legend(handles=[Patch(facecolor=GREEN, alpha=0.4, label="F > 0,78 (viola Bell)"),
                       Patch(facecolor=AMBER, alpha=0.4, label="0,5 < F ≤ 0,78 (emaranhado)"),
                       Patch(facecolor=RED, alpha=0.4, label="F ≤ 0,5 (separável)")],
              fontsize=7, loc="upper left")
    if muitos:
        ax.tick_params(axis="x", labelsize=6.5)

def _plot_scatter(ax, d, fig=None):
    nomes = d["nomes"]
    muitos = len(nomes) > LIMIAR_MUITOS_NOS
    if muitos:
        # um ponto por parâmetro, colorido pela fidelidade do enlace do nó
        fids = np.array([d["rede"][k]["fid"] for k in d["no_id"]])
        ordem = np.argsort(-fids)          # nós piores desenhados por cima
        sc = ax.scatter(d["angs_env"][ordem], d["angs_rec"][ordem], s=7, alpha=0.6,
                        c=fids[ordem], cmap="RdYlGn", vmin=F_MINIMO, vmax=1.0)
        if fig is not None:
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label("F do enlace;  -- Bell 0,78   ··· emaranh. 0,5")
            _marcar_limiares_cb(cb)
    else:
        for k in range(len(nomes)):
            m = d["no_id"] == k
            ax.scatter(d["angs_env"][m], d["angs_rec"][m], s=8, alpha=0.5,
                       color=_cor_no(k), label=f"{_rotulo_no(k)} (F={d['rede'][k]['fid']:.2f})")
    # Limites dinâmicos: ajusta o zoom ao alcance real dos dados (com margem de 10%),
    # em vez de fixar sempre em [-π, π] — evita que os pontos fiquem amontoados no centro.
    todos = np.concatenate([d["angs_env"], d["angs_rec"]])
    lim = max(np.max(np.abs(todos)), 1e-3) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", alpha=0.4)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title("(F) Ângulo enviado vs recuperado")
    ax.set_xlabel("θ enviado (rad)"); ax.set_ylabel("θ recuperado (rad)")
    ax.set_aspect("equal", adjustable="box")
    if not muitos:                                    # legenda fora do gráfico, à direita
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  borderaxespad=0, markerscale=1.6, frameon=False)

def _plot_robustez(ax, d):
    ax.errorbar(d["rob_fid"], d["rob_mean"], yerr=d["rob_std"],
                fmt="o-", color=GREEN, capsize=4, ecolor=GRAY)
    ax.axvline(F_BELL, color=GRAY, ls="--", lw=1.2, label="Bell-CHSH (F ≈ 0,78)")
    ax.axvline(F_EMARANHAMENTO, color=RED, ls=":", lw=1.4, label="emaranhamento (F = 0,5)")
    ax.axvspan(F_MINIMO, F_EMARANHAMENTO, color=RED, alpha=0.06)
    ax.set_xlim(1.03, F_MINIMO - 0.03)               # 1,0 à esquerda → 0,25 à direita
    ax.set_title("(D) Robustez ± desvio")
    ax.set_xlabel("fidelidade do enlace (F)"); ax.set_ylabel("acurácia federada")
    ax.legend(fontsize=8, loc="lower left")

def _plot_heatmap(ax, d, fig):
    im = ax.imshow(d["H"], cmap="viridis", aspect="auto", origin="upper",   # F alta em cima
                   vmin=0.5, vmax=max(0.75, float(np.nanmax(d["H"]))))
    ax.set_xticks(range(len(d["shots_h"])), labels=d["shots_h"])
    ax.set_yticks(range(len(d["fids_h"])), labels=[f"{f:.2f}" for f in d["fids_h"]])
    ax.set_xlabel("orçamento de shots"); ax.set_ylabel("fidelidade do enlace (F)")
    ns = d.get("seeds_heatmap", 1)
    ax.set_title(f"(E) Acurácia: fidelidade × shots  (média de {ns} seeds)" if ns > 1
                 else "(E) Acurácia: fidelidade × shots")
    for i in range(len(d["fids_h"])):
        for j in range(len(d["shots_h"])):
            ax.text(j, i, f"{d['H'][i,j]:.2f}", ha="center", va="center",
                    color="white" if d["H"][i, j] < 0.68 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.grid(False)


# ── PAINEL 1: REDE REAL (4 gráficos) ─────────────────────────────────────────
def gerar_painel_rede_real(d, outdir="resultados"):
    os.makedirs(outdir, exist_ok=True)
    if len(d["nomes"]) > LIMIAR_MUITOS_NOS:
        # 3 linhas: (A)|(B), (C) na largura toda, (F) quadrado e centralizado
        fig = plt.figure(figsize=(15, 17))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.15, 1.25])
        _plot_convergencia(fig.add_subplot(gs[0, 0]), d)
        _plot_boxplot_final(fig.add_subplot(gs[0, 1]), d)
        _plot_erro_por_no(fig.add_subplot(gs[1, :]), d)
        meio = gs[2, :].subgridspec(1, 3, width_ratios=[1, 1.6, 1])[0, 1]
        _plot_scatter(fig.add_subplot(meio), d, fig)
    else:
        fig, axs = plt.subplots(2, 2, figsize=(13, 9))
        _plot_convergencia(axs[0, 0], d)
        _plot_boxplot_final(axs[0, 1], d)
        _plot_erro_por_no(axs[1, 0], d)
        _plot_scatter(axs[1, 1], d, fig)
    fig.suptitle(f"Rede real — {d['modelo']} · {d['agregador']}  (fidelidades medidas pelo NetSquid)",
                 fontsize=13, y=1.00)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "painel_rede_real.png"), bbox_inches="tight")
    plt.close(fig)


# ── PAINEL 2: REDE UNIFORME (2 gráficos) ─────────────────────────────────────
def gerar_painel_rede_uniforme(d, outdir="resultados"):
    os.makedirs(outdir, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    _plot_robustez(axs[0], d)
    _plot_heatmap(axs[1], d, fig)
    fig.suptitle(f"Rede uniforme (experimento controlado) — {d['modelo']} · {d['agregador']}",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "painel_rede_uniforme.png"), bbox_inches="tight")
    plt.close(fig)


def gerar_paineis(d, outdir="resultados"):
    """Gera os dois painéis (rede real + rede uniforme)."""
    gerar_painel_rede_real(d, outdir)
    gerar_painel_rede_uniforme(d, outdir)


# ── MAPA DA TOPOLOGIA (cenários carregados de KMZ) ───────────────────────────
def gerar_mapa_topologia(topo, rede=None, outdir="resultados", rotular=False):
    """
    Desenha os cabos de fibra e os sites da topologia (TopologiaFibra).
    Se `rede` (saída de levantar_rede) for passada, os sites são coloridos pela
    fidelidade medida; senão, pela distância de fibra até o hub. Os nomes dos
    sites ficam fora por padrão (rotular=True os desenha); a correspondência
    Nó k ↔ site está em rede.csv / topologia_<nome>.csv.
    """
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    for c in topo.cabos:
        xs, ys = zip(*c["coords"])
        if not c["incluido"]:
            ax.plot(xs, ys, color="#b0b0b0", lw=1, ls=":", zorder=1)
        elif c["grupo"] in ("MetroBel", "Rede"):
            ax.plot(xs, ys, color="#4a5a6a", lw=2.2 if c["backbone"] else 1.0, zorder=2)
        else:
            ax.plot(xs, ys, color="#8a7fb0", lw=1.6, zorder=2)

    fid = {r["no"]: r["fid"] for r in (rede or [])}
    lon = [n.lon for n in topo.nos]; lat = [n.lat for n in topo.nos]
    if fid:
        val = [fid.get(n.rotulo, np.nan) for n in topo.nos]
        sc = ax.scatter(lon, lat, c=val, cmap="RdYlGn", vmin=F_MINIMO, vmax=1.0, s=55,
                        edgecolors="k", linewidths=0.6, zorder=4)
        cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("fidelidade medida (NetSquid);  -- Bell 0,78   ··· emaranhamento 0,5")
        _marcar_limiares_cb(cb)
    else:
        val = [n.dist_km for n in topo.nos]
        sc = ax.scatter(lon, lat, c=val, cmap="viridis_r", s=55,
                        edgecolors="k", linewidths=0.6, zorder=4)
        fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02).set_label("distância de fibra até o hub (km)")
    ax.scatter([topo.hub["lon"]], [topo.hub["lat"]], marker="*", s=420, c="#1f6feb",
               edgecolors="k", linewidths=0.8, zorder=5)
    if rotular:
        for n in topo.nos:
            ax.annotate(n.rotulo, (n.lon, n.lat), xytext=(3, 3), textcoords="offset points",
                        fontsize=6.5, zorder=6)
    from matplotlib.lines import Line2D
    alca = [Line2D([], [], color="#4a5a6a", lw=2.2, label="fibra: tronco / backbone"),
            Line2D([], [], color="#4a5a6a", lw=1.0, label="fibra: acessos")]
    if any(c["grupo"] not in ("MetroBel", "Rede") and c["incluido"] for c in topo.cabos):
        alca.append(Line2D([], [], color="#8a7fb0", lw=1.6, label="fibra: outros grupos"))
    if any(not c["incluido"] for c in topo.cabos):
        alca.append(Line2D([], [], color="#b0b0b0", lw=1, ls=":",
                           label="excluído: " + ", ".join(topo.grupos_excluidos)))
    alca.append(Line2D([], [], marker="*", ls="", ms=14, mfc="#1f6feb", mec="k", label="hub"))
    ax.legend(handles=alca, loc="lower right", fontsize=8)
    lat0 = np.radians(np.mean(lat))
    ax.set_aspect(1.0 / np.cos(lat0))                 # mantém a escala lon/lat correta
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title(f"Topologia de fibra — {len(topo.nos)} nós ligados ao hub")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "mapa_topologia.png"), bbox_inches="tight")
    plt.close(fig)


# ── AVALIAÇÃO POR NÓ ─────────────────────────────────────────────────────────
def gerar_avaliacao_por_no(d, outdir="resultados"):
    """
    Acurácia do modelo global (federado ideal × quântico) avaliado nos dados de
    teste de CADA nó, em ordem de distância de fibra. Com dados reais, mostra em
    quais regiões (estações) o modelo federado funciona e em quais não — a
    heterogeneidade dos dados entre nós. As barras são o desvio entre seeds.
    """
    if not d.get("por_no"):
        return
    import pandas as pd
    os.makedirs(outdir, exist_ok=True)
    pn = pd.DataFrame(d["por_no"])
    ordem = d["nomes"]
    fid = {r["no"]: r["fid"] for r in d["rede"]}
    x = np.arange(len(ordem))
    largura = max(8.0, 0.32 * len(ordem) + 3)
    fig, ax = plt.subplots(figsize=(largura, 4.8))
    for k, (metodo, cor, rot) in enumerate((("federado_ideal", GRAY, "fed-ideal"),
                                            ("federado_quantico", BLUE, "fed-quântico"))):
        g = pn[pn.metodo == metodo].groupby("no")["acuracia"].agg(["mean", "std"]).reindex(ordem)
        ax.errorbar(x + (k - 0.5) * 0.25, g["mean"], yerr=g["std"].fillna(0), fmt="o",
                    color=cor, capsize=3, ms=5, label=rot)
    ax.axhline(0.5, color=RED, ls=":", lw=1, label="acaso (0,5)")
    muitos = len(ordem) > LIMIAR_MUITOS_NOS
    rot_x = [_rotulo_no(k, muitos) for k in range(len(ordem))]   # nomes e estações: só no terminal
    ax.set_xticks(x, labels=rot_x, fontsize=7 if muitos else 8)
    ax.set_xlabel("nó (ordem crescente de distância de fibra)")
    for xi, n in zip(x, ordem):                       # fidelidade do enlace no topo
        ax.annotate(f"F={fid[n]:.2f}", (xi, 1.0), xytext=(0, 2), textcoords="offset points",
                    ha="center", fontsize=6.5, color="#555",
                    rotation=90 if len(ordem) > LIMIAR_MUITOS_NOS else 0)
    ax.set_ylim(0.0, 1.16 if len(ordem) > LIMIAR_MUITOS_NOS else 1.08)
    ax.set_ylabel("acurácia no teste do nó")
    ax.set_title(f"Modelo global avaliado em cada nó — {d['modelo']} · {d['agregador']} · "
                 f"dados {d.get('dados', '')}")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "avaliacao_por_no.png"), bbox_inches="tight")
    plt.close(fig)
