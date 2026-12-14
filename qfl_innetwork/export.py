"""
qfl_innetwork.export  —  EXPORT CSV
===================================
Exporta os dados dos experimentos em CSVs tidy (formato longo), cada um com as
colunas `modelo` e `agregador`, para você CONCATENAR resultados de diferentes
modelos/estratégias e comparar depois (em pandas, Excel, etc.).

Arquivos gerados em <outdir>/csv/:
  rede.csv                  — caracterização da rede por nó
  acuracia_final.csv        — acurácia, precisão, revocação, F1 e AUC por seed e método
                              (centralizado, federado ideal/quântico, clássico)
  convergencia.csv          — acurácia por rodada, seed e método
  erro_por_no.csv           — estatísticas do erro de recuperação por nó
  robustez.csv              — acurácia vs fidelidade (média ± desvio)
  heatmap.csv               — acurácia por (fidelidade, shots)
  resumo.csv                — médias finais + teste estatístico
  avaliacao_por_no.csv      — acurácia/F1 do modelo global no teste de cada nó

Se cfg.CENARIO estiver preenchido, todo CSV ganha também as colunas `cenario` e
`n_nos`, para comparar execuções com tamanhos de rede diferentes.
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd


def _medias_metricas(d):
    """Colunas extras do resumo: acurácia clássica e F1/AUC médios por método."""
    if not d.get("metricas"):
        return {}
    m = pd.DataFrame(d["metricas"]).groupby("metodo")[["acuracia", "f1", "auc"]].mean()
    out = {}
    if "classico_logreg" in m.index:
        out["acc_classico_logreg"] = float(m.loc["classico_logreg", "acuracia"])
    for met in m.index:
        out[f"f1_{met}"] = float(m.loc[met, "f1"])
        out[f"auc_{met}"] = float(m.loc[met, "auc"])
    return out


def exportar_csv(d, cfg, teste):
    outdir = os.path.join(cfg.OUTDIR, "csv")
    os.makedirs(outdir, exist_ok=True)
    M, A = d["modelo"], d["agregador"]

    cenario = getattr(cfg, "CENARIO", "")
    n_nos = len(d["rede"])

    def save(df, nome):
        df.insert(0, "modelo", M); df.insert(1, "agregador", A)
        if cenario:
            df.insert(0, "cenario", cenario); df.insert(1, "n_nos", n_nos)
        path = os.path.join(outdir, nome)
        df.to_csv(path, index=False)
        return path

    # rede por nó
    base = ("no", "local", "dist", "fid", "lat", "p", "shots", "perdidos")
    extras = [k for r in d["rede"] for k in r if k not in base]
    extras = list(dict.fromkeys(extras))          # mantém a ordem, sem repetir
    save(pd.DataFrame([{"no_num": k + 1, **{c: r.get(c) for c in (*base, *extras)}}
                       for k, r in enumerate(d["rede"])]), "rede.csv")   # no_num = "Nó k" dos gráficos

    # acurácia final + métricas (formato longo: seed × método)
    if d.get("metricas"):
        save(pd.DataFrame(d["metricas"]), "acuracia_final.csv")
    else:
        linhas = []
        for s in range(len(d["final_q"])):
            linhas += [
                {"seed": s, "metodo": "centralizado",   "acuracia": d["final_cent"][s]},
                {"seed": s, "metodo": "federado_ideal",  "acuracia": d["final_id"][s]},
                {"seed": s, "metodo": "federado_quantico","acuracia": d["final_q"][s]},
            ]
        save(pd.DataFrame(linhas), "acuracia_final.csv")

    # avaliação por nó: modelo global nos dados de teste de cada nó
    if d.get("por_no"):
        pn = pd.DataFrame(d["por_no"])
        info = pd.DataFrame([{"no": r["no"], "no_num": k + 1, "dist": r.get("dist"), "fid": r.get("fid")}
                             for k, r in enumerate(d["rede"])])
        save(pn.merge(info, on="no", how="left"), "avaliacao_por_no.csv")

    # convergência (seed × rodada × método)
    linhas = []
    for met, arr in [("ideal", d["conv_id"]), ("quantico", d["conv_q"])]:
        for s in range(arr.shape[0]):
            for r in range(arr.shape[1]):
                linhas.append({"seed": s, "rodada": r + 1,
                               "metodo": met, "acuracia": float(arr[s, r])})
    save(pd.DataFrame(linhas), "convergencia.csv")

    # erro por nó (estatísticas da distribuição)
    linhas = []
    for k, r in enumerate(d["rede"]):
        e = np.array(d["erros"][r["no"]])
        linhas.append({"no": r["no"], "no_num": k + 1, "fidelidade": r["fid"],
                       "erro_medio": e.mean(), "erro_std": e.std(),
                       "erro_mediana": np.median(e),
                       "erro_p25": np.percentile(e, 25),
                       "erro_p75": np.percentile(e, 75), "n": len(e)})
    save(pd.DataFrame(linhas), "erro_por_no.csv")

    # robustez
    save(pd.DataFrame({"fidelidade": d["rob_fid"],
                       "shots": d.get("rob_shots", [None] * len(d["rob_fid"])),
                       "acuracia_media": d["rob_mean"],
                       "acuracia_std": d["rob_std"]}), "robustez.csv")

    # heatmap (longo)
    linhas = []
    for i, fid in enumerate(d["fids_h"]):
        for j, sh in enumerate(d["shots_h"]):
            linhas.append({"fidelidade": fid, "shots": sh,
                           "acuracia": float(d["H"][i, j])})
    save(pd.DataFrame(linhas), "heatmap.csv")

    # resumo + teste estatístico
    save(pd.DataFrame([{
        "acc_centralizado": float(np.mean(d["final_cent"])),
        "acc_fed_ideal":    float(np.mean(d["final_id"])),
        "acc_fed_quantico": float(np.mean(d["final_q"])),
        **_medias_metricas(d),
        "delta_ideal_menos_quantico": teste["delta"],
        "t_pareado": teste["t"], "n_seeds": teste["n"],
    }]), "resumo.csv")

    return outdir
