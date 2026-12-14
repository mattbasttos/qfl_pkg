"""
qfl_innetwork.analysis  —  TESTE ESTATÍSTICO E MÉTRICAS
=======================================================
Teste t pareado entre a acurácia final ideal e a quântica (entre seeds) e
métricas de classificação (acurácia, precisão, revocação, F1, AUC).
"""

from __future__ import annotations
import numpy as np


def teste_estatistico(d):
    qi = np.array(d["final_q"]); idl = np.array(d["final_id"])
    dif = idl - qi
    n = len(dif)
    media = float(np.mean(dif))
    sd = float(np.std(dif, ddof=1)) if n > 1 else 0.0
    t = media / (sd / np.sqrt(n)) if (sd > 0 and n > 1) else 0.0
    return {"delta": media, "t": t, "n": n,
            "acc_cent": float(np.mean(d["final_cent"])),
            "acc_ideal": float(np.mean(d["final_id"])),
            "acc_quant": float(np.mean(d["final_q"]))}


# ════════════════════════════════════════════════════════════════════════════
#  MÉTRICAS DE CLASSIFICAÇÃO (classe positiva = +1, ex.: "houve foco")
# ════════════════════════════════════════════════════════════════════════════
def auc(y, escore):
    """Área sob a curva ROC (estatística de Mann–Whitney, com empates)."""
    import pandas as pd
    y = np.asarray(y); pos = y > 0
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(np.asarray(escore, float)).rank(method="average").values
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metricas(y, escore):
    """Acurácia, precisão, revocação, F1 (classe +1) e AUC a partir do escore contínuo."""
    y = np.asarray(y)
    pred = np.where(np.asarray(escore) > 0, 1.0, -1.0)
    vp = float(np.sum((pred > 0) & (y > 0)))
    fp = float(np.sum((pred > 0) & (y < 0)))
    fn = float(np.sum((pred < 0) & (y > 0)))
    prec = vp / (vp + fp) if vp + fp else 0.0
    rev = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * prec * rev / (prec + rev) if prec + rev else 0.0
    return dict(acuracia=float(np.mean(pred == y)), precisao=prec, revocacao=rev,
                f1=f1, auc=auc(y, escore))


def resumo_metricas(d):
    """Média das métricas por método, entre seeds (None se não houver métricas)."""
    if not d.get("metricas"):
        return None
    import pandas as pd
    m = pd.DataFrame(d["metricas"])
    return m.groupby("metodo")[["acuracia", "precisao", "revocacao", "f1", "auc"]].mean()


# ── legendas para o terminal (os gráficos mostram só "Nó k") ─────────────────
def legenda_nos(rede, fonte=None, perdidos_de=None):
    """Tabela Nó k ↔ site ↔ estação do INMET, com distância e fidelidade."""
    import pandas as pd
    est = None
    if fonte is not None and getattr(fonte, "nome", "") == "reais":
        est = fonte.estacoes.set_index("estacao")
    dist_est = getattr(fonte, "dist_no_estacao", None) or []
    linhas = []
    for k, r in enumerate(rede):
        l = {"nó": f"Nó {k + 1}", "site": r["no"], "fibra_km": round(r["dist"], 3),
             "F": round(r["fid"], 3), "shots": r.get("shots")}
        if perdidos_de:
            l["perdidos"] = f"{r.get('perdidos', 0)}/{perdidos_de}"
        if est is not None:
            c = fonte.estacao_do_no(k)
            l["estação"] = f"{c} {str(est.loc[c, 'nome']).title()}/{est.loc[c, 'uf']}"
            if k < len(dist_est):
                l["nó→estação_km"] = round(dist_est[k], 1)
        linhas.append(l)
    return pd.DataFrame(linhas).to_string(index=False)


def tabela_por_no(d):
    """Acurácia média do modelo global no teste de cada nó (ideal × quântico)."""
    import pandas as pd
    if not d.get("por_no"):
        return None
    pn = pd.DataFrame(d["por_no"])
    t = pn.pivot_table(index="no", columns="metodo", values="acuracia", aggfunc="mean")
    t = t.reindex(d["nomes"])
    fid = {r["no"]: r["fid"] for r in d["rede"]}
    out = pd.DataFrame({"nó": [f"Nó {k + 1}" for k in range(len(t))], "site": t.index,
                        "F": [round(fid[n], 3) for n in t.index],
                        "acc_ideal": t.get("federado_ideal").round(3).values,
                        "acc_quântico": t.get("federado_quantico").round(3).values})
    return out.to_string(index=False)
