"""
qfl_innetwork.topologia_kmz  —  TOPOLOGIA REAL A PARTIR DE UM KMZ/KML
=====================================================================
Lê o projeto de fibra de uma rede metropolitana (ex.: MetroBel/RNP em Belém),
monta o GRAFO FÍSICO da fibra e calcula, para cada site, a DISTÂNCIA REAL DE
FIBRA até o hub (caminho mais curto seguindo os cabos, não a linha reta).

Como o grafo é montado
----------------------
1. Cada cabo (LineString) vira uma cadeia de arestas entre seus vértices, com
   peso = comprimento geodésico do trecho (Haversine). Esse comprimento bate com
   a "Distância total (m)" informada no próprio KMZ (diferença < 0,5 %).
2. Vértices coincidentes (< 3 m) de cabos diferentes são unidos (emenda/derivação).
3. Muitos cabos de acesso ("última milha") terminam perto do backbone, mas não
   exatamente sobre ele. Cada ponta solta é ligada ao ponto mais próximo de
   outro cabo, se estiver a até `tolerancia_m` metros; a "ponte" entra no grafo
   com o próprio comprimento do vão (estimativa conservadora: soma fibra).
4. Cada site é encaixado no vértice de cabo mais próximo (até 10 m).
5. Dijkstra a partir do hub dá a distância de fibra até cada site.

Grupos de cabos (podem ser excluídos)
-------------------------------------
  "Licitação"    rotas propostas em licitação (não instaladas)  → excluídas por padrão
  "Anel Governo" anel da PRODEPA (fibra existente)
  "PTT"          enlaces de troca de tráfego (FAEPA, ProntoNet, GEPa, RNP)
  "Coqueiro"     ramal Colégio Intelectual–UFPA / IFPA-Ananindeua
  "MetroBel"     backbone, radial Ananindeua, acessos e expansões do PoP-PA

Uso
---
    from qfl_innetwork.topologia_kmz import carregar_topologia_kmz
    topo = carregar_topologia_kmz("dados/Backbone_MetroBelem_1.kmz")
    cfg  = Config(TOPOLOGIA=topo.para_config(), ...)

Só usa a biblioteca padrão (zipfile, xml, heapq): nada novo para instalar.
"""

from __future__ import annotations

import heapq
import os
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field

_NS = {"k": "http://www.opengis.net/kml/2.2"}
_R_TERRA_M = 6_371_008.8


# ════════════════════════════════════════════════════════════════════════════
#  GEOMETRIA
# ════════════════════════════════════════════════════════════════════════════
def haversine_m(a, b):
    """Distância geodésica (m) entre dois pontos (lon, lat)."""
    lo1, la1 = a
    lo2, la2 = b
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * _R_TERRA_M * math.asin(math.sqrt(h))


def _xy(p, lat0):
    """Projeção local equiretangular (m) — suficiente na escala de uma cidade."""
    return (math.radians(p[0]) * _R_TERRA_M * math.cos(math.radians(lat0)),
            math.radians(p[1]) * _R_TERRA_M)


def _proj_segmento(p, a, b):
    """Distância (m) de p ao segmento ab e fração t ∈ [0, 1] do ponto projetado."""
    P, A, B = _xy(p, p[1]), _xy(a, p[1]), _xy(b, p[1])
    dx, dy = B[0] - A[0], B[1] - A[1]
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((P[0] - A[0]) * dx + (P[1] - A[1]) * dy) / L2))
    return math.hypot(P[0] - (A[0] + t * dx), P[1] - (A[1] + t * dy)), t


# ════════════════════════════════════════════════════════════════════════════
#  LEITURA DO KMZ/KML
# ════════════════════════════════════════════════════════════════════════════
def _raiz_kml(caminho):
    if str(caminho).lower().endswith(".kmz"):
        with zipfile.ZipFile(caminho) as z:
            nome = next(n for n in z.namelist() if n.lower().endswith(".kml"))
            return ET.fromstring(z.read(nome))
    return ET.parse(caminho).getroot()


def _texto(el, tag):
    e = el.find(f"k:{tag}", _NS)
    return (e.text or "").strip() if e is not None else ""


def _coords(el):
    txt = el.find(".//k:coordinates", _NS).text.split()
    return [tuple(map(float, c.split(",")))[:2] for c in txt]


def _metadados(el):
    """Campos 'Rota:', 'Distância total (m):' etc. da descrição (HTML dentro do KML)."""
    d = el.find("k:description", _NS)
    if d is None:
        return {}
    bruto = ET.tostring(d, encoding="unicode").replace("&lt;", "<").replace("&gt;", ">")
    bruto = re.sub(r"<(/?)(?:\w+:)?(\w+)[^>]*>", r"<\1\2>", bruto)   # remove namespaces
    return {k.strip(): v.strip()
            for k, v in re.findall(r"<b>([^<]+?):</b>\s*([^<]*)</p>", bruto)}


def _grupo_do_cabo(pasta):
    if "Licita" in pasta:
        return "Licitação"
    if "Anel Governo" in pasta:
        return "Anel Governo"
    if "Enlaces" in pasta or "ProntoNET" in pasta:
        return "PTT"
    if "Anel_Coqueiro" in pasta:
        return "Coqueiro"
    if "MetroBel" in pasta or "Metrobel" in pasta or "BackBone" in pasta:
        return "MetroBel"
    return "Rede"            # qualquer outra rede: grupo genérico


def _categoria_do_site(pasta, nome):
    if nome.startswith("POP/"):
        return "PoP (hub)"
    if "Instituições Privadas" in pasta:
        return "Instituição privada"
    if "Sites Aporte RNP" in pasta:
        return "Instituição RNP"
    if "PIXes" in pasta or "ProntoNET" in pasta:
        return "PTT/Provedor"
    ultima = [p for p in pasta.split(" / ") if p.strip()]
    return ultima[-1][:30] if ultima else "Site"     # outras redes: nome da pasta


# Rótulos curtos para gráficos (o nome completo fica na coluna `local`)
_ABREV = [
    (" - ", "-"), ("Unidade ", ""), ("CESUPA-", "CESUPA "), ("Campus ", "C"),
    ("Parque Zoobotânico", "Parque"), ("Hospital ", "H."), ("Escola de ", "E."),
    ("Memorial / CMA", "CMA"), (" [GEPa.]", ""), ("LAB. DERMATO", "Dermato"),
    ("Alm. Barroso", "Barroso"), ("Oliveira Belo", "O.Belo"),
    ("José Malcher", "J.Malcher"), ("Alcindo Cacela", "A.Cacela"),
    ("Senador Lemos", "S.Lemos"), ("Ananindeua", "Anan."), ("Pesquisa", "Pesq"),
    ("Metropolitano", "Metrop."), ("Habilidades", "Habilid."), ("Planetário", "Planet."),
]


def rotulo_curto(nome):
    s = nome.strip()
    for a, b in _ABREV:
        s = s.replace(a, b)
    return s.replace(" ", "")[:16]


# ════════════════════════════════════════════════════════════════════════════
#  ESTRUTURAS DE SAÍDA
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class NoFibra:
    rotulo: str            # rótulo curto (gráficos)
    nome: str              # nome completo do site no KMZ
    categoria: str         # Instituição RNP / privada / PTT/Provedor
    lat: float
    lon: float
    dist_km: float         # distância de FIBRA até o hub (caminho mais curto)
    dist_reta_km: float    # distância em linha reta até o hub (referência)
    n_emendas: int         # caixas de emenda no caminho
    n_pontes: int          # vãos entre acesso e backbone completados pelo encaixe
    rota: str              # trechos percorridos (campo "Rota" do KMZ)

    @property
    def fator_rota(self):
        """Quanto o traçado da fibra é mais longo que a linha reta."""
        return self.dist_km / self.dist_reta_km if self.dist_reta_km > 0 else 1.0


@dataclass
class TopologiaFibra:
    hub: dict
    nos: list                                  # list[NoFibra], ordenado por distância
    excluidos: list                            # list[dict(nome, motivo)]
    cabos: list = field(default_factory=list)  # geometria p/ o mapa
    grupos_excluidos: tuple = ()
    tolerancia_m: float = 300.0

    def para_config(self):
        """Lista no formato de Config.TOPOLOGIA: (rótulo, local, dist_km, n_emendas)."""
        return [(n.rotulo, n.nome, round(n.dist_km, 4), n.n_emendas) for n in self.nos]

    def filtrar(self, categorias=None, max_km=None):
        """Nova topologia só com as categorias e/ou distância máxima pedidas."""
        nos = [n for n in self.nos
               if (categorias is None or n.categoria in categorias)
               and (max_km is None or n.dist_km <= max_km)]
        return TopologiaFibra(self.hub, nos, self.excluidos, self.cabos,
                              self.grupos_excluidos, self.tolerancia_m)

    def mais_proximos(self, n):
        """Nova topologia com os `n` nós de menor distância de fibra até o hub."""
        return TopologiaFibra(self.hub, self.nos[:n], self.excluidos, self.cabos,
                              self.grupos_excluidos, self.tolerancia_m)

    def tabela(self):
        """Linhas (dict) prontas para pandas/CSV, incluindo os sites excluídos."""
        linhas = [dict(no_num=k + 1, rotulo=n.rotulo, local=n.nome, categoria=n.categoria,
                       lat=n.lat, lon=n.lon, dist_fibra_km=round(n.dist_km, 4),
                       dist_reta_km=round(n.dist_reta_km, 4),
                       fator_rota=round(n.fator_rota, 3), n_emendas=n.n_emendas,
                       n_pontes=n.n_pontes, rota=n.rota, incluido=True, motivo="")
                  for k, n in enumerate(self.nos)]
        linhas += [dict(no_num=None, rotulo="", local=e["nome"], categoria=e.get("categoria", ""),
                        lat=e.get("lat"), lon=e.get("lon"), incluido=False,
                        motivo=e["motivo"]) for e in self.excluidos]
        return linhas


# ════════════════════════════════════════════════════════════════════════════
#  CONSTRUÇÃO DO GRAFO E DISTÂNCIAS
# ════════════════════════════════════════════════════════════════════════════
_PADRAO_CAIXA = re.compile(r"caixa|emenda|\bceo\b|\bcto\b|poste|splice|reserva", re.I)


def _e_site(estilo, nome, pasta, tem_estilo_site, padrao_site):
    """Decide se um ponto do KMZ é um site (nó) ou um elemento de planta (caixa, poste...)."""
    if padrao_site:                                   # regra explícita do usuário
        return bool(re.search(padrao_site, f"{estilo} {nome} {pasta}", re.I))
    if tem_estilo_site:                               # convenção da MetroBel: estilo "#site..."
        return estilo.startswith("#site")
    return not _PADRAO_CAIXA.search(f"{estilo} {nome}")   # genérico: tudo que não é caixa


def carregar_topologia_kmz(caminho, hub="POP/PA - BackBone",
                           excluir_grupos=("Licitação",), tolerancia_m=300.0,
                           raio_emenda_m=15.0, padrao_site=None):
    """
    Lê um KMZ/KML de projeto de fibra e devolve uma TopologiaFibra com a
    distância de fibra de cada site até o `hub` (nome do site, ou prefixo do nome).

    Serve para qualquer rede: pontos (Point) são sites, exceto caixas de emenda,
    postes etc.; linhas (LineString) são cabos. `excluir_grupos` remove cabos cuja
    pasta ou grupo contenha um dos textos (ex.: rotas de licitação). `padrao_site`
    (expressão regular sobre estilo, nome e pasta) força quais pontos são sites.
    """
    raiz = _raiz_kml(caminho)

    # ── 1. coleta placemarks com a pasta de origem ──
    pontos, cabos = [], []

    def percorre(el, pasta):
        for ch in el:
            tag = ch.tag.split("}")[1]
            if tag == "Folder":
                percorre(ch, pasta + [_texto(ch, "name")])
            elif tag == "Placemark":
                caminho_pasta = " / ".join(pasta)
                estilo, nome = _texto(ch, "styleUrl"), _texto(ch, "name").strip()
                if ch.find(".//k:Point", _NS) is not None:
                    pontos.append(dict(nome=nome, c=_coords(ch)[0], pasta=caminho_pasta,
                                       estilo=estilo))
                elif ch.find(".//k:LineString", _NS) is not None:
                    m = _metadados(ch)
                    cabos.append(dict(nome=nome, c=_coords(ch), pasta=caminho_pasta,
                                      grupo=_grupo_do_cabo(caminho_pasta),
                                      rota=m.get("Rota", "").replace("  ", " → "),
                                      designacao=m.get("Designação", "")))

    percorre(raiz.find("k:Document", _NS), [])
    tem_estilo_site = any(p["estilo"].startswith("#site") for p in pontos)
    sites, caixas = [], []
    for p in pontos:
        (sites if _e_site(p["estilo"], p["nome"], p["pasta"], tem_estilo_site, padrao_site)
         else caixas).append(p)

    def excluido(c):
        alvo = f"{c['grupo']} / {c['pasta']}".lower()
        return any(g.lower() in alvo for g in excluir_grupos)

    for c in cabos:
        c["excluido"] = excluido(c)
    ativos = [c for c in cabos if not c["excluido"]]
    if not ativos:
        raise ValueError("Nenhum cabo (LineString) sobrou no KMZ após as exclusões.")

    # ── 2. vértices e arestas ──
    V, idx = [], {}

    def vid(c):
        k = (round(c[0], 7), round(c[1], 7))
        if k not in idx:
            idx[k] = len(V)
            V.append(c)
        return idx[k]

    adj = defaultdict(dict)          # adj[u][v] = (peso_m, id_cabo ou -1 p/ ponte)

    def liga(a, b, w, cabo):
        if a != b and w < adj[a].get(b, (math.inf,))[0]:
            adj[a][b] = (w, cabo)
            adj[b][a] = (w, cabo)

    segmentos = []                   # (id_cabo, va, vb)
    for ci, cabo in enumerate(ativos):
        ids = [vid(p) for p in cabo["c"]]
        for i in range(len(ids) - 1):
            liga(ids[i], ids[i + 1], haversine_m(cabo["c"][i], cabo["c"][i + 1]), ci)
            segmentos.append((ci, ids[i], ids[i + 1]))

    # vértices quase coincidentes (< 3 m) → mesma junção
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            d = haversine_m(V[i], V[j])
            if d < 3.0:
                liga(i, j, d, -2)

    # pontas soltas → ponto mais próximo de outro cabo (até tolerancia_m)
    for ci, cabo in enumerate(ativos):
        for ponta in (cabo["c"][0], cabo["c"][-1]):
            melhor = (math.inf, None)
            for (cj, va, vb) in segmentos:
                if cj == ci:
                    continue
                d, t = _proj_segmento(ponta, V[va], V[vb])
                if d < melhor[0]:
                    melhor = (d, (cj, va, vb, t))
            d, alvo = melhor
            if alvo is None or d > tolerancia_m:
                continue
            cj, va, vb, t = alvo
            q = (V[va][0] + t * (V[vb][0] - V[va][0]), V[va][1] + t * (V[vb][1] - V[va][1]))
            qid = vid(q)
            liga(va, qid, haversine_m(V[va], q), cj)
            liga(qid, vb, haversine_m(q, V[vb]), cj)
            liga(vid(ponta), qid, d, -1 if d > 0.5 else -2)

    # ── 3. sites: encaixe no vértice mais próximo (≤ 10 m) e deduplicação ──
    def vertice_do_site(c):
        j = min(range(len(V)), key=lambda i: haversine_m(V[i], c))
        return j if haversine_m(V[j], c) <= 10.0 else None

    hub_site = next((s for s in sites if s["nome"].startswith(hub)), None)
    if hub_site is None:
        hub_site = next((s for s in sites if hub.lower() in s["nome"].lower()), None)
    if hub_site is None:
        exemplos = ", ".join(repr(s["nome"]) for s in sites[:8])
        raise ValueError(f"Hub '{hub}' não encontrado entre os {len(sites)} sites do KMZ. "
                         f"Use --hub com o nome (ou parte do nome) de um deles, ex.: {exemplos}")
    h = vertice_do_site(hub_site["c"])

    # Dijkstra a partir do hub
    dist, pred = {h: 0.0}, {}
    fila = [(0.0, h)]
    while fila:
        d, u = heapq.heappop(fila)
        if d > dist[u]:
            continue
        for v, (w, _) in adj[u].items():
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v], pred[v] = nd, u
                heapq.heappush(fila, (nd, v))

    nos, excluidos, vistos, usados = [], [], {}, set()
    for s in sites:
        cat = _categoria_do_site(s["pasta"], s["nome"])
        base = dict(nome=s["nome"], categoria=cat, lon=s["c"][0], lat=s["c"][1])
        if s is hub_site:
            continue
        v = vertice_do_site(s["c"])
        if v is not None and v in vistos:
            excluidos.append({**base, "motivo": f"duplicado de '{vistos[v]}'"})
            continue
        if v is None or v not in dist:
            excluidos.append({**base, "motivo": "sem fibra instalada até o hub "
                                                "(só ligado por rota excluída ou cabo ausente)"})
            continue
        vistos[v] = s["nome"]

        # caminho: trechos, pontes e emendas
        caminho, u = [v], v
        while u != h:
            u = pred[u]
            caminho.append(u)
        trechos, n_pontes = [], 0
        for a, b in zip(caminho, caminho[1:]):
            cabo_id = adj[a][b][1]
            if cabo_id == -1:
                n_pontes += 1
            elif cabo_id >= 0:
                r = ativos[cabo_id]["rota"] or ativos[cabo_id]["nome"]
                if not trechos or trechos[-1] != r:
                    trechos.append(r)
        n_emendas = sum(
            1 for cx in caixas
            if any(_proj_segmento(cx["c"], V[a], V[b])[0] <= raio_emenda_m
                   for a, b in zip(caminho, caminho[1:])))

        rot = rotulo_curto(s["nome"])
        while rot in usados:
            rot += "'"
        usados.add(rot)
        nos.append(NoFibra(rotulo=rot, nome=s["nome"], categoria=cat,
                           lat=s["c"][1], lon=s["c"][0],
                           dist_km=max(dist[v], 1.0) / 1000.0,   # mínimo de 1 m
                           dist_reta_km=haversine_m(hub_site["c"], s["c"]) / 1000.0,
                           n_emendas=n_emendas, n_pontes=n_pontes,
                           rota=" | ".join(reversed(trechos))))

    nos.sort(key=lambda n: n.dist_km)
    geometria = [dict(nome=c["nome"], grupo=c["grupo"], coords=c["c"],
                      incluido=not c["excluido"],
                      backbone=c["designacao"] == "Backbone" or "BackBone" in c["nome"]
                      or "Radial" in c["nome"])
                 for c in cabos]
    return TopologiaFibra(hub=dict(nome=hub_site["nome"], lon=hub_site["c"][0],
                                   lat=hub_site["c"][1]),
                          nos=nos, excluidos=excluidos, cabos=geometria,
                          grupos_excluidos=tuple(excluir_grupos),
                          tolerancia_m=tolerancia_m)


# ════════════════════════════════════════════════════════════════════════════
#  TOPOLOGIA A PARTIR DE CSV (qualquer rede, sem KMZ)
# ════════════════════════════════════════════════════════════════════════════
FATOR_ROTA_PADRAO = 1.77     # fibra / linha reta: mediana medida na MetroBel (49 nós)


def _sim(v):
    return str(v).strip().lower() in ("1", "true", "sim", "s", "yes", "y", "x", "hub")


def carregar_topologia_csv(caminho_nos, caminho_enlaces=None, hub=None,
                           fator_rota=FATOR_ROTA_PADRAO):
    """
    Topologia de qualquer rede descrita em CSV.

    nos.csv (obrigatório) — uma linha por nó:
        nome, lat, lon               obrigatórias
        rotulo                       opcional (rótulo curto dos gráficos)
        categoria                    opcional
        hub                          opcional (1/sim na linha do hub; ou use --hub)
        dist_km                      opcional: distância de FIBRA até o hub, se você já sabe

    enlaces.csv (opcional) — uma linha por enlace de fibra entre dois nós:
        origem, destino              nome ou rótulo dos nós
        km                           opcional; sem ele, usa linha reta × fator_rota

    Distância de cada nó até o hub, em ordem de prioridade:
      1. coluna dist_km do nós.csv;
      2. caminho mais curto pelos enlaces (Dijkstra), se houver enlaces.csv;
      3. linha reta × fator_rota (estrela: cada nó ligado direto ao hub).
    """
    import pandas as pd
    nos = pd.read_csv(caminho_nos, sep=None, engine="python")
    nos.columns = [c.strip().lower() for c in nos.columns]
    for col in ("nome", "lat", "lon"):
        if col not in nos.columns:
            raise ValueError(f"{caminho_nos}: falta a coluna '{col}' (precisa de nome, lat, lon).")
    nos["nome"] = nos["nome"].astype(str).str.strip()
    if "rotulo" not in nos.columns:
        nos["rotulo"] = nos["nome"].map(rotulo_curto)
    nos["rotulo"] = nos["rotulo"].astype(str).str.strip()

    # hub
    if hub:
        alvo = nos[nos.nome.str.lower().str.startswith(hub.lower())
                   | (nos.rotulo.str.lower() == hub.lower())]
    elif "hub" in nos.columns:
        alvo = nos[nos["hub"].map(_sim)]
    else:
        alvo = nos.iloc[0:0]
    if len(alvo) != 1:
        raise ValueError(f"Indique exatamente um hub (coluna 'hub' no {caminho_nos} ou --hub). "
                         f"Encontrados: {len(alvo)}.")
    h = alvo.iloc[0]
    pos = {r.nome: (r.lon, r.lat) for r in nos.itertuples()}
    pos.update({r.rotulo: (r.lon, r.lat) for r in nos.itertuples()})
    nome_de = {r.rotulo: r.nome for r in nos.itertuples()}
    nome_de.update({r.nome: r.nome for r in nos.itertuples()})

    dist, caminho, cabos = {}, {}, []
    if caminho_enlaces:
        en = pd.read_csv(caminho_enlaces, sep=None, engine="python")
        en.columns = [c.strip().lower() for c in en.columns]
        adj = defaultdict(dict)
        for r in en.itertuples():
            a, b = nome_de.get(str(r.origem).strip()), nome_de.get(str(r.destino).strip())
            if a is None or b is None:
                raise ValueError(f"{caminho_enlaces}: enlace com nó desconhecido: {r.origem} – {r.destino}")
            km = getattr(r, "km", float("nan"))
            if km is None or (isinstance(km, float) and math.isnan(km)):
                km = haversine_m(pos[a], pos[b]) / 1000.0 * fator_rota
            adj[a][b] = adj[b][a] = float(km)
            cabos.append(dict(nome=f"{a} – {b}", grupo="Rede", coords=[pos[a], pos[b]],
                              incluido=True, backbone=True))
        dist, prev, fila = {h.nome: 0.0}, {}, [(0.0, h.nome)]
        while fila:
            d, u = heapq.heappop(fila)
            if d > dist[u]:
                continue
            for v, w in adj[u].items():
                if d + w < dist.get(v, math.inf):
                    dist[v], prev[v] = d + w, u
                    heapq.heappush(fila, (d + w, v))
        for v in dist:
            seq, u = [v], v
            while u != h.nome:
                u = prev[u]
                seq.append(u)
            caminho[v] = " → ".join(reversed(seq))

    lista, excluidos, usados = [], [], set()
    for r in nos.itertuples():
        if r.nome == h.nome:
            continue
        reta = haversine_m((h.lon, h.lat), (r.lon, r.lat)) / 1000.0
        if "dist_km" in nos.columns and not pd.isna(getattr(r, "dist_km")):
            d, rota = float(r.dist_km), "dist_km informada"
        elif caminho_enlaces:
            if r.nome not in dist:
                excluidos.append(dict(nome=r.nome, lat=r.lat, lon=r.lon,
                                      categoria=getattr(r, "categoria", ""),
                                      motivo="sem enlace até o hub"))
                continue
            d, rota = dist[r.nome], caminho[r.nome]
        else:
            d, rota = reta * fator_rota, f"linha reta × {fator_rota:g}"
            cabos.append(dict(nome=r.nome, grupo="Rede", coords=[(h.lon, h.lat), (r.lon, r.lat)],
                              incluido=True, backbone=False))
        rot = r.rotulo
        while rot in usados:
            rot += "'"
        usados.add(rot)
        lista.append(NoFibra(rotulo=rot, nome=r.nome,
                             categoria=str(getattr(r, "categoria", "Site") or "Site"),
                             lat=float(r.lat), lon=float(r.lon), dist_km=max(d, 0.001),
                             dist_reta_km=reta, n_emendas=0, n_pontes=0, rota=rota))
    lista.sort(key=lambda n: n.dist_km)
    return TopologiaFibra(hub=dict(nome=h.nome, lon=float(h.lon), lat=float(h.lat)),
                          nos=lista, excluidos=excluidos, cabos=cabos)


def carregar_topologia(caminho, hub=None, enlaces=None, fator_rota=FATOR_ROTA_PADRAO,
                       excluir_grupos=("Licitação",), tolerancia_m=300.0, padrao_site=None):
    """Escolhe o leitor pela extensão: .kmz/.kml (projeto de fibra) ou .csv (nós)."""
    ext = os.path.splitext(str(caminho))[1].lower()
    if ext in (".kmz", ".kml"):
        if not hub:
            raise ValueError("Para KMZ/KML, informe o hub com --hub (nome do site).")
        return carregar_topologia_kmz(caminho, hub=hub, excluir_grupos=excluir_grupos,
                                      tolerancia_m=tolerancia_m, padrao_site=padrao_site)
    if ext == ".csv":
        return carregar_topologia_csv(caminho, enlaces, hub=hub, fator_rota=fator_rota)
    raise ValueError(f"Formato de topologia não reconhecido: {caminho} (use .kmz, .kml ou .csv)")
