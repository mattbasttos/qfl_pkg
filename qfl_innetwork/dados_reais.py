"""
qfl_innetwork.dados_reais  —  DADOS AMBIENTAIS REAIS (INMET + INPE)
===================================================================
Monta uma base diária REAL para o QFL a partir de dois repositórios públicos:

  • INMET — estações meteorológicas automáticas (dados horários):
      https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip
  • INPE, Programa Queimadas — focos de queimada do satélite de referência:
      https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_sat_ref/focos_br_ref_{ano}.zip

Tarefa de classificação
-----------------------
Para cada estação e cada dia D (horário local, UTC−3):
  entradas (padrão, 4 → 4 qubits), inspiradas no Risco de Fogo do INPE
  (Setzer & Sismanoglu), que usa dias sem chuva, T máxima e UR mínima:
    tmax            temperatura máxima do dia (°C)
    ur_min          umidade relativa mínima do dia (%)
    dias_sem_chuva  dias consecutivos com chuva < 1 mm até D
    vento           velocidade média do vento no dia (m/s)
  rótulo:
    +1 se houver pelo menos um foco de queimada a até `raio_km` da estação
       no dia D + `horizonte` (padrão: dia seguinte → tarefa de PREVISÃO);
    −1 caso contrário.
Outras colunas disponíveis para `--features`: tmin, ur_media, precip,
precip_7d, precip_30d.

Cada nó da rede recebe os dados de UMA estação (a i-ésima mais próxima da
referência, Belém por padrão). Como cada estação tem seu clima e seu regime de
queimadas, a partição é naturalmente não-IID — como numa federação real.

Só usa a biblioteca padrão + numpy + pandas.
"""

from __future__ import annotations

import io
import math
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URL_INMET = "https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip"
URL_INPE = ("https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/"
            "Brasil_sat_ref/focos_br_ref_{ano}.zip")

# Amazônia Legal (padrão para escolher estações)
UFS_AMAZONIA_LEGAL = ("PA", "AP", "AM", "MA", "TO", "RR", "RO", "AC", "MT")
BELEM = (-1.4558, -48.4902)                    # (lat, lon) de referência

FEATURES_PADRAO = ("tmax", "ur_min", "dias_sem_chuva", "vento")
# Faixas físicas fixas para escalar cada entrada em [0, π] (sem vazar estatística
# do conjunto de teste); valores fora da faixa são cortados.
FAIXAS = {
    "tmax": (20.0, 42.0), "tmin": (15.0, 30.0),
    "ur_min": (10.0, 100.0), "ur_media": (30.0, 100.0),
    "dias_sem_chuva": (0.0, 60.0), "vento": (0.0, 8.0),
    "precip": (0.0, 80.0), "precip_7d": (0.0, 250.0), "precip_30d": (0.0, 600.0),
}


# ════════════════════════════════════════════════════════════════════════════
#  DOWNLOAD
# ════════════════════════════════════════════════════════════════════════════
def zip_valido(caminho, verificar_crc=True):
    """True se o arquivo é um zip íntegro (com verificação de CRC de todos os membros)."""
    try:
        with zipfile.ZipFile(caminho) as z:
            return (z.testzip() is None) if verificar_crc else bool(z.namelist())
    except (zipfile.BadZipFile, OSError, EOFError):
        return False


def baixar(url, destino, tentativas=6):
    """
    Baixa `url` para `destino`, com verificação de integridade:
      • confere se chegaram todos os bytes anunciados pelo servidor;
      • confere se o arquivo é um zip válido (CRC de cada membro);
      • se a conexão cair, retoma do ponto onde parou (HTTP Range), quando o
        servidor permite, ou recomeça do zero.
    Arquivo já existente e íntegro não é baixado de novo; existente e corrompido
    (ex.: download interrompido antes desta verificação existir) é baixado de novo.
    """
    nome = os.path.basename(destino)
    if os.path.exists(destino):
        if zip_valido(destino):
            print(f"  já baixado: {nome}")
            return destino
        print(f"  {nome} está incompleto ou corrompido: baixando de novo")
        os.remove(destino)
    os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
    temp = destino + ".parcial"

    for t in range(1, tentativas + 1):
        inicio = os.path.getsize(temp) if os.path.exists(temp) else 0
        cab = {"User-Agent": "Mozilla/5.0 (qfl-innetwork)"}
        if inicio:
            cab["Range"] = f"bytes={inicio}-"
        try:
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers=cab), timeout=120)
            except urllib.error.HTTPError as e:
                if e.code == 416 and inicio and zip_valido(temp):   # já estava completo
                    os.replace(temp, destino)
                    return destino
                raise
            with r:
                if inicio and r.status != 206:                     # servidor ignorou o Range
                    inicio = 0
                restante = int(r.headers.get("Content-Length") or 0)
                total = inicio + restante if restante else 0
                feito, t0 = inicio, time.time()
                with open(temp, "ab" if inicio else "wb") as f:
                    while True:
                        bloco = r.read(1 << 20)
                        if not bloco:
                            break
                        f.write(bloco)
                        feito += len(bloco)
                        pct = f"{100 * feito / total:5.1f}%" if total else ""
                        print(f"\r  baixando {nome}: {feito / 1e6:7.1f} MB {pct}",
                              end="", flush=True)
            if total and feito < total:
                raise IOError(f"conexão encerrada antes do fim ({feito / 1e6:.1f} de "
                              f"{total / 1e6:.1f} MB); retomando")
            if not zip_valido(temp):
                os.remove(temp)                       # não dá para retomar um zip inválido
                raise IOError("o arquivo recebido não é um zip válido; recomeçando")
            os.replace(temp, destino)
            print(f"  ok ({time.time() - t0:.0f}s)")
            return destino
        except Exception as e:                        # rede instável: tenta de novo
            print(f"\n  falha ({t}/{tentativas}) em {nome}: {e}")
            time.sleep(min(30, 3 * t))
    raise RuntimeError(f"Não consegui baixar {url}.\n"
                       f"Baixe pelo navegador e salve como {destino}; depois rode com --sem-baixar.")


def baixar_tudo(anos, pasta):
    """Baixa os zips do INMET e do INPE para os anos pedidos."""
    for ano in anos:
        baixar(URL_INMET.format(ano=ano), os.path.join(pasta, "inmet", f"{ano}.zip"))
        baixar(URL_INPE.format(ano=ano), os.path.join(pasta, "inpe", f"focos_br_ref_{ano}.zip"))


# ════════════════════════════════════════════════════════════════════════════
#  INMET
# ════════════════════════════════════════════════════════════════════════════
def _norm(s):
    """Maiúsculas, sem acento e sem espaços repetidos — para casar nomes de coluna."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip().upper()


# Coluna padronizada ← trecho que identifica a coluna original (após _norm)
_COLUNAS_INMET = [
    ("data", ("DATA",)),
    ("hora", ("HORA",)),
    ("precip", ("PRECIPITACAO TOTAL",)),
    ("temp_max", ("TEMPERATURA MAXIMA NA HORA",)),
    ("temp_min", ("TEMPERATURA MINIMA NA HORA",)),
    ("temp", ("TEMPERATURA DO AR - BULBO SECO",)),
    ("ur_min", ("UMIDADE REL. MIN",)),
    ("ur", ("UMIDADE RELATIVA DO AR",)),
    ("vento", ("VENTO, VELOCIDADE HORARIA",)),
]


def _num(serie):
    """Texto do INMET → número. Vírgula decimal, ',5', '-9999', 'F' e vazio são tratados."""
    s = serie.astype(str).str.strip().str.replace(",", ".", regex=False)
    v = pd.to_numeric(s, errors="coerce")      # aceita ".5" e "-.5"; texto inválido → NaN
    return v.where(v > -9990)                  # -9999 = dado ausente


def ler_metadados_inmet(texto):
    """Lê as 8 linhas de cabeçalho (REGIAO, UF, ESTACAO, CODIGO, LAT, LON, ALT, FUNDACAO)."""
    linhas = texto.splitlines()[:8]
    val = [l.split(";")[1].strip() if ";" in l else "" for l in linhas]
    f = lambda x: float(x.replace(",", ".")) if re.match(r"^-?[\d.,]+$", x or "") else math.nan
    return dict(regiao=val[0], uf=val[1], nome=val[2], codigo=val[3],
                lat=f(val[4]), lon=f(val[5]), altitude=f(val[6]))


def ler_estacao_inmet(texto):
    """CSV horário de uma estação (texto) → (metadados, DataFrame horário padronizado)."""
    meta = ler_metadados_inmet(texto)
    bruto = pd.read_csv(io.StringIO(texto), sep=";", skiprows=8, dtype=str)
    bruto = bruto.loc[:, ~bruto.columns.str.startswith("Unnamed")]
    cols = {}
    for c in bruto.columns:
        n = _norm(c)
        for alvo, chaves in _COLUNAS_INMET:
            if alvo not in cols.values() and any(n.startswith(k) or k in n for k in chaves):
                # "DATA" não pode casar com outras colunas; "HORA" idem
                if alvo in ("data", "hora") and not n.startswith(chaves[0]):
                    continue
                cols[c] = alvo
                break
    df = bruto.rename(columns=cols)
    faltam = {"data", "hora", "precip"} - set(df.columns)
    if faltam:
        raise ValueError(f"Estação {meta['codigo']}: colunas ausentes {faltam}")
    hora = df["hora"].astype(str).str.replace(" UTC", "", regex=False).str.replace(":", "", regex=False)
    hora = hora.str.zfill(4).str[:2]
    data = df["data"].astype(str).str.replace("/", "-", regex=False)
    df["datahora_utc"] = pd.to_datetime(data + " " + hora + ":00", errors="coerce")
    for c in ("precip", "temp_max", "temp_min", "temp", "ur_min", "ur", "vento"):
        if c in df.columns:
            df[c] = _num(df[c])
        else:
            df[c] = np.nan
    return meta, df.dropna(subset=["datahora_utc"])[
        ["datahora_utc", "precip", "temp_max", "temp_min", "temp", "ur_min", "ur", "vento"]]


def diario(horario, min_horas=18, fuso_h=-3):
    """Agrega o horário em valores diários (data local). Dias com poucas horas válidas viram NaN."""
    h = horario.copy()
    h["data"] = (h["datahora_utc"] + pd.Timedelta(hours=fuso_h)).dt.normalize()
    tmax_h = h["temp_max"].fillna(h["temp"])
    tmin_h = h["temp_min"].fillna(h["temp"])
    urmin_h = h["ur_min"].fillna(h["ur"])
    g = h.assign(tmax_h=tmax_h, tmin_h=tmin_h, urmin_h=urmin_h).groupby("data")
    d = pd.DataFrame({
        "tmax": g["tmax_h"].max(), "tmin": g["tmin_h"].min(),
        "ur_min": g["urmin_h"].min(), "ur_media": g["ur"].mean(),
        "precip": g["precip"].sum(min_count=1), "vento": g["vento"].mean(),
        "horas_temp": g["tmax_h"].count(), "horas_chuva": g["precip"].count(),
    })
    for c in ("tmax", "tmin", "ur_min", "ur_media", "vento"):
        d.loc[d["horas_temp"] < min_horas, c] = np.nan
    d.loc[d["horas_chuva"] < min_horas, "precip"] = np.nan
    d = d.asfreq("D")                                   # dias faltantes explícitos
    # dias consecutivos sem chuva (< 1 mm); dia sem medição de chuva interrompe a contagem
    cont, seq = [], 0.0
    for p in d["precip"].values:
        if np.isnan(p):
            seq = np.nan
        elif p < 1.0:
            seq = (0.0 if np.isnan(seq) else seq) + 1.0
        else:
            seq = 0.0
        cont.append(seq)
    d["dias_sem_chuva"] = cont
    d["precip_7d"] = d["precip"].rolling(7, min_periods=6).sum()
    d["precip_30d"] = d["precip"].rolling(30, min_periods=26).sum()
    return d.drop(columns=["horas_temp", "horas_chuva"])


def _membros_inmet(zp):
    return [n for n in zp.namelist()
            if n.upper().endswith(".CSV") and "INMET_" in os.path.basename(n).upper()]


def catalogo_estacoes(zips_inmet):
    """Estações presentes nos zips (código, nome, UF, lat, lon), pela leitura dos cabeçalhos."""
    vistas = {}
    for zpath in zips_inmet:
        with zipfile.ZipFile(zpath) as zp:
            for nome in _membros_inmet(zp):
                with zp.open(nome) as f:
                    cab = f.read(2048).decode("latin-1")
                m = ler_metadados_inmet(cab)
                if m["codigo"] and not math.isnan(m["lat"]):
                    vistas[m["codigo"]] = m
    return pd.DataFrame(vistas.values())


# ════════════════════════════════════════════════════════════════════════════
#  INPE — focos de queimada
# ════════════════════════════════════════════════════════════════════════════
def ler_focos_inpe(zpath, bbox=None, fuso_h=-3):
    """Zip anual de focos (satélite de referência) → DataFrame (lat, lon, data local)."""
    with zipfile.ZipFile(zpath) as zp:
        nome = next(n for n in zp.namelist() if n.lower().endswith(".csv"))
        bruto = zp.read(nome)
    df = pd.read_csv(io.BytesIO(bruto), low_memory=False)
    if df.shape[1] == 1:                                   # arquivo com ';'
        df = pd.read_csv(io.BytesIO(bruto), sep=";", low_memory=False)
    c = {_norm(k): k for k in df.columns}
    pega = lambda *alts: next((c[a] for a in alts if a in c), None)
    clat, clon = pega("LAT", "LATITUDE"), pega("LON", "LONGITUDE")
    cdat = pega("DATA_PAS", "DATA_HORA_GMT", "DATAHORA", "DATA")
    if not (clat and clon and cdat):
        raise ValueError(f"{zpath}: colunas de lat/lon/data não encontradas em {list(df.columns)}")
    f = pd.DataFrame({"lat": pd.to_numeric(df[clat], errors="coerce"),
                      "lon": pd.to_numeric(df[clon], errors="coerce"),
                      "dt": pd.to_datetime(df[cdat], errors="coerce")}).dropna()
    if bbox:
        la0, la1, lo0, lo1 = bbox
        f = f[(f.lat >= la0) & (f.lat <= la1) & (f.lon >= lo0) & (f.lon <= lo1)]
    f["data"] = (f["dt"] + pd.Timedelta(hours=fuso_h)).dt.normalize()
    return f[["lat", "lon", "data"]]


def _dist_km(lat0, lon0, lat, lon):
    p0, p = np.radians(lat0), np.radians(lat)
    a = (np.sin((p - p0) / 2) ** 2
         + np.cos(p0) * np.cos(p) * np.sin(np.radians(lon - lon0) / 2) ** 2)
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def focos_por_dia(focos, lat, lon, raio_km):
    """Nº de focos por dia a até raio_km de (lat, lon)."""
    perto = focos[_dist_km(lat, lon, focos.lat.values, focos.lon.values) <= raio_km]
    return perto.groupby("data").size()


# ════════════════════════════════════════════════════════════════════════════
#  BASE DIÁRIA (o que o QFL consome)
# ════════════════════════════════════════════════════════════════════════════
def preparar_base(anos, pasta, saida, n_estacoes=60, ufs=UFS_AMAZONIA_LEGAL,
                  referencia=BELEM, raio_km=25.0, horizonte=1, estacoes=None,
                  pontos_extra=None, k_por_ponto=2):
    """
    Lê os zips já baixados em `pasta` e grava a base diária em `saida` (CSV).

    Estações escolhidas: as `n_estacoes` mais próximas da `referência` (ex.: o hub
    da topologia) e, se `pontos_extra` for dado (ex.: coordenadas dos nós), também
    as `k_por_ponto` mais próximas de cada ponto. `ufs=None` aceita todo o Brasil.
    Ou passe a lista explícita `estacoes` (códigos WMO, ex.: ["A201", "A202"]).
    """
    anos = sorted(anos)
    zips_inmet = [os.path.join(pasta, "inmet", f"{a}.zip") for a in anos]
    zips_inpe = [os.path.join(pasta, "inpe", f"focos_br_ref_{a}.zip") for a in anos]
    for z in zips_inmet + zips_inpe:
        if not os.path.exists(z):
            raise FileNotFoundError(f"Falta {z}. Rode o download primeiro.")
        if not zip_valido(z, verificar_crc=False):
            raise SystemExit(f"{z} está incompleto ou corrompido. Apague o arquivo e rode "
                             "'python preparar_dados_reais.py' de novo para baixá-lo.")

    cat = catalogo_estacoes(zips_inmet)
    cat["dist_ref_km"] = _dist_km(referencia[0], referencia[1], cat.lat.values, cat.lon.values)
    if estacoes:
        cat = cat[cat.codigo.isin(estacoes)].sort_values("dist_ref_km")
    else:
        if ufs:
            cat = cat[cat.uf.isin(ufs)]
        escolhidas = list(cat.sort_values("dist_ref_km").codigo.head(n_estacoes))
        for (plat, plon) in (pontos_extra or []):
            d = _dist_km(plat, plon, cat.lat.values, cat.lon.values)
            escolhidas += list(cat.codigo.values[np.argsort(d)[:k_por_ponto]])
        escolhidas = list(dict.fromkeys(escolhidas))            # sem repetir, mantém ordem
        cat = cat[cat.codigo.isin(escolhidas)].sort_values("dist_ref_km")
    cat = cat.reset_index(drop=True)
    print(f"  {len(cat)} estações escolhidas (de {cat.uf.nunique()} UFs), "
          f"até {cat.dist_ref_km.max():.0f} km da referência")

    # focos: só a região de interesse (caixa envolvente + raio)
    marg = raio_km / 100.0 + 0.2
    bbox = (cat.lat.min() - marg, cat.lat.max() + marg, cat.lon.min() - marg, cat.lon.max() + marg)
    focos = pd.concat([ler_focos_inpe(z, bbox) for z in zips_inpe], ignore_index=True)
    print(f"  {len(focos):,} focos de queimada na região ({anos[0]}–{anos[-1]})".replace(",", "."))

    partes = []
    for _, est in cat.iterrows():
        horarios = []
        for z in zips_inmet:
            with zipfile.ZipFile(z) as zp:
                for nome in _membros_inmet(zp):
                    if f"_{est.codigo}_" not in os.path.basename(nome).upper():
                        continue
                    texto = zp.read(nome).decode("latin-1")
                    try:
                        horarios.append(ler_estacao_inmet(texto)[1])
                    except ValueError as e:
                        print(f"    aviso: {e}")
        if not horarios:
            continue
        d = diario(pd.concat(horarios, ignore_index=True))
        n_f = focos_por_dia(focos, est.lat, est.lon, raio_km).reindex(d.index, fill_value=0)
        alvo = n_f.shift(-horizonte)                 # foco no dia D + horizonte
        d = d.assign(n_focos_alvo=alvo, estacao=est.codigo, nome=est.nome, uf=est.uf,
                     lat=est.lat, lon=est.lon, dist_ref_km=round(est.dist_ref_km, 2))
        d["rotulo"] = np.where(d["n_focos_alvo"] > 0, 1, -1)
        d.loc[d["n_focos_alvo"].isna(), "rotulo"] = 0          # sem dia seguinte
        d = d[d.index.year.isin(anos)]
        partes.append(d.reset_index().rename(columns={"index": "data"}))
        ok = d.dropna(subset=list(FEATURES_PADRAO))
        ok = ok[ok.rotulo != 0]
        print(f"    {est.codigo} {est.nome[:22]:22s} {est.uf} {est.dist_ref_km:6.0f} km: "
              f"{len(ok):5d} dias válidos, {100 * (ok.rotulo == 1).mean():4.1f}% com foco")

    base = pd.concat(partes, ignore_index=True)
    base["ano"] = pd.to_datetime(base["data"]).dt.year
    os.makedirs(os.path.dirname(saida) or ".", exist_ok=True)
    base.to_csv(saida, index=False)
    print(f"  base gravada em {saida}: {len(base):,} linhas".replace(",", "."))
    return base


# ════════════════════════════════════════════════════════════════════════════
#  FONTE DE DADOS REAL (interface usada pelo experimento)
# ════════════════════════════════════════════════════════════════════════════
class FonteReal:
    """
    Fornece partições por nó e o conjunto de teste a partir da base diária real.

      • nó i  ↔  i-ésima estação elegível mais próxima da referência;
      • treino = anos < ano_teste; teste = ano_teste (separação TEMPORAL, sem
        vazamento entre dias vizinhos);
      • amostras balanceadas (50 % com foco, 50 % sem), para a acurácia ser
        comparável entre estações com regimes de queimada diferentes;
      • entradas escaladas para [0, π] por faixas físicas fixas (FAIXAS).
    """

    nome = "reais"

    def __init__(self, caminho_base, features=FEATURES_PADRAO, ano_teste=None,
                 balancear=True, min_por_classe=15):
        self.features = tuple(features)
        faltam = [f for f in self.features if f not in FAIXAS]
        if faltam:
            raise ValueError(f"features sem faixa definida: {faltam}. Opções: {list(FAIXAS)}")
        b = pd.read_csv(caminho_base, parse_dates=["data"])
        b = b[b.rotulo != 0].dropna(subset=list(self.features))
        self.ano_teste = int(ano_teste or b["ano"].max())
        self.balancear = balancear
        tr, te = b[b.ano < self.ano_teste], b[b.ano == self.ano_teste]
        if tr.empty or te.empty:
            raise ValueError(f"Sem dados de treino (< {self.ano_teste}) ou de teste "
                             f"(= {self.ano_teste}). Anos na base: {sorted(b.ano.unique())}")

        # estações elegíveis: as duas classes presentes no treino e no teste
        info = []
        for cod, g in tr.groupby("estacao"):
            gt = te[te.estacao == cod]
            n_pos, n_neg = int((g.rotulo == 1).sum()), int((g.rotulo == -1).sum())
            t_pos, t_neg = int((gt.rotulo == 1).sum()), int((gt.rotulo == -1).sum())
            info.append(dict(estacao=cod, nome=g.nome.iloc[0], uf=g.uf.iloc[0],
                             lat=g.lat.iloc[0], lon=g.lon.iloc[0],
                             dist_ref_km=g.dist_ref_km.iloc[0],
                             treino_com_foco=n_pos, treino_sem_foco=n_neg,
                             teste_com_foco=t_pos, teste_sem_foco=t_neg,
                             elegivel=min(n_pos, n_neg) >= min_por_classe and min(t_pos, t_neg) >= 1))
        self.estacoes = (pd.DataFrame(info).sort_values("dist_ref_km").reset_index(drop=True))
        self.ordem = self.estacoes[self.estacoes.elegivel].estacao.tolist()
        self._tr = {c: g for c, g in tr.groupby("estacao")}
        self._te = te

    # ── escala física → [0, π] ──
    def _X(self, df):
        cols = []
        for f in self.features:
            lo, hi = FAIXAS[f]
            cols.append(np.clip((df[f].values - lo) / (hi - lo), 0.0, 1.0) * np.pi)
        return np.column_stack(cols)

    def _amostra(self, df, n, rng):
        if not self.balancear:
            idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
            return df.iloc[idx]
        pos, neg = df[df.rotulo == 1], df[df.rotulo == -1]
        k = n // 2
        a = pos.iloc[rng.choice(len(pos), size=k, replace=len(pos) < k)]
        b = neg.iloc[rng.choice(len(neg), size=n - k, replace=len(neg) < n - k)]
        return pd.concat([a, b]).sample(frac=1.0, random_state=int(rng.integers(1 << 31)))

    # ── associação nó da topologia ↔ estação ──
    def associar(self, topo, modo="auto", raio_metropolitano_km=50.0):
        """
        Define qual estação alimenta cada nó de `topo` (TopologiaFibra), na ordem
        de topo.nos (do nó mais próximo do hub ao mais distante).

          regional  nó i ↔ i-ésima estação elegível mais próxima do HUB.
                    Para redes metropolitanas: cada nó representa um ponto de
                    presença que agrega um campo de sensores regional distinto.
          proxima   cada nó ↔ estação elegível mais próxima DO PRÓPRIO NÓ.
                    Para redes estaduais/nacionais, com nós distantes entre si.
          auto      regional se todos os nós estão a até `raio_metropolitano_km`
                    (linha reta) do hub; senão, proxima.
        """
        el = self.estacoes[self.estacoes.elegivel].copy()
        if el.empty:
            raise ValueError("Nenhuma estação elegível na base real.")
        el["dist_hub_km"] = _dist_km(topo.hub["lat"], topo.hub["lon"], el.lat.values, el.lon.values)
        espalhamento = max((n.dist_reta_km for n in topo.nos), default=0.0)
        if modo == "auto":
            modo = "regional" if espalhamento <= raio_metropolitano_km else "proxima"
        coords = el.set_index("estacao")[["lat", "lon"]]
        if modo == "regional":
            ordem = el.sort_values("dist_hub_km").estacao.tolist()
            if len(topo.nos) > len(ordem):
                raise ValueError(
                    f"A topologia tem {len(topo.nos)} nós e a base real só {len(ordem)} estações "
                    "elegíveis. Rode preparar_dados_reais.py com --topologia desta rede e mais "
                    "estações (--n-estacoes) ou mais anos.")
            self.mapa = ordem[: len(topo.nos)]
        elif modo == "proxima":
            self.mapa = []
            for n in topo.nos:
                d = _dist_km(n.lat, n.lon, el.lat.values, el.lon.values)
                self.mapa.append(el.estacao.iloc[int(np.argmin(d))])
        else:
            raise ValueError(f"modo de associação desconhecido: {modo}")
        self.dist_no_estacao = [float(_dist_km(n.lat, n.lon, *coords.loc[c].values))
                                for n, c in zip(topo.nos, self.mapa)]
        self.modo = modo
        self.espalhamento_km = espalhamento
        return modo

    def _mapa(self):
        return getattr(self, "mapa", None) or self.ordem

    def checar(self, n_nos):
        if n_nos > len(self._mapa()):
            raise ValueError(
                f"Há só {len(self._mapa())} estações associadas para {n_nos} nós. "
                "Prepare a base com mais estações (--n-estacoes) ou mais anos.")

    def estacao_do_no(self, i):
        return self._mapa()[i]

    def particoes(self, n_nos, n_local, semente):
        self.checar(n_nos)
        out = []
        for i in range(n_nos):
            rng = np.random.default_rng(100 + semente * 1000 + i)
            d = self._amostra(self._tr[self._mapa()[i]], n_local, rng)
            out.append((self._X(d), d.rotulo.values.astype(float)))
        return out

    def teste(self, n_teste, semente, n_nos=None):
        cods = set(self._mapa()[: (n_nos or len(self._mapa()))])
        te = self._te[self._te.estacao.isin(cods)]
        d = self._amostra(te, n_teste, np.random.default_rng(9000 + semente))
        return self._X(d), d.rotulo.values.astype(float)

    def teste_no(self, i, n_teste, semente):
        """Teste só com os dias (do ano de teste) da estação do nó i — avaliação local."""
        te = self._te[self._te.estacao == self._mapa()[i]]
        d = self._amostra(te, n_teste, np.random.default_rng(20000 + semente * 1000 + i))
        return self._X(d), d.rotulo.values.astype(float)

    def mapeamento(self, rotulos_nos):
        """Tabela nó da rede ↔ estação do INMET (para o CSV de resultados)."""
        e = self.estacoes.set_index("estacao")
        dist = getattr(self, "dist_no_estacao", [])
        linhas = []
        for i, (r, c) in enumerate(zip(rotulos_nos, self._mapa())):
            linhas.append(dict(no=r, estacao=c, associacao=getattr(self, "modo", "regional"),
                               dist_no_estacao_km=round(dist[i], 2) if i < len(dist) else None,
                               **e.loc[c].drop("elegivel").to_dict()))
        return pd.DataFrame(linhas)
