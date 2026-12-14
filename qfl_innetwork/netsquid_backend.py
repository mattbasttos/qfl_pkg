"""
qfl_innetwork.netsquid_backend  —  NETSQUID (rede quântica)
==========================================================
Simula a rede quântica e mede (fidelidade, latência) de cada enlace.
NetSquid é OBRIGATÓRIO; o programa encerra com mensagem clara se faltar ou se
falhar ao importar (ex.: NumPy 2.x).

Para trocar o backend de rede (ex.: outro simulador, ou um modelo analítico),
implemente uma função com a mesma assinatura de `simular_link_netsquid` e
ajuste `levantar_rede`.
"""

from __future__ import annotations

# NetSquid é obrigatório; importação protegida só para dar mensagem amigável.
# Distingue dois casos: (1) NetSquid NÃO instalado; (2) instalado, mas a
# importação QUEBROU (quase sempre incompatibilidade de versão do NumPy).
import sys
import traceback

NETSQUID_INSTALADO = True
_ERRO, _TRACEBACK = "", ""
try:
    import netsquid as ns
    from netsquid.components import QuantumChannel
    from netsquid.components.models import (
        FibreDelayModel, FibreLossModel, DepolarNoiseModel,
    )
    from netsquid.qubits import qubitapi as qapi
    from netsquid.qubits import ketstates as ks
    NETSQUID_OK = True
except ModuleNotFoundError as _e:
    NETSQUID_OK = False
    NETSQUID_INSTALADO = (_e.name or "").split(".")[0] != "netsquid"
    _ERRO, _TRACEBACK = str(_e), traceback.format_exc()
except Exception as _e:
    NETSQUID_OK = False
    _ERRO, _TRACEBACK = f"{type(_e).__name__}: {_e}", traceback.format_exc()


def _versao_numpy():
    try:
        import numpy
        return numpy.__version__
    except Exception:
        return "não encontrado"


def exigir_netsquid():
    """Encerra o programa se o NetSquid não puder ser usado, explicando o motivo."""
    if NETSQUID_OK:
        return
    linha = "═" * 72
    print("\n" + linha)
    if not NETSQUID_INSTALADO:
        print("  ERRO: o NetSquid não está instalado neste Python.")
        print(f"  Python em uso: {sys.executable}")
        print("  Instale com:")
        print("    python -m pip install --extra-index-url https://pypi.netsquid.org netsquid")
    else:
        np_ver = _versao_numpy()
        print("  ERRO: o NetSquid está instalado, mas FALHOU ao ser importado.")
        print(f"  Python em uso: {sys.executable}")
        print(f"  NumPy: {np_ver}")
        print(f"  Detalhe: {_ERRO}")
        if np_ver.split(".")[0] not in ("1", "não"):
            print("\n  Causa provável: NumPy 2.x, incompatível com o NetSquid. Corrija com:")
            print('    python -m pip install "numpy==1.26.4"')
        print("\n  Erro completo (para diagnóstico):")
        print("    " + _TRACEBACK.strip().replace("\n", "\n    "))
    print(linha + "\n")
    raise SystemExit(1)


# ── ACOPLAMENTO: fidelidade da rede → ruído do circuito ──────────────────────
def fidelidade_para_ruido(F):
    """
    Converte a fidelidade F do par emaranhado no parâmetro p do canal despolarizante.
    Teletransportar um qubit com um par de Werner de fidelidade F equivale a um canal
    despolarizante que encolhe o vetor de Bloch por (4F − 1)/3 [Bowen & Bose, PRL 87,
    267901, 2001]. No PennyLane, DepolarizingChannel(p) encolhe por 1 − 4p/3; igualando,
    p = 1 − F. Em F = 0,5 a fidelidade de teletransporte é (2F + 1)/3 = 2/3 (limite
    clássico); em F = 0,25 o canal apaga o estado (p = 0,75).
    """
    return min(max(1.0 - F, 0.0), 0.75)


# ── Simulação de um enlace de fibra ──────────────────────────────────────────
def simular_link_netsquid(distancia_km, depolar_rate=200.0,
                          p_loss_init=0.0, p_loss_length=0.2, n_runs=80):
    """
    Distribui um par de Bell por um canal de fibra ruidoso e estima
    (fidelidade_media, latencia_s, qubits_perdidos) sobre n_runs repetições.
    """
    ns.set_qstate_formalism(ns.QFormalism.DM)
    fids, delays, perdidos = [], [], 0
    for _ in range(n_runs):
        ns.sim_reset()
        canal = QuantumChannel(
            name=f"fibra_{distancia_km}km", length=distancia_km,
            models={
                "delay_model":         FibreDelayModel(),
                "quantum_loss_model":  FibreLossModel(p_loss_init=p_loss_init,
                                                      p_loss_length=p_loss_length),
                "quantum_noise_model": DepolarNoiseModel(depolar_rate=depolar_rate),
            })
        q0, q1 = qapi.create_qubits(2)
        qapi.operate(q0, ns.H)
        qapi.operate([q0, q1], ns.CNOT)
        canal.send([q1]); ns.sim_run()
        recebidos, atraso = canal.receive()
        delays.append(float(atraso) * 1e-9)
        if len(recebidos) == 0:
            fids.append(0.25); perdidos += 1
        else:
            fids.append(float(qapi.fidelity([q0, recebidos[0]], ks.b00, squared=True)))
    return sum(fids) / len(fids), sum(delays) / len(delays), perdidos


# ── Levantamento de toda a topologia ─────────────────────────────────────────
def perda_emendas_para_prob(n_emendas, perda_db_por_emenda):
    """Perda total das emendas (dB) → probabilidade de perder o fóton na entrada."""
    return 1.0 - 10 ** (-(n_emendas * perda_db_por_emenda) / 10.0)


def levantar_rede(cfg):
    """
    Mede todos os enlaces da topologia e retorna a lista `rede` de dicionários:
    {no, local, dist, fid, lat, p, shots, perdidos, n_emendas}.
    O orçamento de shots cai com a fidelidade.

    Cada item de cfg.TOPOLOGIA é (rótulo, local, dist_km) ou
    (rótulo, local, dist_km, n_emendas). Se cfg.PERDA_EMENDA_DB > 0, a perda das
    emendas do caminho entra como perda inicial do canal (p_loss_init).
    """
    exigir_netsquid()
    try:                                   # semente fixa → fidelidades reprodutíveis
        ns.set_random_state(seed=cfg.SEED)
    except AttributeError:
        pass
    rede = []
    for item in cfg.TOPOLOGIA:
        no, local, d = item[:3]
        n_em = int(item[3]) if len(item) > 3 else 0
        p_init = perda_emendas_para_prob(n_em, getattr(cfg, "PERDA_EMENDA_DB", 0.0))
        fid, lat, perd = simular_link_netsquid(d, p_loss_init=p_init, n_runs=cfg.N_RUNS_NET)
        p = fidelidade_para_ruido(fid)
        shots = max(8, int(cfg.BASE_SHOTS * fid ** 3))
        rede.append({"no": no, "local": local, "dist": d, "fid": fid,
                     "lat": lat, "p": p, "shots": shots, "perdidos": perd,
                     "n_emendas": n_em})
    return rede


def rede_uniforme(fid, shots, n=4):
    """Rede 'fictícia' com todos os nós iguais — usada nas varreduras controladas."""
    p = fidelidade_para_ruido(fid)
    return [{"no": f"n{i}", "fid": fid, "p": p, "shots": shots} for i in range(n)]
