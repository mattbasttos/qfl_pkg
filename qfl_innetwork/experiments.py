"""
qfl_innetwork.experiments  —  EXPERIMENTOS
==========================================
Roda o experimento federado várias vezes (seeds) e coleta toda a telemetria
necessária para os gráficos e os CSVs. Recebe os componentes PLUGÁVEIS
(modelo, transmissão quântica, agregador) — então trocar qualquer um deles
muda o experimento sem alterar este arquivo.
"""

from __future__ import annotations
import time
import numpy as np

from . import data as data_mod
from . import federated as fed
from . import netsquid_backend as net
from .analysis import metricas
from .classico import RegressaoLogistica


def coletar(cfg, model, aggregator, transmissao_quantica, rede, verbose=True, fonte=None):
    """
    Retorna um dicionário com tudo que plots.py e export.py precisam.
    `rede` traz as fidelidades reais medidas pelo NetSquid.
    """
    log = print if verbose else (lambda *a, **k: None)
    fonte = fonte or data_mod.FonteSintetica()   # sintética (padrão) ou FonteReal
    fonte.checar(len(rede))
    if hasattr(transmissao_quantica, "reiniciar"):     # medições com semente fixa
        transmissao_quantica.reiniciar(cfg.SEED)
    nomes = [r["no"] for r in rede]
    n_nos = len(rede)                       # nº de nós (escala automática)
    ideal = fed.IdealTransmission()

    # ── Bloco 1: convergência, acurácia final, erro por nó (N_SEEDS) ──
    log(f"  coletando — {cfg.N_SEEDS} seeds × {cfg.RODADAS} rodadas")
    conv_q, conv_id = [], []
    final_cent, final_id, final_q, final_cl = [], [], [], []
    tab_metricas, por_no = [], []
    n_teste_no = min(cfg.N_TESTE, 100)            # amostras do teste local de cada nó
    erros_acc = {n: [] for n in nomes}
    t0 = time.time()
    for s in range(cfg.N_SEEDS):
        parts = fonte.particoes(len(rede), cfg.N_LOCAL, s)
        Xte, yte = fonte.teste(cfg.N_TESTE, s, len(rede))
        w0 = model.init_weights(1000 + s)

        g_id, g_q, g_c = {}, {}, {}
        h_id = fed.run_federated(model, rede, parts, Xte, yte, w0, ideal,
                                 aggregator, cfg.RODADAS, cfg.EPOCAS_LOC, cfg.LR, guardar=g_id)
        h_q, er = fed.run_federated(model, rede, parts, Xte, yte, w0,
                                    transmissao_quantica, aggregator,
                                    cfg.RODADAS, cfg.EPOCAS_LOC, cfg.LR,
                                    coletar_erros=True, guardar=g_q)
        c = fed.treino_centralizado(model, parts, Xte, yte, w0,
                                    cfg.RODADAS * cfg.EPOCAS_LOC, cfg.LR, guardar=g_c)
        # referência clássica: regressão logística centralizada, mesmos dados
        Xall = np.vstack([p[0] for p in parts]); yall = np.concatenate([p[1] for p in parts])
        rl = RegressaoLogistica().treinar(Xall, yall)

        escore = lambda g, X: np.array(model.forward(X, g["w"])) + g["b"]
        for metodo, sc in (("centralizado", escore(g_c, Xte)),
                           ("federado_ideal", escore(g_id, Xte)),
                           ("federado_quantico", escore(g_q, Xte)),
                           ("classico_logreg", rl.escore(Xte))):
            tab_metricas.append(dict(seed=s, metodo=metodo, **metricas(yte, sc)))
        final_cl.append(tab_metricas[-1]["acuracia"])

        # avaliação por nó: o modelo GLOBAL nos dados de teste de cada nó
        if hasattr(fonte, "teste_no"):
            for i, nome_no in enumerate(nomes):
                Xi, yi = fonte.teste_no(i, n_teste_no, s)
                for metodo, g in (("federado_ideal", g_id), ("federado_quantico", g_q)):
                    m = metricas(yi, escore(g, Xi))
                    por_no.append(dict(seed=s, no=nome_no, estacao=fonte.estacao_do_no(i),
                                       metodo=metodo, acuracia=m["acuracia"], f1=m["f1"]))

        conv_id.append(h_id); conv_q.append(h_q)
        final_id.append(h_id[-1]); final_q.append(h_q[-1]); final_cent.append(c)
        for n in nomes:
            erros_acc[n].extend(er[n])
        log(f"    seed {s+1}/{cfg.N_SEEDS}  central={c:.3f}  ideal={h_id[-1]:.3f}  "
            f"quant={h_q[-1]:.3f}  clássico={final_cl[-1]:.3f}")
    log(f"  bloco 1: {time.time()-t0:.1f}s")

    # ── Bloco 2: robustez (varre fidelidade, várias seeds) ──
    # F = 1 é a referência ideal (sem shots). As demais seguem o MESMO acoplamento da
    # rede real (p = 1 − F; shots = BASE_SHOTS·F³) e descem até o estado totalmente
    # misturado (F = 0,25), cruzando os limiares de Bell (≈0,78) e de emaranhamento (0,5).
    fids_rob = [0.95, 0.88, 0.78, 0.70, 0.60, 0.50, 0.40, 0.25]
    cfgs = [(1.00, 0)] + [(f, max(8, int(cfg.BASE_SHOTS * f ** 3))) for f in fids_rob]
    rob_fid, rob_shots, rob_mean, rob_std = [], [], [], []
    for fid, shots in cfgs:
        accs = []
        for s in range(max(2, cfg.N_SEEDS // 2)):
            parts = fonte.particoes(n_nos, cfg.N_LOCAL, s)
            Xte, yte = fonte.teste(cfg.N_TESTE, s, n_nos)
            w0 = model.init_weights(1000 + s)
            tx = ideal if not shots else transmissao_quantica
            h = fed.run_federated(model, net.rede_uniforme(fid, shots, n_nos), parts, Xte, yte,
                                  w0, tx, aggregator, cfg.RODADAS, cfg.EPOCAS_LOC, cfg.LR)
            accs.append(h[-1])
        rob_fid.append(fid); rob_shots.append(shots); rob_mean.append(float(np.mean(accs))); rob_std.append(float(np.std(accs)))
    log("  robustez ok")

    # ── Bloco 3: heatmap (fidelidade × shots) ──
    fids_h  = [0.95, 0.78, 0.65, 0.50, 0.35]       # cruza os limiares de Bell e de emaranhamento
    shots_h = [16, 32, 64, 128]
    seeds_h = 3                                     # média de 3 seeds por célula
    H = np.zeros((len(fids_h), len(shots_h)))
    for s in range(seeds_h):
        parts = fonte.particoes(n_nos, cfg.N_LOCAL, s)
        Xte, yte = fonte.teste(cfg.N_TESTE, s, n_nos)
        w0 = model.init_weights(1000 + s)
        for i, fid in enumerate(fids_h):
            for j, sh in enumerate(shots_h):
                h = fed.run_federated(model, net.rede_uniforme(fid, sh, n_nos), parts, Xte, yte,
                                      w0, transmissao_quantica, aggregator,
                                      4, cfg.EPOCAS_LOC, cfg.LR)
                H[i, j] += h[-1] / seeds_h
    log("  heatmap ok")

    # ── Bloco 4: ângulos enviados vs recuperados (1 transmissão por nó) ──
    angs_env, angs_rec, no_id = [], [], []
    parts = fonte.particoes(n_nos, cfg.N_LOCAL, 0)
    w0 = model.init_weights(7)
    for k, r in enumerate(rede):
        wl, _ = model.train_local(w0, parts[k][0], parts[k][1], cfg.EPOCAS_LOC, cfg.LR)
        rx = transmissao_quantica.transmit(wl, r)
        a = np.arctan2(np.sin(wl.ravel()), np.cos(wl.ravel()))
        b = np.arctan2(np.sin(rx.ravel()), np.cos(rx.ravel()))
        angs_env.extend(a.tolist()); angs_rec.extend(b.tolist())
        no_id.extend([k] * len(a))

    return dict(conv_id=np.array(conv_id), conv_q=np.array(conv_q),
                final_cent=final_cent, final_id=final_id, final_q=final_q,
                final_classico=final_cl, metricas=tab_metricas, por_no=por_no,
                dados=getattr(fonte, "nome", "sintetico"),
                erros=erros_acc, rede=rede, nomes=nomes,
                rob_fid=rob_fid, rob_shots=rob_shots, rob_mean=rob_mean, rob_std=rob_std,
                H=H, fids_h=fids_h, shots_h=shots_h, seeds_heatmap=seeds_h,
                angs_env=np.array(angs_env), angs_rec=np.array(angs_rec),
                no_id=np.array(no_id),
                rodadas=cfg.RODADAS, modelo=cfg.MODELO, agregador=aggregator.nome)
