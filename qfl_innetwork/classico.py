"""
qfl_innetwork.classico  —  REFERÊNCIA CLÁSSICA
==============================================
Regressão logística (só NumPy), treinada de forma CENTRALIZADA com os mesmos
dados e avaliada no mesmo teste que os modelos quânticos. Serve de referência:
mostra quanto um modelo clássico simples acerta na mesma tarefa.
"""

from __future__ import annotations
import numpy as np


class RegressaoLogistica:
    nome = "classico_logreg"

    def __init__(self, iteracoes=3000, lr=0.5, l2=1e-3):
        self.iteracoes, self.lr, self.l2 = iteracoes, lr, l2
        self.w = None

    def _A(self, X):
        return np.c_[np.asarray(X, float), np.ones(len(X))]

    def treinar(self, X, y):
        """y em {-1, +1}. Gradiente descendente na log-verossimilhança com L2 leve."""
        A, t = self._A(X), (np.asarray(y) + 1) / 2
        w = np.zeros(A.shape[1])
        for _ in range(self.iteracoes):
            p = 1.0 / (1.0 + np.exp(-A @ w))
            g = A.T @ (p - t) / len(A)
            g[:-1] += self.l2 * w[:-1]
            w -= self.lr * g
        self.w = w
        return self

    def escore(self, X):
        return self._A(X) @ self.w            # > 0 → classe +1

    def prever(self, X):
        return np.where(self.escore(X) > 0, 1.0, -1.0)
