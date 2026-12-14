#!/usr/bin/env python3
"""
cenario_metrobel.py  —  atalho para o cenário com a topologia da MetroBel
=========================================================================
Equivale a `python cenario_rede.py` com a topologia padrão (KMZ da MetroBel,
hub "POP/PA - BackBone"). Aceita todas as opções do cenario_rede.py.

A MetroBel é usada só como referência de TOPOLOGIA (nós e distâncias de fibra);
os dados vêm de --dados sintetico (padrão) ou --dados reais (INMET + INPE).

Exemplos:
  python cenario_metrobel.py --so-topologia --n-nos 10 30 50
  python cenario_metrobel.py --dados reais --n-nos 10 30 50
  python cenario_metrobel.py --dados reais --n-nos 10 30 50 --seeds 30 --rodadas 8 \\
      --runs-net 150 --amostras-por-no 100 --n-teste 300

Para outra rede, use o cenario_rede.py com --topologia (KMZ, KML ou CSV).
"""

from cenario_rede import main

if __name__ == "__main__":
    main()
