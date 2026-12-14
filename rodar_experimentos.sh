#!/usr/bin/env bash
# ═════════════════════════════════════════════════════════════════════════════
#  rodar_experimentos.sh — todas as execuções do projeto, por objetivo
# ═════════════════════════════════════════════════════════════════════════════
#  Uso:
#    bash rodar_experimentos.sh dados        # baixa e prepara INMET + INPE (uma vez)
#    bash rodar_experimentos.sh rapido       # teste de ponta a ponta (~5 min)
#    bash rodar_experimentos.sh artigo       # resultados do artigo
#    bash rodar_experimentos.sh dissertacao  # conjunto completo da dissertação
#    bash rodar_experimentos.sh rede [opções do cenario_rede.py]   # qualquer topologia
#
#  Para execuções longas, deixe rodando em segundo plano:
#    nohup bash rodar_experimentos.sh artigo > artigo.log 2>&1 &
#    tail -f artigo.log
#
#  PARALELO=1 roda as escalas 10, 30 e 50 ao mesmo tempo (use com 4+ núcleos):
#    PARALELO=1 nohup bash rodar_experimentos.sh artigo > artigo.log 2>&1 &
# ═════════════════════════════════════════════════════════════════════════════
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
export PYTHONUNBUFFERED=1   # log aparece na hora, sem esperar o buffer encher
PARALELO="${PARALELO:-0}"

# Setup robusto (publicação): 30 seeds, 8 rodadas, 150 runs NetSquid/enlace,
# 100 amostras por nó, 300 amostras de teste
ROBUSTO=(--seeds 30 --rodadas 8 --runs-net 150 --amostras-por-no 100 --n-teste 300)
ROBUSTO_TOTAL_FIXO=(--seeds 30 --rodadas 8 --runs-net 150 --amostras-totais 1000 --n-teste 300)

registrar_ambiente() {   # versões exatas usadas, para reprodutibilidade
  mkdir -p "$1"; "$PY" -m pip freeze > "$1/ambiente.txt"
}

escala_metrobel() {      # $1 = pasta de saída; demais = opções extras
  local saida="$1"; shift
  registrar_ambiente "$saida"
  if [[ "$PARALELO" == "1" ]]; then
    for N in 10 30 50; do
      OMP_NUM_THREADS=1 "$PY" cenario_metrobel.py --n-nos "$N" --outdir "$saida" "$@" \
        > "$saida/log_n$N.txt" 2>&1 &
    done
    wait
  else
    "$PY" cenario_metrobel.py --n-nos 10 30 50 --outdir "$saida" "$@"
  fi
  "$PY" comparar_escalas.py "$saida"
}

case "${1:-}" in

  dados)
    # INMET 2020–2025 + focos INPE; 160 estações da Amazônia Legal mais próximas
    # de Belém; rótulo = foco a até 25 km no dia seguinte. O último ano (2025)
    # fica separado como teste.
    "$PY" preparar_dados_reais.py --anos 2020 2021 2022 2023 2024 2025 --n-estacoes 160 \
        --raio-km 25 --horizonte 1
    ;;

  rapido)
    "$PY" cenario_metrobel.py --so-topologia --outdir teste_rapido
    "$PY" cenario_metrobel.py --n-nos 3 --seeds 2 --rodadas 2 --outdir teste_rapido
    if [[ -f dados/reais/base_diaria.csv ]]; then
      "$PY" cenario_metrobel.py --dados reais --n-nos 3 --seeds 2 --rodadas 2 \
          --outdir teste_rapido_reais
    else
      echo "(base real ausente: rode 'bash rodar_experimentos.sh dados' para testar --dados reais)"
    fi
    ;;

  artigo)
    # Resultado principal: estudo de escala na MetroBel com dados reais
    escala_metrobel resultados_artigo_reais --dados reais "${ROBUSTO[@]}"
    ;;

  dissertacao)
    # 1) Cenário de Belém (5 nós): sintético e real
    registrar_ambiente resultados_diss_belem
    "$PY" cenario_belem.py "${ROBUSTO[@]}" --outdir resultados_diss_belem
    "$PY" cenario_belem.py --dados reais "${ROBUSTO[@]}" --outdir resultados_diss_belem_reais

    # 2) MetroBel, estudo de escala: sintético × real
    escala_metrobel resultados_diss_metrobel "${ROBUSTO[@]}"
    escala_metrobel resultados_diss_metrobel_reais --dados reais "${ROBUSTO[@]}"

    # 3) MetroBel real com total de dados fixo (isola o efeito da rede)
    escala_metrobel resultados_diss_metrobel_reais_fixo --dados reais "${ROBUSTO_TOTAL_FIXO[@]}"

    # 4) Sensibilidade: perda de 0,1 dB por emenda no caminho da fibra
    escala_metrobel resultados_diss_metrobel_reais_emendas --dados reais "${ROBUSTO[@]}" \
        --perda-emenda-db 0.1
    ;;

  rede)
    # Setup robusto sobre QUALQUER topologia; as demais opções vão direto ao cenario_rede.py.
    # Ex.: bash rodar_experimentos.sh rede --topologia minha_rede.kmz --hub "PoP" --nome minha \
    #        --n-nos 10 30 50 --dados reais --base dados/reais/base_minha.csv
    shift
    "$PY" cenario_rede.py "${ROBUSTO[@]}" "$@"
    ;;

  *)
    sed -n '2,20p' "$0"; exit 1 ;;
esac
