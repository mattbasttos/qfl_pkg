# qfl-innetwork

**Aprendizado de Máquina Quântico Federado *In-Network* sobre redes quânticas simuladas, aplicado ao monitoramento ambiental em Belém e região metropolitana.**

Este repositório integra duas camadas que costumam ser estudadas separadamente:

- a **rede quântica**, simulada com [NetSquid](https://netsquid.org), onde cada enlace de fibra tem perda, descoerência e atraso;
- o **aprendizado quântico federado**, implementado com [PennyLane](https://pennylane.ai), onde os parâmetros treinados em cada nó viajam até o hub **como estados quânticos** e sofrem a degradação do enlace.

A ideia central: a qualidade da rede quântica (fidelidade) limita a qualidade dos parâmetros que chegam ao agregador, logo **a rede faz parte do aprendizado**.

> **Dados:** o projeto roda com dados **sintéticos** (padrão) ou com dados **reais** do INMET (meteorologia) e do INPE (focos de queimada), com a opção `--dados reais`. Veja a seção 2.

---

## Sumário

1. [Visão geral](#1-visão-geral)
2. [O cenário de Belém](#2-o-cenário-de-belém)
3. [Requisitos](#3-requisitos)
4. [Instalação passo a passo](#4-instalação-passo-a-passo)
5. [Como executar](#5-como-executar)
6. [O que o experimento produz](#6-o-que-o-experimento-produz)
7. [Como funciona (resumo técnico)](#7-como-funciona-resumo-técnico)
8. [Configuração](#8-configuração)
9. [Estrutura do repositório](#9-estrutura-do-repositório)
10. [Como estender](#10-como-estender)
11. [Solução de problemas](#11-solução-de-problemas)
12. [Limitações conhecidas](#12-limitações-conhecidas)
13. [Autoria, licença e citação](#13-autoria-licença-e-citação)

---

## 1. Visão geral

```mermaid
flowchart LR
    A[Topologia<br/>5 nós em Belém] --> B[NetSquid<br/>fidelidade F e latência por enlace]
    B --> C[Acoplamento<br/>p = 1 − F]
    C --> D[PennyLane<br/>QFL: treino local + transmissão quântica + FedAvg]
    D --> E[Análise estatística<br/>N seeds]
    E --> F[CSVs + painéis de gráficos]
```

Fluxo de cada rodada federada:

1. o hub distribui o modelo global;
2. cada nó treina localmente nos **seus** dados (que nunca saem do nó);
3. os parâmetros de cada nó são codificados em qubits, atravessam o canal com o ruído do seu enlace e são medidos pelo hub;
4. o hub agrega (FedAvg) e gera o novo modelo global.

---

## 2. O cenário de Belém

O cenário representa uma rede quântica em **escala metropolitana**, com o hub no GERCOM/UFPA. As distâncias são curtas (até 17 km), compatíveis com o que redes quânticas sem repetidor conseguem cobrir hoje.

| Rótulo | Local | Distância até o hub |
|---|---|---|
| `GERCOM` | GERCOM/UFPA (**Hub**) | 0,2 km |
| `PCT` | PCT Guamá | 1,5 km |
| `MPEG` | Museu Paraense Emílio Goeldi (Campus de Pesquisa) | 3,0 km |
| `SEMAS` | SEMAS | 5,0 km |
| `SEMA` | SEMA (Ananindeua) | 17,0 km |

A topologia está definida em `cenario_belem.py`:

```python
TOPOLOGIA_BELEM = [
    ("GERCOM", "GERCOM/UFPA (Hub)",   0.2),
    ("PCT",    "PCT Guamá",           1.5),
    ("MPEG",   "Museu Emílio Goeldi", 3.0),
    ("SEMAS",  "SEMAS",               5.0),
    ("SEMA",   "SEMA (Ananindeua)",  17.0),
]
```

### Exemplo de fidelidades medidas

Em uma execução de exemplo, o NetSquid mediu as fidelidades abaixo (os valores variam um pouco entre execuções, pois a simulação é Monte Carlo):

| Nó | Distância | Fidelidade (F) |
|---|---|---|
| GERCOM | 0,2 km | ≈ 0,99 |
| PCT | 1,5 km | ≈ 0,91 |
| MPEG | 3,0 km | ≈ 0,90 |
| SEMAS | 5,0 km | ≈ 0,87 |
| SEMA | 17,0 km | ≈ 0,65 |

Nesse exemplo, quatro dos cinco nós ficam acima do limiar de fidelidade (≈ 0,75) identificado no experimento controlado de robustez. Apenas o SEMA fica abaixo dele, e isso aparece nos gráficos: o erro de recuperação dos parâmetros desse nó é visivelmente maior, enquanto a acurácia global do sistema se mantém, pois o FedAvg dilui a contribuição de um nó ruidoso entre cinco.

### Dados

Os dados são **sintéticos**: quatro *features* ambientais por amostra (temperatura, PM2.5, umidade do solo e NDVI), com rótulo de risco em {−1, +1} gerado por uma regra fisicamente plausível (calor e poluição aumentam o risco; solo úmido e vegetação densa reduzem). Cada nó recebe sua própria partição. Detalhes em `qfl_innetwork/data.py`.

### Dados reais: INMET + INPE

Com `--dados reais`, cada nó treina com dados medidos, montados a partir de dois repositórios públicos:

| Fonte | O que vem dela | Endereço |
|---|---|---|
| INMET, estações automáticas | temperatura, umidade, chuva e vento, hora a hora | `portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip` |
| INPE, Programa Queimadas | focos de queimada do satélite de referência | `dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_sat_ref/` |

**Tarefa.** Para cada estação e cada dia, o modelo recebe quatro entradas, as mesmas variáveis em que se baseia o Risco de Fogo do INPE:

- temperatura máxima do dia (`tmax`);
- umidade relativa mínima (`ur_min`);
- dias consecutivos sem chuva (`dias_sem_chuva`);
- vento médio (`vento`).

O rótulo é **+1 se houve pelo menos um foco de queimada a até 25 km da estação no dia seguinte**, e −1 caso contrário. É, portanto, uma tarefa de previsão.

**Divisão entre os nós.** Cada nó da topologia recebe os dados de **uma estação do INMET**. A opção `--associacao` define como:

| Modo | Regra | Quando usar |
|---|---|---|
| `regional` | o nó i recebe a i-ésima estação mais próxima do **hub** | redes metropolitanas, como a MetroBel: os nós ficam todos na mesma cidade, então cada um passa a representar um campo de sensores regional distinto |
| `proxima` | cada nó recebe a estação mais próxima **dele** | redes estaduais ou nacionais, com nós em cidades diferentes |
| `auto` (padrão) | `regional` se todos os nós estão a até 50 km do hub; senão, `proxima` | sempre que não houver motivo para forçar um modo |

Como cada estação tem seu próprio clima e regime de queimadas, os dados ficam naturalmente desiguais entre os nós (não-IID), como numa federação real. O arquivo `mapeamento_nos_estacoes.csv`, gravado em cada pasta de resultados, registra a correspondência, o modo usado e a distância entre cada nó e sua estação.

**Treino e teste.** Os anos anteriores servem de treino e o último ano da base é o teste (no padrão, treino 2020–2024 e teste 2025). O ano corrente fica de fora por estar incompleto. Essa separação por tempo evita que dias vizinhos e muito parecidos caiam um no treino e outro no teste. As amostras são balanceadas (metade com foco, metade sem), para que a acurácia seja comparável entre estações com regimes diferentes, e as entradas são escaladas por faixas físicas fixas.

Preparação (uma vez, precisa de internet; baixa cerca de 60 a 120 MB por ano):

```bash
python preparar_dados_reais.py        # 2020–2025, 160 estações, raio 25 km, previsão D+1
```

O script grava `dados/reais/base_diaria.csv` e `dados/reais/estacoes.csv` e informa quantas estações servem para 10, 30 e 50 nós. São 160 candidatas porque, com teste em 2025 (ano de poucas queimadas), só cerca de 59 delas têm as duas classes no teste, e a MetroBel completa precisa de 50. Opções: `--anos`, `--n-estacoes`, `--raio-km`, `--horizonte` (0 = mesmo dia), `--estacoes A201 A202 ...`, `--referencia LAT LON`.

Depois, em qualquer cenário: `--dados reais`. Para trocar as entradas, use `--features` (ex.: `--features tmax ur_min precip_30d vento`). O número de qubits acompanha o número de entradas.

### Topologia real da MetroBel (KMZ)

O cenário `cenario_metrobel.py` usa o projeto de fibra da **MetroBel/RNP** (`dados/Backbone_MetroBelem_1.kmz`) em vez de distâncias informadas à mão:

- **Hub:** PoP-PA da RNP, no campus Guamá da UFPA (CTIC).
- **Nós:** todos os sites ligados ao hub por fibra instalada, ou seja, **50 nós**: 37 instituições atendidas pela RNP, 9 instituições privadas e 4 pontos de PTT/provedor.
- **Distância:** comprimento real de **fibra** até o hub, pelo caminho mais curto ao longo dos cabos (anel do backbone, radial Ananindeua, acessos de última milha, anel da PRODEPA e enlaces de PTT). Vai de 11 m (UFPA-CTIC) a 27,5 km (PRODEPA). Por seguir as ruas, a fibra é de 1,2 a 2,7 vezes mais longa que a linha reta.
- **Fora da topologia:** rotas de **Licitação** (propostas, não instaladas); o site *UFPA - LAB. DERMATO*, que só se liga por uma delas; e *CENP*, duplicata de *IEC-CENP*.

Como o grafo é montado (detalhes em `qfl_innetwork/topologia_kmz.py`): cada cabo vira uma cadeia de trechos com o comprimento geodésico (que bate com a "Distância total" do próprio KMZ); cabos de acesso que terminam perto do backbone, sem tocá-lo, são ligados ao ponto mais próximo com o comprimento do vão (até 300 m); e a distância de cada site sai de um Dijkstra a partir do hub. Mudar essa tolerância entre 150 e 500 m altera as distâncias em no máximo 60 m.

O federado continua em **estrela** (cada nó troca parâmetros diretamente com o hub), mas cada enlace tem o comprimento do caminho físico de fibra. O CSV `topologia_metrobel.csv` traz, por site, distância de fibra, linha reta, número de caixas de emenda no caminho e os trechos percorridos.

> O KMZ descreve infraestrutura de rede da RNP. Confirme se ele pode ser publicado antes de enviá-lo a um repositório público; o `.gitignore` deste projeto já exclui `dados/*.kmz`.

---

### Usar a topologia de qualquer rede

A MetroBel é só a topologia de referência. O `cenario_rede.py` roda o mesmo experimento sobre **qualquer rede**; o `cenario_metrobel.py` é um atalho para ele com o KMZ da MetroBel.

**Topologia em KMZ/KML** (projeto de fibra de outra rede metropolitana, estadual ou nacional): pontos viram nós e linhas viram cabos. Caixas de emenda e postes são reconhecidos pelo nome e ficam fora. A distância de cada nó é o caminho mais curto pelos cabos.

```bash
python cenario_rede.py --topologia outra_rede.kmz --hub "Nome do PoP" --nome outra --so-topologia
```

Se os nós não forem reconhecidos, use `--padrao-site "expressão"` (aplicada ao estilo, nome e pasta dos pontos). `--excluir` remove grupos de cabos pelo nome da pasta (padrão: `Licitação`).

**Topologia em CSV**, para redes sem projeto de fibra:

```csv
nome,rotulo,lat,lon,categoria,hub
Belém (hub),BEL,-1.4558,-48.4902,Capital,1
Castanhal,CAS,-1.2964,-47.9258,Cidade,0
```

Enlaces opcionais (`--enlaces`), com o comprimento em km, quando conhecido:

```csv
origem,destino,km
BEL,CAS,72
CAS,BRA,
```

A distância de cada nó até o hub vem, em ordem de prioridade, da coluna `dist_km` do CSV de nós, do caminho mais curto pelos enlaces ou da linha reta multiplicada por `--fator-rota`. O padrão é 1,77, a mediana medida na MetroBel. Enlaces sem `km` também usam esse fator. Os arquivos `dados/topologias/exemplo_para_*.csv` trazem uma rede estadual **hipotética** no Pará, só para exemplo:

```bash
python cenario_rede.py --topologia dados/topologias/exemplo_para_nos.csv \
    --enlaces dados/topologias/exemplo_para_enlaces.csv --nome para --dados reais
```

Nessa rede de exemplo, os enlaces têm de 72 a 780 km. Sem repetidores, todos ficam em F ≈ 0,25 e o federado quântico não aprende, o que mostra o alcance físico da transmissão direta.

**Dados reais para outra rede.** Prepare uma base com a topologia dela. A referência passa a ser o hub, e entram também as estações mais próximas de cada nó, em qualquer UF:

```bash
python preparar_dados_reais.py --sem-baixar --topologia outra_rede.kmz --hub "Nome do PoP" \
    --saida dados/reais/base_outra.csv
python cenario_rede.py --topologia outra_rede.kmz --hub "Nome do PoP" --nome outra \
    --dados reais --base dados/reais/base_outra.csv
```

`--sem-baixar` reaproveita os zips já baixados (o INMET e o INPE cobrem o Brasil inteiro).

## 3. Requisitos

| Item | Versão testada | Observação |
|---|---|---|
| Sistema operacional | Linux ou macOS | O NetSquid **não** suporta Windows nativo. No Windows, use **WSL2** |
| Python | 3.12 | |
| NetSquid | 1.1.8 | Exige conta gratuita (ver abaixo) |
| PennyLane | 0.45.x | |
| NumPy | **1.26.4** | NumPy 2.x quebra a extensão compilada do NetSquid |
| Matplotlib | ≥ 3.7 | O código é compatível com ≥ 3.9 (`tick_labels`) |
| pandas | ≥ 2.0 e < 3 | Usado na exportação dos CSVs. O pandas 3 exige NumPy 2 |

**O NetSquid é obrigatório.** Sem ele, o programa encerra com uma mensagem de erro explicando como instalar.

---

## 4. Instalação passo a passo

### 4.1 Crie a conta no NetSquid

O NetSquid é distribuído por um índice de pacotes próprio, com acesso mediante conta **gratuita**:

1. Acesse <https://netsquid.org> e crie uma conta.
2. Guarde seu usuário e senha. Eles serão pedidos na instalação.

### 4.2 Clone o repositório

```bash
git clone https://github.com/<seu-usuario>/qfl-innetwork.git
cd qfl-innetwork
```

### 4.3 Crie e ative um ambiente virtual

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

### 4.4 Instale as dependências comuns

```bash
pip install -r requirements.txt
```

Isso instala `numpy==1.26.4`, `pennylane`, `matplotlib` e `pandas`.

### 4.5 Instale o NetSquid

```bash
pip install --extra-index-url https://pypi.netsquid.org netsquid
```

O `pip` pedirá o usuário e a senha da sua conta. Se preferir informar as credenciais na própria URL:

```bash
pip install --extra-index-url https://<usuario>:<senha>@pypi.netsquid.org netsquid
```

> **Segurança:** nunca grave usuário e senha em arquivos versionados, scripts ou no histórico compartilhado. O `requirements.txt` deste repositório intencionalmente **não** inclui o NetSquid.

### 4.6 Confira a instalação

```bash
python -c "import netsquid, pennylane, numpy; print('NetSquid', netsquid.__version__); print('PennyLane', pennylane.version()); print('NumPy', numpy.__version__)"
```

A saída esperada é algo como `NetSquid 1.1.8`, `PennyLane 0.45.x` e `NumPy 1.26.4`.

### 4.7 Usuários de Windows

Instale o WSL2 com uma distribuição Ubuntu, abra o terminal do Ubuntu e siga os passos 4.2 a 4.6 dentro dele.

---

## 5. Como executar

### Cenário de Belém

```bash
python cenario_belem.py
```

O script executa, em ordem:

1. **Rede quântica:** mede fidelidade e latência de cada enlace com o NetSquid;
2. **Experimentos:** federado com transmissão ideal, federado com transmissão quântica e baseline centralizado, repetidos em várias seeds, mais as varreduras controladas (robustez e heatmap);
3. **Teste estatístico:** t pareado entre transmissão ideal e quântica;
4. **Exportação:** CSVs;
5. **Gráficos:** dois painéis.

### Todas as execuções num script

```bash
bash rodar_experimentos.sh dados          # baixa e prepara INMET + INPE (uma vez)
bash rodar_experimentos.sh rapido         # teste de ponta a ponta (~5 min)
nohup bash rodar_experimentos.sh artigo > artigo.log 2>&1 &
nohup bash rodar_experimentos.sh dissertacao > dissertacao.log 2>&1 &
```

| Alvo | O que roda | Pastas de saída |
|---|---|---|
| `artigo` | MetroBel 10/30/50 nós, dados reais, setup robusto | `resultados_artigo_reais/` |
| `dissertacao` | Belém (sintético e real); MetroBel 10/30/50 sintético, real, real com total de dados fixo e real com perda de emendas | `resultados_diss_*` |

Cada pasta recebe `ambiente.txt` com as versões exatas dos pacotes. Com `PARALELO=1`, as três escalas rodam ao mesmo tempo (indicado para 4 núcleos ou mais).

### Teste rápido

Serve para conferir a instalação e o fluxo de ponta a ponta em poucos minutos. Os números **não** servem para o artigo: são poucas seeds, poucas rodadas e poucos nós.

Tudo de uma vez:

```bash
bash rodar_experimentos.sh rapido
```

Ou cada cenário separadamente:

```bash
# só a topologia (sem treino, segundos): confere a leitura do KMZ e as distâncias
python cenario_metrobel.py --so-topologia --outdir teste_rapido

# MetroBel, dados sintéticos, 3 nós
python cenario_metrobel.py --n-nos 3 --seeds 2 --rodadas 2 --outdir teste_rapido

# MetroBel, dados reais (exige a base de "bash rodar_experimentos.sh dados")
python cenario_metrobel.py --dados reais --n-nos 3 --seeds 2 --rodadas 2 --outdir teste_rapido_reais

# duas escalas e comparação entre elas
python cenario_metrobel.py --dados reais --n-nos 3 6 --seeds 2 --rodadas 2 --outdir teste_rapido_escalas
python comparar_escalas.py teste_rapido_escalas

# Belém (5 nós), dados reais
python cenario_belem.py --dados reais --seeds 2 --rodadas 2 --outdir teste_rapido_belem

# outra rede (exemplo em CSV), dados sintéticos
python cenario_rede.py --topologia dados/topologias/exemplo_para_nos.csv \
    --enlaces dados/topologias/exemplo_para_enlaces.csv --nome para \
    --n-nos 3 --seeds 2 --rodadas 2 --outdir teste_rapido_para
```

Se terminar sem erro e a pasta tiver `painel_rede_real.png`, `avaliacao_por_no.png` e `csv/acuracia_final.csv`, o ambiente está pronto para as execuções robustas.

### Cenário MetroBel (topologia real, todos os nós)

```bash
python cenario_metrobel.py --so-topologia     # só distâncias + mapa, sem NetSquid (segundos)
python cenario_metrobel.py                    # pipeline completo com os 50 nós
```

#### Estudo de escala: 10, 30 e 50 nós

```bash
python cenario_metrobel.py --n-nos 10 30 50     # roda as três escalas em sequência
python comparar_escalas.py resultados_metrobel  # junta e compara
```

Cada escala usa os N nós **mais próximos do hub** pela distância de fibra e vai para sua pasta (`resultados_metrobel/n10/`, `n30/`, `n50/`), com todos os painéis, mapas e CSVs. Os CSVs ganham as colunas `cenario` e `n_nos`. O `comparar_escalas.py` gera `comparacao_escalas.csv` (uma linha por escala) e `comparacao_escalas.png` com: acurácia final por escala, custo da transmissão quântica (Δ ideal − quântico, com IC 95 %), fidelidades dos enlaces e convergência.

| Escala | Nós incluídos | Distância máxima de fibra |
|---|---|---|
| 10 | UFPA-CTIC até EMBRAPA | 5,2 km |
| 30 | … até UFPA-NMT | 10,1 km |
| 50 | todos, até PRODEPA | 27,5 km |

Por padrão cada nó tem `N_LOCAL` amostras, então mais nós significa mais dados no total, como numa rede real em que cada estação traz seus sensores. Para isolar o efeito da rede, use `--amostras-totais 700`: o total fica fixo e é dividido entre os nós.

Opções úteis:

| Opção | Efeito |
|---|---|
| `--n-nos 10 30 50` | estudo de escala (um ou vários valores) |
| `--amostras-totais 700` | total de amostras fixo, dividido entre os nós |
| `--categorias "Instituição RNP"` | só as instituições da RNP (37 nós) |
| `--max-km 10` | só nós até 10 km de fibra |
| `--seeds 30 --rodadas 8` | setup de publicação |
| `--perda-emenda-db 0.1` | soma 0,1 dB por caixa de emenda no caminho |
| `--incluir-licitacao` | inclui as rotas de licitação no grafo |
| `--kmz outro.kmz --hub "Nome do site"` | outra rede, outro hub |

Com 50 nós, cada rodada federada custa cerca de 8 s (medido em CPU comum); o custo cresce de forma aproximadamente linear com o número de nós. Com os valores padrão (10 seeds), estime da ordem de 15 min para 10 nós, 40 min para 30 e 1 h para 50, ou seja, cerca de 2 h para o estudo de escala completo. Com 30 seeds, multiplique por 2,5 a 3.

### Execução genérica (topologia padrão)

```bash
python main.py
```

Usa a topologia padrão do `Config` (cenário amazônico de longa distância). Para o seu próprio cenário, crie um script como o `cenario_belem.py`.

### Tempo de execução

O tempo cresce de forma aproximadamente linear com `N_SEEDS`, `RODADAS` e o número de nós. Para validar a instalação, comece com os valores padrão (10 seeds) e só depois aumente para o setup de publicação (seção 8).

---

## 6. O que o experimento produz

Tudo é salvo em `resultados_belem/`.

### Gráficos

| Arquivo | Conteúdo | Rede usada |
|---|---|---|
| `painel_rede_real.png` | **(A)** convergência ± desvio, **(B)** acurácia final (boxplot), **(C)** erro de recuperação por nó, **(F)** ângulo enviado × recuperado | **Real**: fidelidades medidas pelo NetSquid em cada nó |
| `painel_rede_uniforme.png` | **(D)** robustez (acurácia × fidelidade), **(E)** heatmap fidelidade × shots | **Uniforme**: todos os nós com a mesma fidelidade, para isolar a variável |
| `avaliacao_por_no.png` | acurácia do modelo **global** (federado ideal e quântico) no teste de **cada nó**, com a estação e a fidelidade do enlace | **Real** |
| `mapa_distancias.png`, `mapa_topologia.png` | a topologia, com os nós coloridos pela distância de fibra e pela fidelidade medida | **Real** (cenários com topologia) |

O boxplot **(B)** inclui uma quarta caixa, **clássico**: uma regressão logística treinada de forma centralizada com os mesmos dados e avaliada no mesmo teste. Ela mostra quanto um modelo clássico simples acerta na mesma tarefa.

**Rótulos.** Para não poluir as figuras, os gráficos e mapas identificam os nós só por número: **Nó 1** é o mais próximo do hub em fibra, e assim por diante (com muitos nós, só o número). Os nomes dos sites e as estações do INMET aparecem no terminal, numa legenda impressa logo após a medição do NetSquid, e na coluna `no_num` de `rede.csv`, `topologia_<nome>.csv` e `mapeamento_nos_estacoes.csv`. No fim da execução, o terminal também mostra a acurácia do modelo global no teste de cada nó. No painel (C), a cor de cada nó segue os limiares abaixo.

**Limiares de fidelidade (literatura).** F é a fidelidade do par emaranhado em relação ao estado de Bell ideal (estado de Werner); um fóton perdido conta como F = 0,25, o estado totalmente misturado.

| Limiar | Significado | Referência |
|---|---|---|
| F > (1 + 3/√2)/4 ≈ 0,78 | o par viola a desigualdade de Bell-CHSH (verde) | Horodecki, Horodecki e Horodecki, *Phys. Lett. A* 200, 340 (1995); Werner, *Phys. Rev. A* 40, 4277 (1989) |
| F > 0,5 | o par é emaranhado, e o teletransporte, com fidelidade (2F + 1)/3, supera o limite clássico de 2/3 (âmbar entre 0,5 e 0,78) | Werner (1989); Horodecki, Horodecki e Horodecki, *Phys. Rev. A* 60, 1888 (1999); Massar e Popescu, *Phys. Rev. Lett.* 74, 1259 (1995) |
| F ≤ 0,5 | o par é separável: não há vantagem quântica no canal (vermelho) | Werner (1989); Bennett et al., *Phys. Rev. Lett.* 76, 722 (1996) |

O acoplamento rede → aprendizado usa p = 1 − F no canal despolarizante. Essa relação é exata: teletransportar um qubit com um par de Werner de fidelidade F equivale a um canal despolarizante que encolhe o vetor de Bloch por (4F − 1)/3 (Bowen e Bose, *Phys. Rev. Lett.* 87, 267901, 2001), e o `DepolarizingChannel(p)` do PennyLane encolhe por 1 − 4p/3. A varredura de robustez (D) desce até F = 0,25 com o mesmo acoplamento da rede real (shots = 256·F³), e o heatmap (E) é a média de 3 seeds por célula.

**Por que dois tipos de rede?** A rede **real** retrata o sistema concreto. A rede **uniforme** é um experimento controlado: variando só a fidelidade (e os shots), é possível atribuir a causa de qualquer mudança na acurácia, o que não seria possível com cinco fidelidades diferentes ao mesmo tempo.

### CSVs (`resultados_belem/csv/`)

Todos os arquivos têm as colunas `modelo` e `agregador`, para que você execute variações, concatene os resultados e compare.

| Arquivo | Conteúdo |
|---|---|
| `rede.csv` | Distância, fidelidade, latência, ruído `p` e shots por nó |
| `acuracia_final.csv` | Acurácia, precisão, revocação, F1 e AUC por seed e método (centralizado, federado ideal, federado quântico, clássico) |
| `avaliacao_por_no.csv` | Acurácia e F1 do modelo global no teste de cada nó, com estação, distância e fidelidade |
| `convergencia.csv` | Acurácia por rodada, seed e método |
| `erro_por_no.csv` | Média, desvio, mediana e quartis do erro de recuperação por nó |
| `robustez.csv` | Acurácia média ± desvio em função da fidelidade |
| `heatmap.csv` | Acurácia por combinação (fidelidade, shots) |
| `resumo.csv` | Médias finais, F1 e AUC por método, acurácia clássica e teste estatístico |
| `mapeamento_nos_estacoes.csv` | (dados reais) estação do INMET de cada nó e modo de associação; fica na pasta de resultados |

Exemplo de comparação entre execuções:

```python
import glob
import pandas as pd

df = pd.concat(pd.read_csv(f) for f in glob.glob("resultados_*/csv/acuracia_final.csv"))
print(df.groupby(["modelo", "agregador", "metodo"]).acuracia.agg(["mean", "std"]).round(3))
```

---

## 7. Como funciona (resumo técnico)

### Rede quântica (NetSquid)

Para cada nó, o código cria um canal de fibra com três modelos físicos: atraso (`FibreDelayModel`), perda de fótons (`FibreLossModel`, 0,2 dB/km) e descoerência (`DepolarNoiseModel`). Um par de Bell |Φ⁺⟩ é gerado, um dos qubits viaja pelo canal e a **fidelidade** do par recebido é medida. O processo é repetido `N_RUNS_NET` vezes (Monte Carlo) e a média é usada. Um fóton perdido conta como estado maximamente misto (F = 0,25).

### Acoplamento rede → aprendizado

Passando um qubit de um par de Bell por um canal despolarizante de intensidade `p`, a fidelidade do par é exatamente `F = 1 − p`. Como é essa fidelidade que o NetSquid mede, o ruído injetado no circuito é:

```
p = 1 − F
```

O orçamento de medições (shots) de cada nó também cai com a qualidade do enlace: `shots = max(8, BASE_SHOTS · F³)`.

### Modelo (PennyLane)

Classificador Quântico Variacional (VQC):

- **Codificação:** `AngleEmbedding` (rotações RY), uma *feature* por qubit;
- **Parte treinável:** `StronglyEntanglingLayers`;
- **Leitura:** valor esperado ⟨Z₀⟩, cujo sinal define a classe;
- **Dimensões:** 4 qubits × 4 camadas × 3 ângulos = **48 parâmetros**;
- **Treino:** Adam, com *backpropagation* no simulador.

### Agregação via estados quânticos

Cada parâmetro θ é codificado em `RY(θ)|0⟩`, passa pelo canal despolarizante do enlace do seu nó e é medido pelo hub (⟨Z⟩ e ⟨X⟩, com número finito de shots). O ângulo é recuperado por:

```
θ̂ = atan2(⟨X⟩, ⟨Z⟩)
```

O ruído despolarizante encolhe ⟨Z⟩ e ⟨X⟩ pelo mesmo fator, que se cancela na razão. O que degrada de fato a recuperação é a variância da medição com shots finitos, que piora conforme o enlace piora. Depois da recuperação, o hub faz a média dos nós (FedAvg).

### Métodos comparados

| Método | O que representa |
|---|---|
| **Centralizado** | Todos os dados reunidos em um só lugar (referência sem federação) |
| **Federado ideal** | Federado com transmissão perfeita dos parâmetros (referência sem ruído de rede) |
| **Federado quântico** | Federado com os parâmetros transmitidos pela rede quântica simulada |
| **Clássico** | Regressão logística centralizada nos mesmos dados (referência fora do QML) |

**Métricas.** Para cada método: acurácia, precisão, revocação e F1 da classe "houve foco" (+1) e AUC (área sob a curva ROC, a partir do escore contínuo do modelo). Com dados reais, o teste é balanceado; mesmo assim, revocação e F1 mostram se o modelo deixa passar os dias com foco, o que a acurácia sozinha esconde.

---

## 8. Configuração

Todos os parâmetros ficam na dataclass `Config` (`qfl_innetwork/config.py`).

| Parâmetro | Padrão | Significado |
|---|---|---|
| `N_QUBITS` | 4 | Qubits do circuito (= número de *features*) |
| `N_LAYERS` | 4 | Camadas do ansatz |
| `LR` | 0,15 | Taxa de aprendizado do Adam |
| `EPOCAS_LOC` | 6 | Épocas de treino local por rodada |
| `RODADAS` | 5 | Rodadas federadas |
| `BASE_SHOTS` | 256 | Shots do melhor enlace |
| `N_RUNS_NET` | 80 | Repetições Monte Carlo por enlace (NetSquid) |
| `N_SEEDS` | 10 | Repetições do experimento (estatística) |
| `N_LOCAL` | 70 | Amostras por nó |
| `N_TESTE` | 120 | Amostras do conjunto de teste global |
| `TOPOLOGIA` | Amazônia (4 nós) | Lista `(rótulo, local, distância_km)` |
| `OUTDIR` | `resultados` | Pasta de saída |

### Setup sugerido para resultados de publicação

Pela linha de comando, no cenário MetroBel:

```bash
python cenario_metrobel.py --n-nos 10 30 50 --seeds 30 --rodadas 8 \
    --runs-net 150 --amostras-por-no 100 --n-teste 300
python comparar_escalas.py resultados_metrobel
```

As sementes do treino e do NetSquid são fixas (`SEED` no `Config`), então a mesma configuração reproduz os mesmos números. Guarde também as versões do ambiente com `python -m pip freeze > resultados_metrobel/ambiente.txt`.

Ou, editando o `Config` diretamente:

Para intervalos de confiança mais apertados, mude apenas os parâmetros que aumentam o rigor estatístico, sem alterar o fenômeno:

```python
cfg = Config(
    TOPOLOGIA=TOPOLOGIA_BELEM,
    OUTDIR="resultados_belem",
    RODADAS=8,
    N_RUNS_NET=150,
    N_SEEDS=30,      # mínimo usual para reportar média ± desvio
    N_LOCAL=100,
    N_TESTE=300,     # reduz bastante o intervalo de confiança da acurácia
)
```

---

## 9. Estrutura do repositório

```
qfl-innetwork/
├── README.md
├── requirements.txt
├── main.py                    # execução genérica (topologia padrão)
├── cenario_belem.py           # cenário de Belém (5 nós, distâncias informadas)
├── cenario_rede.py            # QFL sobre a topologia de qualquer rede (KMZ, KML ou CSV)
├── cenario_metrobel.py        # atalho: cenario_rede.py com a topologia da MetroBel
├── comparar_escalas.py        # compara as execuções de 10, 30 e 50 nós
├── preparar_dados_reais.py    # baixa INMET + INPE e monta a base diária real
├── rodar_experimentos.sh      # execuções de teste, artigo e dissertação
├── dados/
│   ├── Backbone_MetroBelem_1.kmz   # projeto de fibra da MetroBel (não versionado)
│   ├── topologias/                 # exemplos de topologia em CSV (rede hipotética no Pará)
│   ├── brutos/                     # zips baixados do INMET e do INPE (não versionado)
│   └── reais/                      # base diária real gerada (não versionada)
└── qfl_innetwork/
    ├── config.py              # setup: dataclass Config
    ├── netsquid_backend.py    # rede quântica + acoplamento p = 1 − F
    ├── qml.py                 # BaseQMLModel, VQCModel, QNNModel
    ├── federated.py           # transmissão + agregação + laço federado
    ├── data.py                # dados sintéticos (FonteSintetica)
    ├── dados_reais.py         # INMET + INPE → base diária → FonteReal
    ├── cli_dados.py           # opções --dados/--base/--features dos cenários
    ├── experiments.py         # coleta (seeds, robustez, heatmap, scatter)
    ├── analysis.py            # teste estatístico (t pareado)
    ├── export.py              # exportação dos CSVs
    ├── plots.py               # painéis de gráficos e mapa da topologia
    └── topologia_kmz.py       # KMZ → grafo de fibra → distância real por nó
```

---

## 10. Como estender

O projeto foi modularizado para você trocar componentes sem reescrever o restante.

### Trocar o modelo (por exemplo, VQC → QNN)

No script de execução (`cenario_belem.py` ou `main.py`):

```python
from qfl_innetwork.qml import QNNModel

model = QNNModel(cfg.N_QUBITS, cfg.N_LAYERS)   # em vez de VQCModel
```

O `QNNModel` incluído é um ponto de partida: usa *data re-uploading* sobre o mesmo ansatz do VQC. Para uma QNN própria, crie uma subclasse de `BaseQMLModel` e implemente o circuito.

### Trocar a estratégia de agregação

```python
from qfl_innetwork.federated import FedMedian

aggregator = FedMedian()   # em vez de FedAvg()
```

Para criar a sua, herde de `BaseAggregator` e implemente `aggregate(lista_pesos, tamanhos=None)`. Exemplos naturais: média aparada, Krum, média ponderada pela fidelidade do enlace, FedProx.

### Trocar a transmissão

`IdealTransmission` (sem ruído) e `QuantumStateTransmission` (estados quânticos) seguem a interface `BaseTransmission`. Você pode implementar, por exemplo, uma transmissão clássica com quantização para servir de baseline.

### Trocar a topologia

Edite a lista de nós (rótulo, local, distância em km). Nada mais precisa mudar: fidelidade, shots, partições de dados, gráficos e CSVs se ajustam ao número de nós.

Para usar o traçado real de uma rede, carregue o KMZ/KML do projeto de fibra:

```python
from qfl_innetwork.topologia_kmz import carregar_topologia_kmz

topo = carregar_topologia_kmz("dados/minha_rede.kmz", hub="Nome do site hub")
cfg = Config(TOPOLOGIA=topo.para_config())
```

Com mais de 12 nós, o painel da rede real passa a ter três linhas (o boxplot de erro ocupa a largura toda) e o scatter colore os pontos pela fidelidade, em vez de uma legenda por nó.

### Trocar os dados

Para outra base de dados, crie uma classe com dois métodos, `particoes(n_nos, n_local, semente)` e `teste(n_teste, semente, n_nos)`, que devolvem `X` escalado para `[0, π]` e `y` em `{−1, +1}`, e passe-a a `experiments.coletar(..., fonte=...)`. `FonteSintetica` (`data.py`) e `FonteReal` (`dados_reais.py`) servem de modelo.

### Comparar execuções

Use um `OUTDIR` e um `MODELO`/`AGREGADOR` diferentes em cada execução e compare os CSVs (exemplo na seção 6).

---

## 11. Solução de problemas

| Sintoma | Causa provável | Solução |
|---|---|---|
| `ERRO: este projeto EXIGE o NetSquid` | NetSquid não instalado | Siga a seção 4.5 |
| `only 0-dimensional arrays can be converted to Python scalars`, ou outro erro ao importar o `netsquid` | NumPy 2.x instalado (o NetSquid ainda depende do NumPy 1.x) | `python -m pip install "numpy==1.26.4"` |
| `Please upgrade numpy to >= 2.0.2 to use this pandas version` | pandas 3.x, que exige NumPy 2 | `python -m pip install "pandas>=2.0,<3"` |
| `pip` não encontra o `netsquid` ou retorna erro 401 | Credenciais ausentes ou incorretas | Confirme usuário e senha da conta em netsquid.org |
| `netsquid` não instala no Windows | Sem suporte nativo | Use WSL2 |
| `TypeError: boxplot() got an unexpected keyword argument 'labels'` | Matplotlib ≥ 3.9 | Já tratado em `plots.py` (detecção automática de versão). Se aparecer, atualize o repositório |
| Execução muito lenta | `N_SEEDS`, `RODADAS` ou número de nós altos | Reduza para depurar e aumente só na execução final |
| Fidelidades muito baixas em enlaces longos | Perda de fibra padrão (0,2 dB/km) | Comportamento físico esperado. Veja a seção 12 |

---

## 12. Limitações conhecidas

- **Dados reais: o que o rótulo mede.** O rótulo vem de focos detectados pelo satélite de referência do INPE, que não vê queimadas pequenas ou encobertas por nuvem; é um indicador de ocorrência de fogo, não um registro completo de incêndios. A associação de cada nó da MetroBel a uma estação do INMET é uma escolha de modelagem: os nós representam pontos que agregam dados de sensores regionais.
- **Dados sintéticos (padrão).** Sem `--dados reais`, as partições são sintéticas e IID.
- **Sem repetidores ou purificação.** Em distâncias longas (dezenas de km) a perda da fibra padrão degrada o enlace a ponto de destruir o aprendizado. A escala metropolitana de Belém evita esse regime, mas a modelagem de purificação de emaranhamento e de repetidores é trabalho futuro.
- **Escala do simulador.** A simulação com ruído usa matriz densidade, cujo custo cresce exponencialmente com o número de qubits. Por isso o modelo usa 4 qubits.
- **Heatmap com rodadas fixas.** Em `experiments.py`, o bloco do heatmap usa 4 rodadas federadas fixas, independentemente de `RODADAS`. Isso mantém o heatmap comparável entre execuções, mas vale saber ao variar `RODADAS`.
- **Perda contada como fidelidade.** Um fóton perdido entra na média como estado maximamente misto (F = 0,25). Por isso, nas distâncias reais da MetroBel, a perda da fibra domina a fidelidade: pelo modelo de canal atual, cerca de metade dos 50 nós fica abaixo de F = 0,75 (limite por volta de 8,6 km de fibra). Em distribuição de emaranhamento anunciada (*heralded*), a perda reduziria a taxa de pares, não a fidelidade de cada par.
- **Emendas.** `n_emendas` conta as caixas de emenda por onde o caminho passa; nem toda fibra é cortada em cada caixa, então é um limite superior. A perda de emendas fica desligada por padrão (`--perda-emenda-db`).
- **Comparações com poucas seeds.** Com `N_SEEDS` baixo, é comum que o federado quântico supere o ideal por acaso. Para conclusões, use 30 seeds ou mais.

---

## 13. Autoria, licença e citação

**Autor:** Mateus Bastos Araújo, Programa de Pós-Graduação em Ciência da Computação, Universidade Federal do Pará (UFPA).

**Licença:** _a definir_ (sugestão: MIT ou Apache-2.0). Adicione o arquivo `LICENSE` antes de tornar o repositório público.

**Como citar:** _a preencher após a publicação do artigo/dissertação._

```bibtex
@misc{qfl_innetwork,
  author = {Araújo, Mateus Bastos},
  title  = {qfl-innetwork: Federated Quantum Machine Learning over Simulated Quantum Networks},
  year   = {2026},
  note   = {Código-fonte: https://github.com/<seu-usuario>/qfl-innetwork}
}
```

### Agradecimentos às ferramentas

[NetSquid](https://netsquid.org) (simulação de redes quânticas) e [PennyLane](https://pennylane.ai) (aprendizado de máquina quântico).
