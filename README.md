# Replicação: AoI em redes BackCom-NOMA com STAR-RIS

Replicação em Python/NumPy do artigo *Age of Information Minimization in STAR-RIS-Assisted BackCom-NOMA Networks*
(Haider, Mahmood, Jung, Hassan, Gidlund — IEEE Wireless Communications Letters, 2026), usada como base para os
projetos de Ambient IoT.

> **Replicação qualitativa.** O artigo não publica geometria, perda de percurso, ruído, tamanho do pacote, custos de
> energia, comprimento do episódio, pesos da recompensa nem hiperparâmetros. Esses valores são **assumidos** e estão
> marcados como `ASSUMED` em `src/aoi/env.py` (`Params`), calibrados só para reproduzir o ponto de operação do artigo.

## 1. O que o artigo faz
- **Cenário:** um emissor de portadora (CE), K pares de sensores backscatter (BSN) e um receptor (BR). Cada par tem um BSN
  r_k na zona de reflexão do STAR-RIS (com enlace direto ao BR) e um BSN t_k na zona de transmissão (só alcança o BR via
  STAR-RIS, pois o enlace direto é bloqueado).
- **Por slot:** um par dominante é escolhido; os dois BSNs retroespalham ao mesmo tempo (NOMA, com SIC no BR). Cada BSN
  só transmite se a bateria cobrir o consumo ativo (senão há *energy outage*). Os ociosos colhem energia da portadora.
- **Sucesso e AoI:** o pacote é entregue se os bits entregues D ≥ L; o sucesso zera a AoI do BSN, caso contrário ela
  cresce 1 (saturando em `A_max`).
- **Problema:** minimizar a AoI média escolhendo (par, coeficientes de reflexão β, fases do STAR-RIS) sob restrições de
  energia e SIC. É um problema misto discreto-contínuo e estocástico.
- **Solução (HDRL com PPO):** política hierárquica. O **HLC** escolhe o par e β a partir do estado (AoI, bateria, canais,
  histórico); o **LLC** escolhe as fases a partir de uma observação comprimida da CSI do par escolhido. Treino
  centralizado, execução rápida (sem otimização por slot).
- **Comparações:** A2C, SAC, TD3, PPO-AO (PPO para o par; β e fases por otimização), Exhaustive e Random; latência
  online × K e N; varreduras em Pc, d_t, N e K.

## 2. Estrutura do projeto
```
.
├── README.md
├── requirements.txt        # numpy, matplotlib
├── .env.example            # modelo de configuração (copie para .env)
├── .env                    # configuração local (NÃO é versionado)
├── .gitignore
├── src/aoi/
│   ├── config.py           # leitura do .env / variáveis de ambiente
│   ├── env.py              # ambiente BackCom-NOMA STAR-RIS (Params, canais, SIC, energia, AoI, recompensa)
│   ├── baselines.py        # Random, Exhaustive, alinhamento de fase em forma fechada, busca de β
│   └── ppo.py              # PPO/A2C em NumPy, política hierárquica HLC/LLC, early stopping
├── scripts/
│   ├── train.py            # treina um agente
│   └── evaluate.py         # avalia, gera tabelas e figuras
└── results/
    ├── checkpoints/        # pesos treinados (.pkl)       — ignorado pelo git
    ├── histories/          # AoI por iteração (.npy)      — ignorado pelo git
    ├── logs/               # logs de treino               — ignorado pelo git
    ├── metrics/            # results.json, train_*.json   — versionado
    └── figures/            # fig2, fig3, fig4             — versionado
```

## 3. Como executar
```bash
python -m venv .venv && source .venv/bin/activate      # opcional
pip install -r requirements.txt
cp .env.example .env                                    # ajuste se quiser

# treinos (nesta ordem de custo: ~4 min, ~10 min, ~24 min numa CPU de 2 núcleos)
python scripts/train.py --name ppo_ao   --mode ao   --algo ppo --iters 300 --sep-adv 0 --lr-final-frac 1.0
python scripts/train.py --name hdrl_a2c --mode hdrl --algo a2c
python scripts/train.py --name hdrl_ppo --mode hdrl --algo ppo

# avaliação + figuras (use --skip-latency / --skip-sweeps para rodar mais rápido)
python scripts/evaluate.py
```
Os padrões de `train.py` vêm do `.env`; flags de linha de comando têm prioridade. Rode `python scripts/train.py -h` para
ver todas. Os parâmetros do sistema podem ser alterados sem editar código: `PARAM_PC=0.26`, `PARAM_N=32`, `PARAM_K=4`...

### Variáveis do `.env`
| Variável | Padrão | Função |
|---|---|---|
| `SEED`, `ENV_SEED` | 3, 11 | sementes do agente e do ambiente de treino |
| `N_ENVS`, `ITERS`, `HIDDEN` | 32, 1200, 256 | ambientes em paralelo, iterações, neurônios |
| `RESULTS_DIR` | `results` | raiz das saídas |
| `LR`, `LR_LLC`, `LR_FINAL_FRAC` | 3e-4, 6e-4, 0.3 | taxas de aprendizado e decaimento linear |
| `SEPARATE_ADV`, `GAMMA_LLC` | true, 0.3 | vantagem própria e crítico de curto horizonte para o LLC |
| `STOP_*` | ver abaixo | early stopping |
| `PARAM_<CAMPO>` | — | sobrescreve qualquer campo de `Params` |

## 4. Early stopping (stop loss) e melhor época
Medido sobre a AoI de treino suavizada (média móvel de `STOP_WINDOW` iterações):
- A cada nova melhor AoI suavizada (melhora maior que `STOP_MIN_DELTA`) guarda-se um *snapshot* de todos os pesos
  (políticas, críticos e desvios-padrão).
- **Instabilidade:** se a AoI suavizada ficar acima de `melhor × (1 + STOP_DIVERGENCE_TOL)` por
  `STOP_DIVERGENCE_PATIENCE` iterações seguidas, ou se aparecerem valores não finitos, o treino para.
- **Platô:** para após `STOP_PLATEAU_PATIENCE` iterações sem novo melhor (0 desliga).
- Ao terminar (parando ou não), **os pesos da melhor iteração são restaurados** antes de salvar o checkpoint. O motivo
  da parada e a melhor iteração ficam em `results/metrics/train_<nome>.json` e no log. `--no-stop` desliga as paradas
  (os melhores pesos ainda são restaurados).

Verificação: um A2C com taxas de aprendizado altas (`--lr 1e-3 --lr-llc 2e-3`) divergiu e foi interrompido na iteração 90
(`unstable: smoothed AoI 15.25 > 12.10 for 40 iterations`), restaurando a melhor iteração (37). Nos treinos finais, o
HDRL-A2C oscilou sem passar do limite de 15% e teve os pesos da iteração 910 restaurados.

## 5. Resultados (Pc = 0,2 W, K = 3, N = 16; ações amostradas)
| Método | AoI média | AoI r_k | AoI t_k | EH (J/slot) | Outage ativo | Melhor iteração |
|---|---|---|---|---|---|---|
| Random | 10,99 | 3,84 | 18,14 | 1,24e-5 | 0,48 | — |
| HDRL-A2C | 7,42 | 2,97 | 11,87 | 1,23e-5 | 0,38 | 910 |
| **HDRL-PPO (proposto)** | **5,46** | 3,19 | 7,74 | 1,22e-5 | 0,39 | 1103 |
| Exhaustive | 4,74 | 2,86 | 6,63 | 1,32e-5 | 0,41 | — |
| PPO-AO | 4,59 | 2,92 | 6,27 | 1,30e-5 | 0,36 | 281 |

O artigo reporta ~5,5 para o HDRL-PPO. A ordem entre os métodos é a mesma (Exhaustive/PPO-AO < HDRL-PPO < A2C < Random).
Figuras em `results/figures/`: `fig3_convergence.png` (convergência, com a iteração restaurada marcada),
`fig4_sweeps.png` (AoI e EH × Pc para vários d_t e N; AoI × K) e `fig2_latency.png`.

## 6. O que mudou para chegar perto do artigo
O HDRL-PPO passou de 6,3 para 5,46 de AoI. Mudanças (em `src/aoi/ppo.py`, ativas por padrão via `.env`):
1. **Vantagem própria para o LLC** (`SEPARATE_ADV`): razões independentes por nível e um crítico de curto horizonte
   (`GAMMA_LLC=0.3`), já que a fase do STAR-RIS afeta só o slot atual. Foi a mudança que mais ajudou.
2. **Decaimento linear da taxa de aprendizado** até 30% do valor inicial.
3. Calibração do enlace: pacote maior (`L_bits=4.5e5`) e `d_t=5.5 m`, para o sucesso do t_k depender da qualidade do
   alinhamento de fase, como no artigo (o efeito de N na AoI aparece de forma visível).
4. Termo de qualidade do canal efetivo na recompensa (`wH=0.5`), coerente com os termos de canal efetivo do U_S do artigo.

## 7. Limitações e diferenças em relação ao artigo
- Todos os parâmetros "ASSUMED" são meus; os números absolutos não são comparáveis em escala, só tendências e ordem.
- A observação do LLC (fases em cascata do par escolhido relativas à fase do enlace direto) é escolha minha; o artigo diz só
  "observação comprimida".
- **SAC e TD3 não foram implementados.** O A2C usa um crítico e treino mais simples e oscila bastante.
- As varreduras da Fig. 4 usam o Exhaustive como referência (o RL não é retreinado a cada ponto). Com d_t = 12 m a AoI do
  t_k satura em `A_max` porque o enlace fica inviável nesta calibração.
- Latência (Fig. 2) depende da máquina: HDRL ≈ 0,16 ms (quase constante em K e N), PPO-AO ≈ 1,3–1,7 ms,
  Exhaustive de 3,4 ms (K = 2) a 16,5 ms (K = 10). O artigo reporta 6,34× e 92,78× a latência do PPO.
- O Exhaustive é guloso de 1 passo (não considera energia futura), por isso o PPO-AO pode superá-lo.
- PyTorch não é necessário: PPO/A2C/MLP estão em NumPy puro (mais lento, sem GPU).

## 8. Próximos passos sugeridos
- Adaptar canal e estado para os dispositivos do 3GPP (Device 1, 2a, 2b) e acesso disparado pelo leitor.
- Implementar SAC/TD3 se precisar das mesmas curvas do artigo.
- Retreinar o RL por ponto das varreduras da Fig. 4 e variar K, N e Pc no treino.

## 9. Segunda implementação: `aoi_hdrl/` (PyTorch)
Outra reimplementação do mesmo artigo, independente de `src/aoi/`, com um script por modelo, em código corrido:

| Arquivo | Conteúdo |
|---|---|
| `aoi_hdrl/desafio_aiot.py` | HDRL-PPO com melhorias: early-stop por KL no LLC e recompensa de alinhamento das fases |
| `aoi_hdrl/base_artigo.py` | mesmo modelo sem as melhorias (linha de base) |
| `aoi_hdrl/results/` | log e curva de um treino de 600 episódios do modelo **sem** melhorias |

```bash
pip install torch                           # além do requirements.txt
cd aoi_hdrl
python desafio_aiot.py --test               # testes das equações
python desafio_aiot.py --episodes 1000 --out results_melhorado
python base_artigo.py --episodes 1000       # saídas em results_base/
```
`python desafio_aiot.py -h` lista as opções.

Resultados (K = 3, N = 16, Pc = 1 W, 20 episódios de avaliação determinística):

| Modelo | AoI média |
|---|---|
| Random | 10,55 |
| Sem melhorias | 9,77 |
| Com melhorias (1000 episódios, média de 3 seeds) | 6,31 |

**Não compare com a tabela da seção 5:** geometria, ruído, pacote e energia são diferentes. Outra diferença é a
observação do LLC: aqui ele não vê o canal do slot, só o estado, a decisão do HLC e as fases anteriores; em `src/aoi/`
ele recebe as fases e magnitudes do canal em cascata por elemento.
