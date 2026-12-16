# Replicação em PyTorch (GPU): AoI em Redes BackCom-NOMA com STAR-RIS

Replicação completa em **PyTorch acelerado por GPU (CUDA)** do artigo *Age of Information Minimization in STAR-RIS-Assisted BackCom-NOMA Networks* (Haider, Mahmood, Jung, Hassan, Gidlund — *IEEE Wireless Communications Letters*, 2026), com suporte a todos os **7 algoritmos/benchmarks**, dimensões exatas do MDP ($27K$ / $25K + 4N$), recompensa completa da Eq. (13), treino por configuração nos *sweeps* da Fig. 4, **múltiplas seeds com bandas de confiança** e **estudo de ablação**.

> **Nota de transparência científica:** O artigo não publica geometria exata, constantes de path-loss, ruído, largura de banda, tamanho de pacote, custos de energia, comprimento do episódio, pesos da recompensa nem hiperparâmetros de DRL. Todos esses valores estão explicitamente marcados como `ASSUMED` em `src/aoi/env.py` (`Params`) e foram calibrados para reproduzir simultaneamente as âncoras quantitativas do artigo (active-outage ~50–60%, zero battery overflow em $B_{\max} \in [1.75, 7.00]\text{ mJ}$, EH na escala $10^{-5}\text{ J/slot}$, $d_t = 12\text{ m}$ sem saturar na Fig. 4a, escada $N = 16 > 32 > 64$ na Fig. 4b e ordenamento dos 7 métodos).

---

## 1. Estrutura do Projeto

```
.
├── README.md
├── TODO.md                         # Status da replicação vs. artigo
├── pyproject.toml                  # Pacote instalável e configuração pytest
├── requirements.txt                # torch, numpy, matplotlib, pytest
├── .env.example                    # Modelo de configuração (copie para .env)
├── .env                            # Configuração local (ignorado pelo git)
├── docs/                           # PDF do artigo original
├── src/aoi/
│   ├── config.py                   # Leitura de .env / variáveis de ambiente / auto-CUDA
│   ├── env.py                      # BackComEnv 100% PyTorch vetorizado em GPU (E=256, Eqs. 1-13, pc_range)
│   ├── baselines.py                # Random, Exhaustive vetorizado, alinhamento fechado e best_beta
│   ├── networks.py                 # MLPs ortogonais, DiagGaussian, SquashedGaussian (SAC), Deterministic (TD3), Twin-Q, GPUReplayBuffer
│   ├── checkpoint.py               # Checkpointing atômico estruturado (.pt) com pesos, otimizadores, Params e RNG
│   └── agents/
│       ├── __init__.py             # Factory `create_agent(algo, env, ...)`
│       ├── base.py                 # Loop unificado, early-stopping em RAM, logging CSV/NPZ e save/resume periódico
│       ├── on_policy.py            # HDRL-PPO, HDRL-A2C, PPO-AO
│       └── off_policy.py           # HDRL-SAC, HDRL-TD3 com PeriodicPhaseTwinQCritic e buffers 100% na GPU
├── scripts/
│   ├── calibrate.py                # Verifica âncoras físicas (outage, overflow=0, B_max, Fig. 4a/b/c)
│   ├── train.py                    # Treina qualquer agente com suporte a GPU, --pc-range e --resume
│   ├── evaluate.py                 # Avalia checkpoints (1 ou N seeds), treina sweeps Fig. 4 e gera Figs. 2, 3, 4 e B_max
│   ├── ablation.py                 # Estudo de ablação do HDRL-PPO (gera fig5_ablation.png e ablation.json)
│   └── run_all.py                  # Pipeline completo (5 agentes + sweeps Fig. 4 + multi-seed + ablação opcional)
├── tests/
│   ├── test_env.py                 # Testes unitários das Eqs. (1)-(8), 27K / 25K+4N e invariantes
│   └── test_agents.py              # Testes dos MACs exatos (PPO e SAC), PeriodicPhaseTwinQCritic, pc_range e save/resume
└── results/
    ├── runs/<run_name>/            # Tudo de um treino autocontido (checkpoint_best.pt, checkpoint_last.pt, config.json, summary.json, metrics.csv, history.npz, train.log)
    ├── metrics/                    # results.json, bmax_sensitivity.json, ablation.json
    └── figures/                    # fig2_latency.png, fig3_convergence.png, fig4_sweeps.png, fig5_ablation.png
```

---

## 2. Comandos Úteis para o Time

### 2.1 Instalação inicial (GPU NVIDIA CUDA)
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe numpy matplotlib pytest
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
Copy-Item .env.example .env
```

### 2.2 Executar TUDO em um único comando (Recomendado)
```powershell
# Pipeline completo (1 seed): treina PPO-AO, HDRL-PPO, A2C, SAC, TD3 + treina HDRL-PPO nos sweeps da Fig. 4 (d_t, N, K) + gera Figs. 2, 3, 4 e B_max:
.venv/Scripts/python.exe scripts/run_all.py

# Pipeline completo com múltiplas seeds (bandas de confiança média ± std na Fig. 3 e na tabela) + estudo de ablação:
.venv/Scripts/python.exe scripts/run_all.py --seeds 1 2 3 --with-ablation

# Execução rápida apenas do ponto nominal (pula o retreino dos sweeps da Fig. 4):
.venv/Scripts/python.exe scripts/run_all.py --skip-sweep-train
```

### 2.3 Testes unitários e calibração física
```powershell
.venv/Scripts/pytest.exe -v
.venv/Scripts/python.exe scripts/calibrate.py
```

### 2.4 Treinamento individual, `--resume` e controle de checkpoints
```powershell
# Treinos individuais (N_ENVS=256 na GPU por padrão via .env)
.venv/Scripts/python.exe scripts/train.py --name ppo_ao   --algo ppo_ao --iters 65  --sep-adv 0 --lr-final-frac 1.0
.venv/Scripts/python.exe scripts/train.py --name hdrl_ppo --algo ppo    --iters 140
.venv/Scripts/python.exe scripts/train.py --name hdrl_a2c --algo a2c    --iters 130
.venv/Scripts/python.exe scripts/train.py --name hdrl_sac --algo sac    --iters 110
.venv/Scripts/python.exe scripts/train.py --name hdrl_td3 --algo td3    --iters 110

# Retomar qualquer treino exatamente de onde parou:
.venv/Scripts/python.exe scripts/train.py --name hdrl_ppo --algo ppo --iters 220 --resume

# Controlar frequência de checkpoint em disco (CHECKPOINT_EVERY no .env; 0 = salva apenas no final):
.venv/Scripts/python.exe scripts/train.py --name hdrl_ppo --algo ppo --iters 140 --checkpoint-every 0
```

### 2.5 Avaliação, Sweeps da Fig. 4 e Estudo de Ablação
```powershell
# Avaliar checkpoints existentes + treinar HDRL-PPO dedicado para Fig. 4a (d_t), 4b (N) e 4c (K):
.venv/Scripts/python.exe scripts/evaluate.py --train-sweeps

# Avaliar agregando múltiplas seeds (ex.: hdrl_ppo_s1, hdrl_ppo_s2, hdrl_ppo_s3):
.venv/Scripts/python.exe scripts/evaluate.py --seeds 1 2 3

# Rodar o estudo de ablação isolando cada componente do HDRL-PPO (gera fig5_ablation.png):
.venv/Scripts/python.exe scripts/ablation.py --seeds 1 2 3
```

---

## 3. Destaques Técnicos da Implementação

1. **Saturação de GPU (`N_ENVS = 256`, ~50.000 steps/s na RTX 4050):** sorteio único fundido `cuRAND` para todos os 4 canais complexos, `log10` empilhado em kernel único, cache de `aligned_gain()` e `observe()`, *slice* zero-copy `s[:, :22*K]` no LLC e extração de fases unitárias sem trigonometria ($z/|z|$).
2. **`PeriodicPhaseTwinQCritic` para SAC e TD3 (`src/aoi/agents/off_policy.py`):** os atores implantados mantêm as dimensões e MACs exatos do artigo (`197.888 MACs` para PPO/A2C/TD3 e `208.384 MACs` para SAC em $K=3, N=16, n_h=256$), enquanto o crítico Twin-Q offline opera nas pistas locais de fase do par ativo e projeta as fases no círculo unitário $(\cos\theta, \sin\theta)$ com escala não-saturante $\theta = 1,25\pi a_L$, eliminando a descontinuidade em $\pm\pi$ e o desaparecimento de gradiente do `tanh`.
3. **Treino do próprio `HDRL-PPO` nos Sweeps da Fig. 4:** treina uma política `HDRL-PPO` para cada ponto: cada $P_c \in \{0,10; 0,14; 0,18; 0,22; 0,26\}$ W com cada $d_t \in \{4, 8, 12\}\text{ m}$ (Fig. 4a) e cada $N \in \{16, 32, 64\}$ (Fig. 4b), e cada $K \in \{4, 5, 6\}$ (Fig. 4c; $K = 3$ usa o agente nominal). **Além do artigo:** `--sweep-pc-range 0.10 0.26` treina um agente por curva com $P_c$ sorteado (`pc_range`); fica desligado por padrão.
4. **Checkpointing Leve (`CHECKPOINT_EVERY=100`):** o melhor modelo é clonado diretamente na memória do dispositivo sem I/O por iteração, gravando em disco apenas na cadência definida no `.env` e ao encerrar.
