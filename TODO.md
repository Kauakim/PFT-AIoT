PENDENCIAS DA REPLICACAO vs. ARTIGO (Haider et al., IEEE WCL 2026)
================================================================================

Estado atual (fisica recalibrada, 3 seeds, K=3, N=16, Pc=0,18 W, d_t=8 m):
  Exhaustive 4,697 | PPO-AO 4,770+-0,006 | HDRL-SAC 5,036+-0,049 |
  HDRL-PPO 5,037+-0,025 | HDRL-A2C 5,060+-0,015 | HDRL-TD3 5,127+-0,037 |
  Random 8,633 | Outage ativo (PPO) 58,9% | Variacao B_max 0,048% (overflow 0).
Detalhes completos e comparacao com o PDF em docs/PARAMETROS.md (secoes 3.10 e 8).

--------------------------------------------------------------------------------
0. CONCLUIDO RECENTEMENTE
--------------------------------------------------------------------------------
[x] 1. Conferir ancoras numericas e dimensoes contra o texto do PDF (pypdf) e
       recalibrar Params em src/aoi/env.py (docs/PARAMETROS.md, secoes 3.10 e 8).
[x] 2. Re-executar pipeline de 3 seeds e ablacao (fig5_ablation.png /
       ablation.json) na fisica recalibrada (1 seed na ablacao):
       Proposed Full (5,086) < Compact 10K (5,133, +0,9%) < w/o Dense Phase
       Mix (5,617, +10,4%) < w/o Separate LLC Adv (5,756, +13,2%).
[x] 3. Endurecer `_params_compatible` em scripts/evaluate.py para comparar todos
       os campos fisicos/MDP (exceto Bmax_r/Bmax_t/B0_fixed_*) e preservar
       secoes puladas (`--skip-bmax`, `--skip-latency`, `--skip-sweeps`) no
       results.json.

--------------------------------------------------------------------------------
1. PENDENCIAS IMEDIATAS (RE-TREINO / VALIDACAO)
--------------------------------------------------------------------------------
[x] 4. Retreinar os 2 pontos inicialmente apontados da Fig. 4 e atualizar
       fig4_sweeps.png / results.json (confirmado que `latency_ms` e
       `bmax_sensitivity` foram preservados):
       - `sweep_ppo_dt8_N64_Pc0.18` (200 it): 5,10 -> 4,862 (corrigido;
         N=16 > N=32 > N=64 de 0,14 a 0,26 W).
       - `sweep_ppo_K5` (180 it): 5,19 -> 5,132 (best_iter 168/179, align 0,75).

[ ] 4b. Opcional: retreinar os pontos da Fig. 4 que ainda pararam na ultima
        iteracao (subtreinados), especialmente `sweep_ppo_K4` (109/109, explica
        K=4 = 5,249 > K=5 = 5,132), `sweep_ppo_K6` (109/109, 5,444) e
        `sweep_ppo_dt8_N64_Pc0.10` (129/129, 8,034 vs N=32 = 8,000).
        (Nota: pastas antigas de `pc_range` em results/runs/ nao sao mais
        usadas no modo padrao da Fig. 4; limpar se desejado.)

[ ] 5. Re-executar a ablacao com varias seeds (`--seeds 1 2 3`) se formos
       reportar intervalo de confianca na Fig. 5 (hoje e 1 seed).

--------------------------------------------------------------------------------
2. DIVERGENCIAS RESTANTES vs. ARTIGO
--------------------------------------------------------------------------------
[ ] 6. Empate HDRL-SAC (5,036) vs HDRL-PPO (5,037) no ponto nominal: no artigo
       o PPO e o melhor dos metodos aprendidos. O LLC do PPO alinha ~76,8% das
       fases (PPO-AO/Exhaustive: 100%).

[ ] 7. Sensibilidade do TD3 entre execucoes/hardware: convergiu nas 3 seeds
       desta rodada (5,127+-0,037), mas no PR #3 (sem mudanca de codigo) a
       seed 1 divergiu na iteracao 75 (10,01+-6,59). Investigar exploracao,
       escala do critico ou determinismo CUDA.

[ ] 8. Desvio padrao subestimado: `ENV_SEED=11` e fixa entre as 3 seeds de
       treino; variar tambem a seed do ambiente em avaliacoes finais.

[ ] 9. Lacunas de calibracao fisica:
       - Fig. 4a: d_t=12 m em Pc=0,10 W deu 14,90 (artigo: ~21,8).
       - Fig. 4b: N=64 praticamente empata com N=32 (artigo: ainda ha ganho).
       - Fig. 4c: salto do Random a partir de K=4 nao aparece (10,38 vs ~13,5-14).
       - Equilibrio de zonas no PPO: r_k=4,55 e t_k=5,53 (artigo: ~5,15 e 5,25).

[ ] 10. Latencia (Fig. 2, CPU, K=3, N=16): razoes atuais PPO-AO 21,2x e
        Exhaustive 63,8x vs PPO (artigo: 6,34x e 92,78x). Diferenca esperada
        por implementacao/hardware; documentar se necessario.

--------------------------------------------------------------------------------
3. REFERENCIAS E EXTENSOES FUTURAS
--------------------------------------------------------------------------------
[ ] 11. Opcional: baixar Ref. [4] (Basharat et al., IEEE TWC 2024) no IEEE
        Xplore (acesso INATEL) para conferir ruido, banda, distancias e fading.

- Limitacoes conhecidas: parametros fisicos, pesos da recompensa e
  hiperparametros marcados [CALIBRADO] em env.py sao escolhas nossas; canais
  i.i.d. entre slots; SIC perfeito; CSI sem erro de estimacao.
- Fig. 5 (ablacao) e extra nosso, nao existe no artigo.
- Extensoes futuras (fora do escopo da replicacao): Ambient IoT 3GPP (Device 1,
  2a, 2b), EH nao-linear com saturacao, correlacao temporal de canal, SIC/CSI
  imperfeitos e diagrama do cenario (equivalente a Fig. 1 do artigo).
