PENDENCIAS DA REPLICACAO vs. ARTIGO (Haider et al., IEEE WCL 2026)
================================================================================

--------------------------------------------------------------------------------
0. AVISO DE CONFIANCA: Ancoras numericas NAO verificadas contra o PDF
--------------------------------------------------------------------------------
A leitura do PDF falhou na primeira analise (arquivo nao aceito pela
ferramenta); o texto so foi extraido depois, com pypdf (5 paginas). Varios
numeros usados para calibrar o ambiente foram atribuidos ao artigo sem
verificacao e podem ter vindo do README/TODO antigos:
  - outage ativo ~60% e overflow = 0 nos tres pares de B_max
  - AoI do HDRL-PPO ~5,0; Exhaustive ~4,3; PPO-AO ~4,6
  - curva de d_t = 12 m comecando perto de 26 e caindo ate ~15
  - razoes de latencia 6,34x (PPO-AO) e 92,78x (Exhaustive) vs PPO
  - variacao de AoI com B_max de 0,69%
  - dimensoes 27K / 25K+4N e 197.888 MACs (vieram do TODO antigo)
  - Fig. 1 do artigo e o desenho do cenario, nao um grafico de resultados
Conclusao: a calibracao atual (Params em src/aoi/env.py) pode estar ajustada a
alvos errados. Nada abaixo deve ser tratado como "reproducao fiel" ate (1).

[x] 1. Conferir cada ancora numerica e cada dimensao contra o texto extraido do
       PDF (pypdf), corrigir o que divergir e recalibrar Params.
       Feito: ver docs/PARAMETROS.md (secoes 3.10 e 8). Ponto nominal do artigo
       inferido das figuras: Pc = 0,18 W, d_t = 8 m. Nesse ponto: Random 8,6,
       HDRL-PPO 5,10, PPO-AO 4,80, Exhaustive 4,69, outage 59%.

--------------------------------------------------------------------------------
1. PROBLEMAS ABERTOS NOS RESULTADOS ATUAIS
--------------------------------------------------------------------------------
Tabela ANTERIOR a recalibracao (3 seeds, K=3, N=16, Pc=0,2 W): Exhaustive 5,42 | PPO-AO 5,64 |
HDRL-PPO 7,70 | SAC 9,54 | A2C 9,72 | TD3 12,62 | Random 14,65.

[ ] 2. HDRL-PPO ainda longe do PPO-AO/Exhaustive (7,70 vs 5,64/5,42).
       O LLC alinha so ~73% das fases (PPO-AO e Exhaustive: 100%). Gargalo e
       o aprendizado do LLC; 160 iteracoes provavelmente nao bastam. Testar
       mais iteracoes e/ou ajustes de LR, entropia e llc_mix.

[ ] 3. Ablacao contradiz a hipotese de que o estado "fiel" ajuda:
       Compact 10K (7,20) venceu Proposed Full 27K (8,34), em 120 iteracoes e
       1 seed. 27K e 25K+4N sao exigencia de fidelidade ao artigo, nao ganho
       de desempenho. Repetir a ablacao com mais iteracoes e varias seeds
       (--seeds 1 2 3) antes de concluir qualquer coisa.
       Observado: sem vantagem separada do LLC (11,93) e sem mistura densa de
       fase (10,94) pioram bastante; esses dois componentes parecem
       importantes.

[ ] 4. SAC e TD3 continuam acima do A2C; no artigo ficam abaixo. TD3 e
       instavel no inicio (AoI chegou a ~22 na seed 1, outage 88%) e a
       variancia entre seeds e alta (TD3 +-0,91; SAC +-0,49). Investigar
       exploracao do TD3, escala do critico e mais iteracoes.

[ ] 5. Fig. 4b: N=64 aparece pior que N=32 (e N=16 nao e o pior em todos os
       Pc), o oposto do esperado. Fig. 4c: barras do PPO em t_k bem acima do
       Exhaustive. Causa provavel: PPO por ponto treinado so 110 iteracoes
       (130 em N=64), sem convergir, e LLC maior (4N) aprende mais devagar.
       As curvas da Fig. 4 NAO sao conclusivas ate treinar por mais tempo.

[ ] 6. Latencia (Fig. 2): PPO-AO e Exhaustive sao medidos com busca sem cache
       e sem GPU; a ordem (Random < PPO ~ A2C ~ SAC ~ TD3 < PPO-AO <
       Exhaustive) faz sentido, mas as razoes absolutas nao foram comparadas
       com as do artigo (depende do item 1).

--------------------------------------------------------------------------------
2. LIMITACOES CONHECIDAS
--------------------------------------------------------------------------------
- Parametros fisicos, pesos da recompensa e hiperparametros marcados ASSUMED
  em env.py sao escolhas nossas; so tendencias e ordem sao comparaveis.
- Canais i.i.d. entre slots; SIC perfeito; CSI sem erro de estimacao.
- Fig. 5 (ablacao) e extra nosso, nao existe no artigo.

--------------------------------------------------------------------------------
3. EXTENSOES FUTURAS (Fora do escopo da replicacao)
--------------------------------------------------------------------------------
- Dispositivos Ambient IoT 3GPP (Device 1, 2a, 2b), EH nao-linear com
  saturacao, correlacao temporal de canal e SIC/CSI imperfeitos.
- Opcional: gerar um diagrama do cenario (equivalente a Fig. 1 do artigo).
</Content>
</invoke>
