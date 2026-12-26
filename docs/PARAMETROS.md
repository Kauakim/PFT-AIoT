# Rastreabilidade dos parâmetros

Artigo: Haider, Mahmood, Jung, Hassan e Gidlund, *Age of Information Minimization in STAR-RIS-Assisted BackCom-NOMA Networks*, IEEE WCL, 2026 (`docs/Age_of_Information_...pdf`).

Cada parâmetro do código (`Params` em `src/aoi/env.py` e hiperparâmetros em `src/aoi/agents/on_policy.py` / `scripts/train.py`) foi conferido contra o texto do artigo.

**Legenda**

| Símbolo | Significado |
|---|---|
| ✅ | Valor publicado no artigo |
| 🔢 | Calculado a partir de fórmulas do artigo |
| ⚠️ | O artigo dá só uma faixa ou um conjunto de valores, sem dizer qual é o padrão |
| ❌ | Não encontrado no artigo (valor do código é suposição) |
| 📚 | Valor encontrado na referência [7] do artigo (sistema diferente; usar só como referência) |

---

## 1. Parâmetros publicados no artigo ✅

| Parâmetro | Artigo | Código | Confere? | Trecho do artigo |
|---|---|---|---|---|
| K (pares de BSNs) | 3 | 3 | Sim | Seção IV: *"Unless otherwise stated, the system consists of K = 3 cross-zone BSN pairs"* |
| ζr, ζt (energy splitting) | 0,45 / 0,55 | 0,45 / 0,55 | Sim | Seção IV: *"energy-splitting coefficients ζr = 0.45 and ζt = 0.55"*; Seção II-A: *"ζr + ζt = 1"* |
| βmin, βmax | 0,25 / 0,80 | 0,25 / 0,80 | Sim | Seção IV: *"constrained by βmin = 0.25 and βmax = 0.80"* |
| δ₀ (duração da transmissão) | 0,72 τ | 0,72 τ | Sim | Seção II-A: *"the fixed physical transmission duration δ0 = 0.72τ"*; eq. (9e) |
| nh (neurônios por camada oculta) | 256 | 256 | Sim | Legenda da Fig. 2: *"with nh = 256 and nβ = 5"* |
| nβ (grade de β) | 5 (grade 5×5) | 5 | Sim | Legenda da Fig. 2; Seção IV: *"searches a 5×5 reflection-coefficient grid"* |
| N (elementos da STAR-RIS) | 16 | 16 | Sim, com ressalva | Legenda da Fig. 2: *"(a) ... for N = 16"*; exemplo de MACs: *"For K = 3, N = 16, and nh = 256"*. A Seção IV não declara N = 16 como padrão. |
| Fading dos enlaces da STAR-RIS | Rician | Rician | Sim | Seção II-A: *"The STAR-RIS-related channels follow Rician fading"* |
| Fading do enlace direto rk→BR | Rayleigh | Rayleigh | Sim | Seção II-A: *"while hrkb(t) follows Rayleigh fading"* |
| Perda de percurso | dependente da distância | dependente da distância | Sim (só o modelo) | Seção II-A: *"All channels include distance-dependent path loss"* |
| Canal constante no slot | sim | sim | Sim | Seção II-A: *"remain constant within one slot"* |
| Ruído no BR | AWGN CN(0, σ²) | AWGN | Sim (só o modelo) | Eq. (2): *"wk(t) ∼ CN(0, σ²)"* |
| Enlace direto tk→BR | bloqueado | bloqueado | Sim | Seção II-A: *"the direct link from tk to the BR is assumed blocked"* |
| Ordem do SIC | mais forte primeiro | mais forte primeiro | Sim | Seção II-A: *"This strongest-received-power-first order is recomputed in every slot"* |
| Algoritmos comparados | PPO, A2C, SAC, TD3, Random, Exhaustive, PPO-AO | os mesmos | Sim | Seção IV |

## 2. Parâmetros com faixa, sem valor padrão ⚠️

| Parâmetro | Artigo | Código | Observação | Trecho do artigo |
|---|---|---|---|---|
| B_max (r, t) | (1,75; 1,60), (3,50; 3,20) e (7,00; 6,40) mJ | 1,75 / 1,60 mJ | O padrão das demais figuras não é informado | Seção IV: *"We further varied (Bmax,r, Bmax,t) over (1.75, 1.60), (3.50, 3.20), and (7.00, 6.40) mJ while fixing the initial stored energy."* |
| Pc (potência do CE) | 0,10 · 0,14 · 0,18 · 0,22 · 0,26 W | **0,18 W** (era 0,20) | Padrão inferido das figuras (seção 3.10) | Eixo x das Figs. 4a e 4b: *"Transmit power, Pc (W)"* |
| d_t (distância da zona de transmissão) | 4, 8 e 12 m | **8 m** (era 6) | Padrão inferido das figuras (seção 3.10) | Legenda da Fig. 4a: *"dt = 4 m / 8 m / 12 m"* |
| N na Fig. 4b | 16, 32, 64 | 16, 32, 64 | Confere | Legenda da Fig. 4b |
| K na Fig. 4c | 3, 4, 5, 6 | 3 a 6 | Confere | Eixo da Fig. 4c |
| Faixas da Fig. 2 | K = 2 a 10 (N = 16); N = 16 a 128 (K = 3) | — | Confere | Legenda e eixos da Fig. 2 |

## 3. Valores calculados a partir do artigo 🔢

### 3.1 Dimensões das redes
Trecho (Seção III-B): *"With HLC input/output dimensions 27K/3K and LLC dimensions (25K + 4N)/2N"*

| Rede | Fórmula | K = 3, N = 16 | Código |
|---|---|---|---|
| Entrada do HLC | 27K | **81** | 81 ✅ |
| Saída do HLC | 3K | **9** | 9 ✅ |
| Entrada do LLC | 25K + 4N = 75 + 64 | **139** | 139 ✅ |
| Saída do LLC | 2N | **32** | 32 ✅ |

### 3.2 Número de MACs
Trecho: *"the deployed PPO actors require nh(55K + 6N) + 2nh² MACs ... For K = 3, N = 16, and nh = 256, this gives 197888 MACs (395776 FLOPs)"*

```
55·3 + 6·16      = 165 + 96 = 261
256 · 261        = 66 816
2 · 256²         = 131 072
Total            = 197 888 MACs   ✓
FLOPs = 2 · MACs = 395 776        ✓
```

### 3.3 Arquitetura dos atores: 2 camadas ocultas
Com ator = entrada → nh → nh → saída:

```
Ator HLC: 27K·nh + nh² + nh·3K       = nh·30K + nh²
Ator LLC: (25K+4N)·nh + nh² + nh·2N  = nh(25K + 6N) + nh²
Soma:                                  nh(55K + 6N) + 2nh²   ✓ (fórmula do artigo)
```
O termo 2nh² só aparece com uma matriz nh×nh por ator, isto é, **duas camadas ocultas**. Código: 2 camadas ✅.

### 3.4 Quatro redes, com crítico próprio no LLC
Trecho: *"the offline PPO complexity is O(TKN + (U + 1)T[nh(107K + 10N + 2) + 4nh²])"*

```
Ator HLC:    nh·30K + nh²
Crítico HLC: nh(27K + 1) + nh²          (27K → nh → nh → 1)
Ator LLC:    nh(25K + 6N) + nh²
Crítico LLC: nh(25K + 4N + 1) + nh²     (o_L → nh → nh → 1)
Soma:        nh(107K + 10N + 2) + 4nh²  ✓
```
Conclusão: o LLC tem **crítico próprio sobre o_L** (no código, `sep_adv=True` ✅). O fator (U+1) é 1 passada de coleta + U épocas de PPO; **U não é dado**.

### 3.5 Atores do SAC
Trecho: *"SAC ... O(nh(58K + 8N) + 2nh²)"*

```
HLC: 27K entradas + 2·3K saídas (média e desvio) = 33K
LLC: (25K + 4N) entradas + 2·2N saídas          = 25K + 8N
Soma: 58K + 8N  ✓
```

### 3.6 Ator do PPO-AO
Trecho: *"PPO–AO ... O(28Knh + nh² + K² + KN + nβ²)"*

```
27K·nh + nh² + nh·K = 28K·nh + nh²  → saída de K valores (só prioridades)
```
Código: `hdim = K` no modo `ppo_ao` ✅.

### 3.7 Divisão do estado (eq. 10)
s = {A, B, Ω, q}, com A = 2K, B = 2K e Ω = 2K (*"Ω(t) = {|fuk|²|h̄uk|²}u∈{r,t},k∈K"*).

```
27K − (2K + 2K + 2K) = 21K features de histórico q
```
O artigo só diz que q contém *"previous pair selections and starvation counters"*. **A composição das 21K features e dos 25K + 4N do LLC não é especificada.**

### 3.8 Variação de 0,69% no estudo de B_max
Valores do texto: 5,0014 · 4,9673 · 4,9907.

```
(máx − mín) / mín = (5,0014 − 4,9673) / 4,9673 = 0,0341 / 4,9673 = 0,686 % ≈ 0,69 %  ✓
```

### 3.9 Limiar de SINR (fórmula sem valor)
Da eq. (4), sucesso exige δ₀·B·log₂(1 + γ) ≥ L:

```
γ_min = 2^( L / (0,72 · τ · B) ) − 1
```
Não é possível calcular o valor: **L, B e τ não são dados**.

### 3.10 Valores padrão de Pc e d_t (inferidos das figuras)
O texto não informa o ponto nominal, mas as figuras só são coerentes entre si em um ponto:

- Fig. 4b: colheita média (EH) em Pc = 0,18 W ≈ 5,9·10⁻⁶ J; AoI do PPO (N = 16) ≈ 5,1.
- Fig. 4a: em Pc = 0,18 W, a EH vale ≈ 6,8 / **5,7** / 4,6 ·10⁻⁶ J para d_t = 4 / **8** / 12 m. Só d_t = 8 m bate com a Fig. 4b.
- Fig. 3: PPO ≈ 5,2. Texto (estudo de B_max): AoI ≈ 5,0. Os dois batem com a AoI de 0,18 W da Fig. 4b.

Conclusão: **Pc = 0,18 W e d_t = 8 m**. É uma leitura de gráfico (aproximada), não um valor do texto.

## 4. Resultados numéricos do artigo (alvos de calibração)

| Âncora | Valor | Trecho |
|---|---|---|
| AoI média nos três B_max | 5,0014 · 4,9673 · 4,9907 | *"The resulting average AoI values were 5.0014, 4.9673, and 4.9907"* |
| Variação máxima | 0,69% | *"with a maximum variation of only 0.69%"* |
| Outage ativo | 60,05% · 60,12% · 59,83% | *"The corresponding active-outage rates were 60.05%, 60.12%, and 59.83%"* |
| Overflow de bateria | nenhum | *"and no battery overflow occurred"* |
| Latência PPO-AO / PPO | 6,34× | *"PPO–AO and Exhaustive require approximately 6.34× and 92.78× the PPO latency"* |
| Latência Exhaustive / PPO | 92,78× | idem |

Valores do `TODO.md` que **não estão no texto** (no máximo, leitura dos gráficos): "Exhaustive ~4,3", "PPO-AO ~4,6", "curva de d_t = 12 m de 26 a 15".

## 5. Parâmetros NÃO encontrados no artigo ❌

O artigo cita o símbolo de vários deles, mas nunca dá o valor.

| Parâmetro | Código (antes → agora) | O que o artigo tem | Referência [7] 📚 |
|---|---|---|---|
| τ (duração do slot) | 1,0 → **3,9 s** | só o símbolo | não encontrado |
| B (banda) | 100 kHz | *"B is the system bandwidth"* | não encontrado |
| σ² (ruído) | −174 dBm/Hz + NF 6 → **7,1 dB** | *"CN(0, σ²)"* | −75 dBm (ruído normalizado; sistema ativo) |
| Figura de ruído | 6 → **7,1 dB** | não existe no artigo | não encontrado |
| L (tamanho do pacote) | 350 → **30 kbit** | *"For a packet size L"* | 5 kbit |
| η (eficiência de colheita) | 0,50 → **0,77** | *"η is the energy harvesting efficiency"* | 0,9 (EH linear) |
| E_sen | 38 µJ | só a definição | não encontrado |
| P_cir | 25 → **1,7 µW** | só a definição | não encontrado (só o símbolo p_c) |
| E_sw | 6 → **1,5 µJ** | só a definição | não encontrado |
| Bateria inicial B0 | 3% de B_max | *"while fixing the initial stored energy"* | não encontrado |
| A_max | 30 | *"bounded by Amax"* | não encontrado |
| T (slots por episódio) | 100 | só o símbolo | não encontrado |
| Perda a 1 m (pl0, pl0_f) | −36,2 / −23 → **−30,4 / −30,4 dB** | não encontrado | 32,6 dB (modelo 32,6 + 36,7·log₁₀ d) |
| Expoentes de perda (α_f, α_g, α_h, α_d) | 2,0 / 0,90 / 2,0 / 2,7 → **2,0 / 2,37 / 2,26 / 2,82** | só *"distance-dependent path loss"* | 3,67 |
| Fator Rician | −3 → **0,4 dB** | só *"Rician fading"* | não encontrado |
| d_r, d_BR, espaçamento entre pares | 4 / 8 / 2 m → **2,3 / 8,6 / 2 m** | não encontrado (Fig. 1 é ilustrativa) | geometria de outra escala (~200 m) |
| Posição do CE | (1,5; 5,5) → **(−2,3; 7,3) m** | não encontrado | — |
| Pesos da recompensa wA, ws, wo, wf | 1,2 / 0,9 / 0,45 / 0,25 | só os símbolos na eq. (13) | — |
| Sub-termos de U_S, C_O, C_F e seus coeficientes | vários | nomes no texto; *"inner coefficients are absorbed into these composite criteria"* | — |
| Mistura da recompensa do LLC (`llc_mix`) | 0,25 | existe (*"The fixed HLC/LLC mixing factors"*), valor não dado | — |
| Taxa de aprendizado | 3·10⁻⁴ (HLC), 1,2·10⁻³ (LLC) | não encontrado | ator 5·10⁻⁴, crítico 10⁻³ |
| γ (desconto) | 0,95 (HLC), 0,3 (LLC) | ρ só como símbolo na eq. (14) | 0,99 (testaram 0,99 a 0,80) |
| λ do GAE | 0,95 | não encontrado | não encontrado |
| Clip ε do PPO | 0,2 | não encontrado | só o símbolo ϵ |
| Épocas U | 4 | símbolo U, sem valor | não encontrado |
| Minibatch | 1024 | não encontrado | não encontrado |
| Coeficiente de entropia | 10⁻³ | não encontrado | não encontrado |
| σ inicial das políticas | e^−0,5 (HLC), e^−1,0 (LLC) | não encontrado | — |
| KL alvo do LLC | 0,03 | não encontrado | — |
| Iterações / episódios de treino | 160 iterações × 256 ambientes | não encontrado (Fig. 3 mostra "Episodes" de 0 a 50) | — |
| Mapeamento de β e θ | sigmoide; mod 2π | *"mapped to [βmin, βmax]"*; θ ∈ [0, 2π) | — |
| Ativação / otimizador | Tanh / Adam | não encontrado | Tanh e Softmax / Adam |

## 6. Referências consultadas

| Ref. | Situação | Conteúdo útil |
|---|---|---|
| [7] Gong et al., IEEE TWC 2023 — [arXiv 2212.13390](https://arxiv.org/pdf/2212.13390) | Lido (Tabela II e Seção VII) | Sistema diferente: AP com 4 antenas, sensores com uplink ativo e IRS comum. Serve só como ordem de grandeza (coluna 📚 acima). É a base do PPO-AO. |
| [4] Basharat et al., IEEE TWC 2024 | **Não lido: sem versão aberta** | Mesmo sistema (STAR-RIS + BackCom-NOMA) e quatro autores em comum. É a fonte mais provável para ruído, banda, distâncias e fading (usa Nakagami-m). Baixar pelo IEEE Xplore (acesso do INATEL). |

Nenhum valor numérico do artigo é atribuído a outra referência: as citações [1] a [7] aparecem só como contexto ou como origem de método.

## 7. Resumo

| Categoria | Quantidade |
|---|---|
| ✅ Publicados no artigo | 15 itens (8 valores numéricos + modelos) |
| ⚠️ Só faixa, sem padrão | B_max, Pc, d_t |
| 🔢 Calculados e conferidos | dimensões, MACs, arquitetura, críticos, SAC, PPO-AO, divisão do estado, 0,69% |
| ❌ Não encontrados | toda a física de enlace e energia (τ, B, σ², L, η, energias, perdas, geometria, Rician, A_max, T), pesos da recompensa e todos os hiperparâmetros de treino |

Os valores adotados para os parâmetros não publicados estão na seção 8.

## 8. Calibração dos parâmetros não publicados

Os parâmetros que o artigo não publica (seção 5) foram escolhidos por uma busca automática **dentro de faixas físicas**. O objetivo da busca é reproduzir as âncoras do artigo; ela não tenta melhorar o desempenho. A busca usou o Random e o Exhaustive, que não precisam de treino; depois o HDRL-PPO e o PPO-AO foram treinados para conferir.

### 8.1 Faixas e valores adotados

| Parâmetro | Faixa | Valor | Justificativa da faixa |
|---|---|---|---|
| τ | 1 a 5 s | 3,9 s | Ref. [7]: sensores levam 2 a 5 s colhendo energia por ciclo |
| B | 10 kHz a 1 MHz | 100 kHz (fixo) | Só L/(τ·B) e σ² dependem de B |
| Ruído térmico | — | −174 dBm/Hz | kT a 290 K (constante física) |
| Figura de ruído | 3 a 10 dB | 7,1 dB | Receptores de baixo custo |
| L | 1 a 50 kbit | 30 kbit | Pacotes de status de IoT; ref. [7] usa 5 kbit |
| η | 0,5 a 0,8 | 0,77 | Retificadores RF; ref. [7] usa 0,9 (modelo linear, otimista) |
| Perda a 1 m (todos os enlaces) | −40 a −30 dB | −30,4 dB | Espaço livre, 20·log₁₀(λ/4π): −40,0 dB em 2,4 GHz e −31,7 dB em 915 MHz |
| α_f (CE → BSN) | 2,0 a 2,5 | 2,0 | Visada direta |
| α_g (BSN → RIS) | 2,0 a 2,4 | 2,37 | Visada direta (o valor anterior, 0,90, era abaixo do espaço livre) |
| α_h (RIS → BR) | 2,0 a 2,4 | 2,26 | Visada direta |
| α_d (r_k → BR, direto) | 2,7 a 3,5 | 2,82 | Sem visada; ref. [7] usa 3,67 |
| Fator Rician | 0 a 10 dB | 0,4 dB | O artigo diz só "Rician" |
| E_sen | 5 a 50 µJ | 38 µJ | Sensoriamento/processamento de nós de baixa potência |
| P_cir | 1 a 50 µW | 1,7 µW | Circuitos de backscatter operam na faixa de µW |
| E_sw | 1 a 10 µJ | 1,5 µJ | Chaveamento/controle |
| Posição do CE | x −3 a 3 m, y 2 a 10 m | (−2,3; 7,3) m | Mesma escala das distâncias do artigo (4 a 12 m) |
| d_r | 2 a 6 m | 2,3 m | Idem |
| d_BR | 5 a 15 m | 8,6 m | Idem |
| A_max | ≥ 22 | 30 | Precisa ficar acima do pico de 21,8 da Fig. 4a |

Valores **mantidos** sem calibrar: B_max = 1,75 / 1,60 mJ (um dos pares do artigo; a AoI não depende dele), bateria inicial 3% de B_max, T = 100 slots, espaçamento de 2 m entre pares, pesos da recompensa e hiperparâmetros de treino.

### 8.2 Resultado no ponto nominal (Pc = 0,18 W, d_t = 8 m, K = 3, N = 16)

| Métrica | Antes da calibração | Depois | Artigo |
|---|---|---|---|
| Random | 15,2 | **8,6** | ≈ 9,0 (Fig. 3) |
| HDRL-PPO (160 iterações, 1 seed) | 7,70 | **5,10** | ≈ 5,0 a 5,2 (texto e Fig. 3) |
| PPO-AO (65 iterações, 1 seed) | 5,64 | **4,80** | ≈ 4,7 (Fig. 3) |
| Exhaustive | 7,7 | **4,69** | ≈ 4,5 (Fig. 3) |
| Exhaustive, zonas r / t | 3,7 / 11,6 | **4,41 / 4,98** | ≈ 4,5 / 4,55 (Fig. 4c) |
| Outage ativo (HDRL-PPO) | ≈ 54% | **59,2%** | 59,8 a 60,1% (texto) |
| EH média (Exhaustive) | 8,5·10⁻⁶ J | **6,1·10⁻⁶ J** | ≈ 5,9·10⁻⁶ J (Fig. 4b) |
| Overflow de bateria | 0 | **0** | 0 (texto) |

Os valores "antes" são do ambiente anterior medido no mesmo ponto nominal, exceto as linhas do HDRL-PPO, do PPO-AO e do outage, que são da tabela antiga (Pc = 0,20 W, d_t = 6 m).

### 8.3 O que ainda não bate

- **Fig. 4a, d_t = 12 m em 0,10 W:** o Exhaustive dá AoI de t_k ≈ 13; o PPO do artigo dá ≈ 21,8. A queda com d_t existe, mas é mais suave que no artigo.
- **Fig. 4b, efeito de N:** com fases ótimas (Exhaustive), N = 16, 32 e 64 dão praticamente a mesma AoI. No artigo o efeito também é pequeno (≈ 8% em 0,10 W), mas existe. Nesta calibração o sistema fica limitado pela energia, como o próprio texto descreve (*"performance is primarily limited by energy arrivals"*), e o SINR quase nunca é o gargalo.
- **B_max:** a variação de AoI entre os três pares é 0%; o artigo mede 0,69%, o que é compatível com ruído estatístico.
- Um refinamento extra dando mais peso a d_t = 12 m e a N não melhorou o ajuste: dentro das faixas físicas, essas duas âncoras conflitam com as demais.

### 8.4 Pipeline completo (`scripts/run_all.py --seeds 1 2 3 --with-ablation`)

Avaliação determinística no ponto nominal (`Pc = 0,18 W`, `d_t = 8 m`, `K = 3`, `N = 16`; média ± desvio de 3 seeds de treino), comparada com as leituras da Fig. 3 do artigo:

| Método | AoI (det.) | AoI (estoc.) | Artigo (Fig. 3) | Outage | Zonas `r_k / t_k` | Align |
|---|---:|---:|---:|---:|---:|---:|
| Exhaustive | 4,697 | — | ≈ 4,5 | 57,6% | 4,42 / 4,97 | 1,000 |
| PPO-AO | 4,770 ± 0,006 | 4,803 ± 0,002 | ≈ 4,7 | 56,9% | 4,41 / 5,13 | 1,000 |
| HDRL-SAC | 5,036 ± 0,049 | 5,062 ± 0,046 | ≈ 5,2 a 5,3 | 57,8% | 4,48 / 5,60 | 0,628 |
| **HDRL-PPO** | **5,037 ± 0,025** | **5,080 ± 0,024** | ≈ 5,2 | **58,9%** | **4,55 / 5,53** | **0,768** |
| HDRL-A2C | 5,060 ± 0,015 | 5,108 ± 0,003 | ≈ 5,6 | 58,4% | 4,47 / 5,65 | 0,708 |
| HDRL-TD3 | 5,836 ± 0,379 | 5,980 ± 0,451 | ≈ 5,5 | 57,8% | 4,46 / 7,21 | 0,547 |
| Random | 8,633 | — | ≈ 9,0 | 60,8% | 5,36 / 11,91 | 0,427 |

Melhor AoI suavizado de treino (`best_smooth`) nas seeds 1 / 2 / 3 — todas convergiram sem divergência: `hdrl_ppo` 5,076 / 5,097 / 5,112; `ppo_ao` 4,796 / 4,801 / 4,805; `hdrl_sac` 5,088 / 5,043 / 5,104; `hdrl_a2c` 5,116 / 5,098 / 5,121; `hdrl_td3` **6,063 / 5,722 / 5,686** (após o endurecimento em `off_policy.py`, revalidado com `ENV_SEED` 12/13/14, `--off-lr 3e-4`, `--off-warmup 10000` e `OFF_UPDATES_PER_ITER=32` do `.env`). A seed 1 recuperou do pico inicial (`it 20: 12,445`) sem divergir, mas `3e-4` com apenas 32 updates/iteração deixou o TD3 ainda descendo em `it 119` (`s2`: 5,65; `s3`: 5,58); antes do ajuste de LR, havia chegado a `5,127 ± 0,037` com `ENV_SEED=11` fixa.

O desvio mede só a variação do treino dos agentes, porque a seed do ambiente de treino (`ENV_SEED=11`) é fixa. A variação real deve ser maior.

- **Estudo de B_max (HDRL-PPO, energia inicial fixa):** AoI **4,9913 / 4,9937 / 4,9920** para `(1,75; 1,60)`, `(3,50; 3,20)` e `(7,00; 6,40)` mJ — variação máxima **0,048%** (artigo: 5,0014 / 4,9673 / 4,9907, variação **0,69%**); outage **58,8%** (artigo: ~60%); overflow **0** (artigo: 0).
- **Latência (Fig. 2, K = 3, N = 16, CPU):** PPO 0,925 ms, A2C 0,998 ms, SAC 0,860 ms, TD3 0,899 ms, Random 0,097 ms, PPO-AO 19,574 ms (**21,2×** PPO) e Exhaustive 59,051 ms (**63,8×** PPO). Artigo: 6,34× e 92,78×. As razões dependem da implementação e do hardware.
- **Ablação (Fig. 5, extra nosso, 1 seed, física recalibrada):** `Proposed Full (27K + SepAdv + Mix)` **5,086** (`r 4,60 / t 5,57`, align 0,754, outage 59,3%) < `Compact State Legacy (10K / 4N+6)` 5,133 (+0,9%, align 0,725) < `w/o Dense Phase Mix (llc_mix=1.0)` 5,617 (+10,4%, align 0,551) < `w/o Separate LLC Adv (sep_adv=0)` 5,756 (+13,2%, align 0,517).

**Fig. 4 (1 seed por ponto).** Nas Figs. 4a e 4b, cada ponto tem um HDRL-PPO treinado no seu próprio Pc. O sorteio de Pc no treino (`pc_range`) não está no artigo e só é usado com `--sweep-pc-range`.

Fig. 4a, AoI de `t_k` de 0,10 a 0,26 W:

| d_t | 0,10 | 0,14 | 0,18 | 0,22 | 0,26 | Artigo (0,10 → 0,26) |
|---|---:|---:|---:|---:|---:|---:|
| 4 m | 6,10 | 4,63 | 3,83 | 3,28 | 2,88 | ≈ 5,3 → 2,8 |
| 8 m | 9,36 | 7,07 | 5,63 | 4,82 | 4,21 | ≈ 8,6 → 3,6 |
| 12 m | 14,90 | 11,39 | 9,32 | 7,87 | 6,84 | ≈ 21,8 → 6,0 |

Fig. 4b, AoI médio:

| Pc (W) | 0,10 | 0,14 | 0,18 | 0,22 | 0,26 |
|---|---:|---:|---:|---:|---:|
| N = 16 | 8,35 | 6,31 | 5,10 | 4,38 | 3,84 |
| N = 16 (artigo) | ≈ 8,7 | ≈ 6,3 | ≈ 5,1 | ≈ 4,4 | ≈ 3,8 |
| N = 32 | 8,00 | 6,05 | 4,94 | 4,26 | 3,75 |
| N = 64 | 8,03 | 6,01 | 4,86 | 4,21 | 3,72 |

Em `N = 64, Pc = 0,18 W`, o re-treino com 200 iterações baixou a AoI de 5,10 para **4,86** (`align` 0,41), eliminando o blip e deixando `N = 16 > N = 32 > N = 64` monotônico de 0,14 a 0,26 W. Em 0,10 W o artigo tem ≈ 8,35 para N = 32 e ≈ 8,0 para N = 64 (nosso `N = 64` em 0,10 W parou em `best_iter = 129/129`, praticamente empatado com `N = 32`: 8,03 vs 8,00). A proximidade da curva N = 16 é em parte esperada, porque ela foi usada na calibração.

- **Fig. 4c (`K = 3..6`):** Exhaustive **4,69 / 4,70 / 4,80 / 5,03** (artigo ≈ 4,5 / 4,9 / 5,0 / 5,2); PPO **5,04 / 5,25\* / 5,13 / 5,44\*** (`r_k`: 4,55 / 4,62 / 4,66 / 4,99; `t_k`: 5,53 / 5,88 / 5,60 / 5,90) — com `K = 5` retreinado por 180 iterações (`best_iter = 168/179`), caiu de 5,19 para **5,13** (`align` 0,75), evidenciando que a inversão `K = 4 > K = 5` vinha de subtreino em `K = 4` (\* `K = 4` e `K = 6` ainda estão em 110 iterações, ambos com `best_iter = 109/109`). Random **8,64 / 8,95 / 9,58 / 10,38** (no artigo ele pula de 9,0 para ≈ 13,5 a 14 a partir de K = 4).

**Diferenças que restam:**
- O HDRL-SAC (5,036) e o HDRL-PPO (5,037) ficam praticamente empatados no ponto nominal; no artigo, o PPO é o melhor dos métodos aprendidos.
- O TD3 ainda é sensível ao não-determinismo de GPU/CUDA (convergiu nas 3 seeds aqui, mas divergiu na seed 1 no PR #3 sem mudança de código).
- No PPO, as zonas são menos equilibradas: `r_k` 4,55 e `t_k` 5,53 (artigo: ≈ 5,15 e 5,25).
- Em `d_t = 12 m` e `Pc = 0,10 W`, a AoI é 14,90, contra ≈ 21,8 no artigo.
- `N = 64` fica próximo de `N = 32` (especialmente em `Pc = 0,10 W`, 8,03 vs 8,00, ainda com 130 iterações); no artigo, ainda há ganho claro.
- Na Fig. 4c, `K = 4` e `K = 6` estão subtreinados (`109/109`), gerando `K = 4` (5,25) acima de `K = 5` (5,13).
- O salto do Random a partir de `K = 4` não aparece (10,38 vs ≈ 13,5–14).
- `ENV_SEED=11` fixa entre as 3 seeds subestima o desvio padrão real do ambiente.
