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
| Pc (potência do CE) | 0,10 · 0,14 · 0,18 · 0,22 · 0,26 W | **0,20 W** | 0,20 W **não é um ponto do artigo**; o padrão da Fig. 3 não é informado | Eixo x das Figs. 4a e 4b: *"Transmit power, Pc (W)"* |
| d_t (distância da zona de transmissão) | 4, 8 e 12 m | **6 m** | 6 m **não aparece no artigo**; o padrão não é informado | Legenda da Fig. 4a: *"dt = 4 m / 8 m / 12 m"* |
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

| Parâmetro | Código | O que o artigo tem | Referência [7] 📚 |
|---|---|---|---|
| τ (duração do slot) | 1,0 s | só o símbolo | não encontrado |
| B (banda) | 100 kHz | *"B is the system bandwidth"* | não encontrado |
| σ² (ruído) | −174 dBm/Hz + NF 6 dB | *"CN(0, σ²)"* | −75 dBm (ruído normalizado; sistema ativo) |
| Figura de ruído | 6 dB | não existe no artigo | não encontrado |
| L (tamanho do pacote) | 350 kbit | *"For a packet size L"* | 5 kbit |
| η (eficiência de colheita) | 0,50 | *"η is the energy harvesting efficiency"* | 0,9 (EH linear) |
| E_sen | 38 µJ | só a definição | não encontrado |
| P_cir | 25 µW | só a definição | não encontrado (só o símbolo p_c) |
| E_sw | 6 µJ | só a definição | não encontrado |
| Bateria inicial B0 | 3% de B_max | *"while fixing the initial stored energy"* | não encontrado |
| A_max | 30 | *"bounded by Amax"* | não encontrado |
| T (slots por episódio) | 100 | só o símbolo | não encontrado |
| Perda a 1 m (pl0, pl0_f) | −36,2 / −23 dB | não encontrado | 32,6 dB (modelo 32,6 + 36,7·log₁₀ d) |
| Expoentes de perda (α_f, α_g, α_h, α_d) | 2,0 / 0,90 / 2,0 / 2,7 | só *"distance-dependent path loss"* | 3,67 |
| Fator Rician | −3 dB | só *"Rician fading"* | não encontrado |
| d_r, d_BR, espaçamento entre pares | 4 m, 8 m, 2 m | não encontrado (Fig. 1 é ilustrativa) | geometria de outra escala (~200 m) |
| Posição do CE | (1,5; 5,5) m | não encontrado | — |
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

Divergências do código em relação ao artigo que dá para corrigir sem suposição nova: **Pc = 0,20 W** e **d_t = 6 m** não aparecem no artigo. Trocar por um valor das faixas do artigo continua sendo uma escolha, mas fica dentro do que o artigo testou.
