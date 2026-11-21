DIFERENCAS ENTRE ESTA SIMULACAO E A APRESENTADA NO ARTIGO

--------------------------------------------------------------------------------
1. O QUE FOI INVENTADO OU CALIBRADO (Não publicado no artigo)
--------------------------------------------------------------------------------

[1.1] Parametros fisicos
      Geometria, path loss, ruido, B, L, tau, E_sen/P_cir/E_sw, A_max, T,
      bateria inicial e K-factor Rician sao todos assumidos
      (marcados "ASSUMED" em Params).

[1.2] Calibracao
      L_bits, d_t, E_sen e B0 foram ajustados ate o AoI cair perto de 5,5.
      O resultado 5,46 (replica) vs ~5,5 (artigo) mostra que a calibracao
      funcionou, NAO que o artigo foi validado. Apenas o ordenamento e as
      tendencias sao comparaveis.

[1.3] Pesos da recompensa
      wA, wS, wO, wF e wH sao escolhas proprias.

[1.4] Hiperparametros do PPO
      Taxa de aprendizado, clip, epocas, GAE, entropia e numero de episodios
      sao escolhas proprias.


--------------------------------------------------------------------------------
2. ONDE O MODELO DIVERGE DO QUE O ARTIGO DESCREVE
--------------------------------------------------------------------------------

[2.1] Recompensa (eq. 13)
      Artigo:
        - U_S agrupa seis termos: melhora de AoI, entrega, sucesso, taxa,
          canal efetivo e pares subatendidos.
        - C_O inclui o custo de bateria baixa.
        - C_F inclui as variancias de servico e de escalonamento.
      Aqui (subconjunto): melhora de AoI, sucesso, canal efetivo, outage,
      gap entre zonas e starvation.
      Faltam: termo de taxa, bateria baixa e variancias.
      O wH separado e uma versao do termo de canal efetivo, que o artigo
      mistura dentro de U_S.

[2.2] Dimensoes do estado
      Artigo: HLC com entrada 27K; LLC com entrada 25K + 4N.
      Aqui:   HLC com entrada 10K;  LLC com entrada 4N + 6.
      As features do artigo nao sao conhecidas; o estado aqui e bem mais
      enxuto e o conteudo e escolha propria.

[2.3] Observacao do LLC  (PONTO MAIS SUSPEITO DE FAVORECER A REPLICA)
      Aqui o LLC recebe fases e magnitudes elemento a elemento do canal em
      cascata. O artigo atribui ao PPO-AO a vantagem de "element-wise CSI" e
      fala em observacao "comprimida" para o LLC, o que sugere que o HDRL deles
      recebe menos informacao que o daqui.

[2.4] Treino HLC/LLC
      Artigo: um ator-critico por nivel, com "fatores de mistura" fixos na
      recompensa.
      Aqui: vantagens separadas por nivel, com critico de horizonte curto
      (gamma_L = 0,3) para o LLC. Isso levou o HDRL de 6,3 para 5,46, mas e
      solucao propria, nao reproducao do metodo.

[2.5] Extras nao mencionados no artigo
      Decaimento linear da taxa de aprendizado, early stopping e restauracao
      dos melhores pesos.

[2.6] Canais
      Aqui todos os canais sao redesenhados i.i.d. a cada slot. O artigo so
      diz que sao constantes dentro do slot e nao informa a correlacao entre
      slots. O canal f (CE -> BSN) foi tratado como Rician; o texto do artigo
      e ambiguo nesse ponto.


--------------------------------------------------------------------------------
3. O QUE ESTA IGUAL
--------------------------------------------------------------------------------

- Modelo fisico: equacoes (1) a (7), SIC por maior potencia recebida primeiro,
  bateria, colheita com (tau - beta*delta0), delta0 = 0,72*tau e AoI saturando
  em A_max.
- Valores do artigo: K = 3, N = 16, zeta_r = 0,45, zeta_t = 0,55,
  beta em [0,25; 0,80], B_max,r e B_max,t, n_beta = 5.
- Arquitetura: HLC com vetor de prioridade (3K saidas; argmax escolhe o par
  dominante), LLC com 2N fases, redes com 2 camadas ocultas de 256.


--------------------------------------------------------------------------------
4. BENCHMARKS
--------------------------------------------------------------------------------

[4.1] SAC e TD3
      Nao implementados.

[4.2] Exhaustive
      Aqui: busca gulosa de um passo sobre par x grade de beta, com fases
      alinhadas em forma fechada. O artigo cita complexidade O(n_beta^2 K^2 N),
      entao a busca deles pode ser diferente.

[4.3] Ordem dos metodos
      O artigo diz que o Exhaustive tem o menor AoI. Aqui o PPO-AO (4,59) ficou
      ligeiramente abaixo do Exhaustive (4,74). A afirmacao anterior de que a
      ordem batia estava um pouco errada.

[4.4] Latencia
      Artigo: PPO-AO e Exhaustive custam 6,34x e 92,78x a latencia do PPO.
      Aqui (NumPy): PPO-AO ~9x; Exhaustive ~20-30x (K = 3 nao medido
      exatamente). A razao depende da implementacao; nao esperar bater.

[4.5] Figura 4
      Os sweeps daqui usam o Exhaustive como referencia, sem retreinar o RL a
      cada ponto, e d_t = 12 m satura em A_max.
