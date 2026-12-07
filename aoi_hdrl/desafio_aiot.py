"""
HDRL-PPO para minimizar AoI em STAR-RIS BackCom-NOMA (Haider et al., IEEE WCL 2026), com melhorias.

    python desafio_aiot.py --test
    python desafio_aiot.py --episodes 1000
"""
import argparse
import csv
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


# 1. Parametros (SI). [ARTIGO] = do artigo; [SUPOSICAO] = escolha nossa

ap = argparse.ArgumentParser(description="HDRL-PPO completo (AoI / STAR-RIS BackCom-NOMA)")
ap.add_argument("--episodes", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results")
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--target-kl", type=float, default=0.03, help="early-stop por KL do LLC (0 = off; sem ele o L_kl diverge)")
ap.add_argument("--target-kl-H", type=float, default=0.0, help="early-stop por KL do HLC (0 = off)")
ap.add_argument("--llc-signal", choices=["link", "align"], default="align",
                help="sinal denso do LLC: link = SINR, zera no outage; align = alinhamento das fases")
ap.add_argument("--mix-L", type=float, default=0.2, help="r_L = mix_L * r + (1 - mix_L) * sinal_denso")
ap.add_argument("--sigma-L", type=float, default=None, help="sigma inicial do LLC (padrao: exp(-1.6) ~ 0.2)")
ap.add_argument("--lr-L", type=float, default=None, help="lr do LLC (padrao: o mesmo do HLC)")
ap.add_argument("--ent-coef-L", type=float, default=0.0, help="bonus de entropia do LLC")
ap.add_argument("--periodic-phase", action="store_true", help="theta = pi z mod 2pi sem clip (piora; ver ablacao)")
ap.add_argument("--normalize", action="store_true", help="normaliza obs/recompensa (piora; ver ablacao)")
ap.add_argument("--improved", action="store_true",
                help="modo legado: KL nos dois agentes + lr_L 1e-4 + entropia + periodica + norm (piora)")
ap.add_argument("--test", action="store_true", help="roda os 6 testes de sanidade e sai")
if ap.parse_args().improved:    # flags individuais continuam valendo
    ap.set_defaults(target_kl_H=0.03, lr_L=1e-4, ent_coef_L=0.01, periodic_phase=True, normalize=True)
args = ap.parse_args()

# rede
K = 3                               # [ARTIGO] pares (r_k, t_k)
N = 16                              # [ARTIGO] elementos da STAR-RIS
zeta_r, zeta_t = 0.45, 0.55         # [ARTIGO] fracao refletida / transmitida
beta_min, beta_max = 0.25, 0.80     # [ARTIGO] reflexao do BSN

# tempo
tau = 1.0                           # [SUPOSICAO] duracao do slot (s)
delta0 = 0.72 * tau                 # [ARTIGO] tempo de transmissao
T = 200                             # [SUPOSICAO] slots por episodio
A_max = 20                          # [SUPOSICAO] teto da AoI

# radio
Pc = 10 ** ((30.0 - 30) / 10)       # [SUPOSICAO] potencia do CE: 30 dBm
noise = 10 ** ((-110.0 - 30) / 10)  # [SUPOSICAO] ruido: -110 dBm
bandwidth = 10e3                    # [SUPOSICAO] B (Hz)
packet_bits = 10e3                  # [SUPOSICAO] L (bits)
wavelength = 3e8 / 915e6            # [SUPOSICAO] portadora de 915 MHz

# perda de percurso
C0 = 10 ** (-30.0 / 10)             # [SUPOSICAO] perda a 1 m: -30 dB
alpha_ce = 2.2                      # [SUPOSICAO] expoente CE -> BSN
alpha_ris = 2.2                     # [SUPOSICAO] expoente dos links da RIS
alpha_direct = 3.5                  # [SUPOSICAO] expoente r_k -> BR (direto)
kappa = 10 ** (5.0 / 10)            # [SUPOSICAO] fator Rician: 5 dB

# energia
eta = 0.6                           # [SUPOSICAO] eficiencia de colheita
E_sen = 10e-6                       # [SUPOSICAO] energia de sensoriamento (J)
P_cir = 30e-6                       # [SUPOSICAO] potencia de circuito (W)
E_sw = 5e-6                         # [SUPOSICAO] energia de chaveamento (J)
B_max_r, B_max_t = 3.50e-3, 3.20e-3 # [ARTIGO] baterias das zonas r e t (J)
B_init = 0.1e-3                     # [SUPOSICAO] bateria inicial (J)

# recompensa (eq. 13)
w_A, w_s, w_o, w_f = 1.0, 0.3, 0.3, 0.1

# PPO
hidden = 256                        # [ARTIGO] neuronios por camada
lam = 0.95                          # lambda do GAE
clip_eps = 0.2
epochs = 10
minibatch = 64
vf_coef = 0.5
max_grad_norm = 0.5
log_std_H = -0.5                    # sigma inicial do HLC ~ 0.6
log_std_L = -1.6 if args.sigma_L is None else float(np.log(args.sigma_L))
lr_L = args.lr if args.lr_L is None else args.lr_L

# dimensoes: estado e acao do HLC, observacao e acao do LLC
obs_H, act_H = 9 * K, 3 * K
obs_L, act_L = obs_H + 3 * K + 4 * N, 2 * N


# 2. Geometria (m): RIS na origem, zona r em y>0, zona t em y<0

pos_ce = np.array([-6.0, 0.5])
pos_br = np.array([6.0, 10.0])      # [ARTIGO] BR na zona de reflexao
xs = np.linspace(-2.0, 2.0, K)
pos_r = np.stack([xs, np.full(K, 4.0)], axis=1)
pos_t = np.stack([xs, np.full(K, -5.0)], axis=1)

# distancias
d_f_r, d_f_t = np.linalg.norm(pos_r - pos_ce, axis=1), np.linalg.norm(pos_t - pos_ce, axis=1)
d_g_r, d_g_t = np.linalg.norm(pos_r, axis=1), np.linalg.norm(pos_t, axis=1)
d_sb, d_rb = np.linalg.norm(pos_br), np.linalg.norm(pos_r - pos_br, axis=1)

# perda de percurso: C0 d^-alpha
pl_f_r, pl_f_t = C0 * d_f_r ** -alpha_ce, C0 * d_f_t ** -alpha_ce
pl_g_r, pl_g_t = C0 * d_g_r[:, None] ** -alpha_ris, C0 * d_g_t[:, None] ** -alpha_ris
pl_sb, pl_rb = C0 * d_sb ** -alpha_ris, C0 * d_rb ** -alpha_direct

# vetores LoS da RIS (elementos em x, espacados lambda/2)
elem_x = (np.arange(N) - (N - 1) / 2) * wavelength / 2
los_r = np.exp(-1j * 2 * np.pi / wavelength * elem_x * (pos_r[:, :1] / d_g_r[:, None]))
los_t = np.exp(-1j * 2 * np.pi / wavelength * elem_x * (pos_t[:, :1] / d_g_t[:, None]))
los_sb = np.exp(-1j * 2 * np.pi / wavelength * elem_x * (pos_br[0] / d_sb))


# 3. Ambiente: o estado da rede fica no dicionario e

def iniciar(rng, los_f_r, los_f_t):
    # estado no inicio do episodio
    return {"rng": rng, "los_f_r": los_f_r, "los_f_t": los_f_t,
            "aoi_r": np.ones(K), "aoi_t": np.ones(K),
            "bat_r": np.full(K, B_init), "bat_t": np.full(K, B_init),
            "last_sel": np.zeros(K),        # par escolhido no slot anterior
            "starve": np.zeros(K),          # slots desde o ultimo sucesso do par
            "serv_rate": np.zeros(K),       # media movel de sucesso
            "th_r": np.zeros(N), "th_t": np.zeros(N)}


def observar(e):
    # sorteia os canais Rician do slot
    for nome, los, pl, k_rice in (("f_r", e["los_f_r"], pl_f_r, kappa), ("f_t", e["los_f_t"], pl_f_t, kappa),
                                  ("g_r", los_r, pl_g_r, kappa), ("g_t", los_t, pl_g_t, kappa),
                                  ("h_sb", los_sb, pl_sb, kappa),
                                  ("h_rb", np.zeros(K), pl_rb, 0.0)):       # Rayleigh
        nlos = (e["rng"].standard_normal(los.shape) + 1j * e["rng"].standard_normal(los.shape)) / np.sqrt(2)
        e[nome] = np.sqrt(pl) * (np.sqrt(k_rice / (k_rice + 1)) * los + np.sqrt(1 / (k_rice + 1)) * nlos)

    # cascata BSN -> RIS -> BR por elemento
    e["cas_r"] = np.sqrt(zeta_r) * e["g_r"] * np.conj(e["h_sb"])
    e["cas_t"] = np.sqrt(zeta_t) * e["g_t"] * np.conj(e["h_sb"])

    # estado do HLC (eq. 10); o ganho do canal usa as fases do slot anterior
    om_r = np.abs(e["f_r"]) ** 2 * np.abs(e["h_rb"] + e["cas_r"] @ np.exp(1j * e["th_r"])) ** 2
    om_t = np.abs(e["f_t"]) ** 2 * np.abs(e["cas_t"] @ np.exp(1j * e["th_t"])) ** 2
    return np.concatenate([
        e["aoi_r"] / A_max, e["aoi_t"] / A_max,
        e["bat_r"] / B_max_r * 10, e["bat_t"] / B_max_t * 10,
        10 * np.log10(Pc * beta_max * om_r / noise + 1e-12) / 20,
        10 * np.log10(Pc * beta_max * om_t / noise + 1e-12) / 20,
        e["last_sel"], e["starve"] / A_max, e["serv_rate"],
    ]).astype(np.float32)


def slot(e, a_H, a_L):
    # executa um slot; devolve recompensa do HLC, do LLC e metricas
    # acao do HLC: par k e beta
    a_H, a_L = np.asarray(a_H, dtype=float), np.asarray(a_L, dtype=float)
    k = int(np.argmax(a_H[:K]))
    beta = beta_min + (np.clip(a_H[K:], -1.0, 1.0) + 1) / 2 * (beta_max - beta_min)
    beta_r, beta_t = beta[:K], beta[K:]

    # acao do LLC: fases em [0, 2pi]
    if args.periodic_phase:
        th = np.mod(np.pi * (a_L + 1), 2 * np.pi)       # sem clip
    else:
        th = np.pi * (np.clip(a_L, -1.0, 1.0) + 1)
    e["th_r"], e["th_t"] = th[:N], th[N:]

    # so o par k transmite, e so se tiver bateria
    chi = np.zeros(K); chi[k] = 1.0
    delta = chi * delta0
    Ec = E_sen + P_cir * delta + E_sw
    phi_r, phi_t = chi * (e["bat_r"] >= Ec), chi * (e["bat_t"] >= Ec)

    # eqs. (1) e (3): canal efetivo e potencia recebida
    hb_r = e["h_rb"] + e["cas_r"] @ np.exp(1j * e["th_r"])
    hb_t = e["cas_t"] @ np.exp(1j * e["th_t"])
    G_r = phi_r * Pc * beta_r * np.abs(e["f_r"]) ** 2 * np.abs(hb_r) ** 2
    G_t = phi_t * Pc * beta_t * np.abs(e["f_t"]) ** 2 * np.abs(hb_t) ** 2

    # SIC: o mais forte e decodificado primeiro
    sinr_r = G_r / (noise + np.where(G_r >= G_t, G_t, 0.0))
    sinr_t = G_t / (noise + np.where(G_r >= G_t, 0.0, G_r))

    # eq. (4): sucesso se entregou o pacote
    psi_r = (phi_r * delta * bandwidth * np.log2(1 + sinr_r) >= packet_bits).astype(float)
    psi_t = (phi_t * delta * bandwidth * np.log2(1 + sinr_t) >= packet_bits).astype(float)
    psi_par = np.maximum(psi_r, psi_t)

    # eqs. (5) e (6): energia colhida e bateria
    Eh_r = eta * Pc * np.abs(e["f_r"]) ** 2 * (tau - chi * beta_r * delta)
    Eh_t = eta * Pc * np.abs(e["f_t"]) ** 2 * (tau - chi * beta_t * delta)
    e["bat_r"] = np.minimum(B_max_r, e["bat_r"] - phi_r * Ec + Eh_r)
    e["bat_t"] = np.minimum(B_max_t, e["bat_t"] - phi_t * Ec + Eh_t)

    # eq. (7): AoI volta a 1 no sucesso, senao cresce 1
    antes = e["aoi_r"][k] + e["aoi_t"][k]
    e["aoi_r"] = np.where(psi_r == 1, 1.0, np.minimum(e["aoi_r"] + 1, A_max))
    e["aoi_t"] = np.where(psi_t == 1, 1.0, np.minimum(e["aoi_t"] + 1, A_max))
    ganho = antes - e["aoi_r"][k] - e["aoi_t"][k]

    # historico
    e["last_sel"] = chi
    e["starve"] = np.where(psi_par == 1, 0.0, np.minimum(e["starve"] + 1, A_max))
    e["serv_rate"] = 0.9 * e["serv_rate"] + 0.1 * psi_par

    # eq. (13): recompensa do HLC
    C_A = (e["aoi_r"].sum() + e["aoi_t"].sum()) / (2 * K * A_max)           # custo de AoI
    U_S = 0.5 * (psi_r[k] + psi_t[k]) + 0.5 * max(ganho, 0) / A_max         # utilidade do sucesso
    C_O = 1 - 0.5 * (phi_r[k] + phi_t[k])                                   # custo de outage
    C_F = abs(e["aoi_r"].mean() - e["aoi_t"].mean()) / A_max                # justica entre zonas
    r = -w_A * C_A + w_s * U_S - w_o * C_O - w_f * C_F

    # alinhamento das fases: 1 = perfeito, ~1/N = aleatorio
    align_r = np.abs(hb_r[k]) ** 2 / (np.abs(e["h_rb"][k]) + np.abs(e["cas_r"][k]).sum()) ** 2
    align_t = np.abs(hb_t[k]) ** 2 / np.abs(e["cas_t"][k]).sum() ** 2

    # recompensa do LLC: r + sinal denso
    if args.llc_signal == "align":
        denso = 0.5 * (align_r + align_t)
    else:
        # SINR em torno do limiar, em [0,1]; zera no outage
        limiar_dB = 10 * np.log10(2 ** (packet_bits / (delta0 * bandwidth)) - 1)
        q = [np.clip((10 * np.log10(sinr[k] + 1e-30) - limiar_dB + 10) / 20, 0, 1)
             for phi, sinr in ((phi_r, sinr_r), (phi_t, sinr_t)) if phi[k] == 1]
        denso = np.mean(q) if q else 0.0
    r_L = args.mix_L * r + (1 - args.mix_L) * denso

    return r, r_L, {"aoi": 0.5 * (e["aoi_r"].mean() + e["aoi_t"].mean()),
                    "aoi_r": e["aoi_r"].mean(), "aoi_t": e["aoi_t"].mean(),
                    "outage": C_O, "eh": 0.5 * (Eh_r.mean() + Eh_t.mean()), "return": r,
                    "align_r": align_r, "align_t": align_t,
                    "k": k, "beta": beta, "hb_t": hb_t}


# 4. Testes (--test)

if args.test:
    rng = np.random.default_rng(3)
    e = iniciar(rng, np.ones(K), np.ones(K))
    s = observar(e)
    assert s.shape == (obs_H,)

    # dict(e) copia o estado para nao alterar o original
    m = slot(dict(e), [0.3, -1.2, 0.7, -5, 0, 5, -1, 1, 0.5], np.zeros(act_L))[2]
    assert m["k"] == 2 and np.allclose(m["beta"], [0.25, 0.525, 0.80, 0.25, 0.80, 0.6625])
    print("ok  mapeamento de k* e beta (eq. 11)")

    # fases alinhadas dao o ganho maximo
    k = 1
    a_H = np.full(act_H, -1.0); a_H[k] = 1.0
    otimo = np.concatenate([np.angle(e["h_rb"][k]) - np.angle(e["cas_r"][k]), -np.angle(e["cas_t"][k])])
    otimo = np.mod(otimo, 2 * np.pi) / np.pi - 1
    ganho_max = np.abs(e["cas_t"][k]).sum() ** 2
    assert np.isclose(np.abs(slot(dict(e), a_H, otimo)[2]["hb_t"][k]) ** 2, ganho_max)
    aleat = [slot(dict(e), a_H, rng.uniform(-1, 1, act_L))[2] for _ in range(2000)]
    razao = ganho_max / np.mean([np.abs(m["hb_t"][k]) ** 2 for m in aleat])
    assert N / 2 < razao < 2 * N, razao
    print(f"ok  alinhamento de fase: ganho alinhado / aleatorio = {razao:.1f}x (N = {N})")

    # o alinhamento nao depende da bateria
    m = slot(dict(e, bat_r=np.zeros(K), bat_t=np.zeros(K)), a_H, otimo)[2]
    assert m["outage"] == 1.0 and np.isclose(m["align_r"], 1.0) and np.isclose(m["align_t"], 1.0)
    al = np.mean([m["align_t"] for m in aleat])
    assert 0.02 < al < 0.2, al
    print(f"ok  sinal de alinhamento: otimo = 1.00, aleatorio = {al:.3f} (~1/N = {1 / N:.3f}), ativo mesmo em outage")

    # limites da AoI e da bateria com acoes aleatorias
    for _ in range(2000):
        antes = np.concatenate([e["aoi_r"], e["aoi_t"]])
        r = slot(e, rng.normal(size=act_H), rng.normal(size=act_L))[0]
        s = observar(e)
        aoi = np.concatenate([e["aoi_r"], e["aoi_t"]])
        assert np.all((aoi == 1) | (aoi == np.minimum(antes + 1, A_max)))
        assert np.all((e["bat_r"] >= 0) & (e["bat_r"] <= B_max_r)) and np.all((e["bat_t"] >= 0) & (e["bat_t"] <= B_max_t))
        assert np.isfinite(r) and np.all(np.isfinite(s))
    print("ok  evolucao da AoI (eq. 7): volta a 1 ou cresce 1 ate A_max")
    print("ok  bateria em [0, B_max], sem NaN (2000 passos)")
    print(f"ok  SINR minimo para entregar o pacote: "
          f"{10 * np.log10(2 ** (packet_bits / (delta0 * bandwidth)) - 1):.2f} dB")
    print("\nTodos os testes passaram.")
    sys.exit()


# 5. Agentes: um ator-critico para o HLC e outro para o LLC

torch.manual_seed(args.seed)
torch.set_num_threads(1)                    # mais rapido em redes pequenas

hlc = {"obs": obs_H, "act": act_H, "log_std": log_std_H, "lr": args.lr, "target_kl": args.target_kl_H, "ent_coef": 0.0}
llc = {"obs": obs_L, "act": act_L, "log_std": log_std_L, "lr": lr_L, "target_kl": args.target_kl, "ent_coef": args.ent_coef_L}
for ag in (hlc, llc):
    for nome, saida, ganho in (("actor", ag["act"], 0.01), ("critic", 1, 1.0)):
        ag[nome] = nn.Sequential(nn.Linear(ag["obs"], hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, saida))
        for i, g in ((0, np.sqrt(2)), (2, np.sqrt(2)), (4, ganho)):     # inicializacao ortogonal
            nn.init.orthogonal_(ag[nome][i].weight, gain=g)
            nn.init.zeros_(ag[nome][i].bias)
    ag["log_std"] = nn.Parameter(torch.full((ag["act"],), ag["log_std"]))
    ag["params"] = [*ag["actor"].parameters(), *ag["critic"].parameters(), ag["log_std"]]
    ag["opt"] = torch.optim.Adam(ag["params"], lr=ag["lr"], eps=1e-5)
    ag["buf"] = []                          # (obs, acao, log-prob, valor, recompensa)
    # media, variancia e contagem (--normalize)
    ag["norm_obs"], ag["norm_rew"] = (np.zeros(ag["obs"]), np.ones(ag["obs"]), 1e-4), (0.0, 1.0, 1e-4)


@torch.no_grad()
def agir(ag, obs, amostrar):
    # devolve acao, log-prob e valor; sem amostrar, usa a media
    if args.normalize:
        obs = np.clip((obs - ag["norm_obs"][0]) / (np.sqrt(ag["norm_obs"][1]) + 1e-8), -5.0, 5.0)
    o = torch.as_tensor(obs, dtype=torch.float32)
    dist = torch.distributions.Normal(ag["actor"](o), ag["log_std"].exp())
    z = dist.sample() if amostrar else dist.mean
    return z.numpy(), float(dist.log_prob(z).sum()), float(ag["critic"](o))


# 6. Execucao: Random, treino e avaliacao

print(f"[config] {vars(args)}")
print(f"HLC: obs {obs_H} -> acao {act_H} | LLC: obs {obs_L} -> acao {act_L}")
os.makedirs(args.out, exist_ok=True)
arq = open(os.path.join(args.out, "train_log.csv"), "w", newline="")
log = csv.writer(arq)
log.writerow(["episode", "aoi", "aoi_r", "aoi_t", "outage", "eh", "return",
              "H_clipfrac", "H_kl", "H_std", "L_clipfrac", "L_kl", "L_std", "align_r", "align_t"])

episodios = ([("random", i) for i in range(1000, 1020)]
             + [("treino", i) for i in range(1, args.episodes + 1)]
             + [("avaliacao", i) for i in range(1000, 1020)])
aoi = {"random": [], "treino": [], "avaliacao": []}     # AoI media de cada episodio
t0 = time.time()

for modo, ep in episodios:
    # treino usa um ambiente so; Random e avaliacao, um por semente
    if modo != "treino" or ep == 1:
        rng = np.random.default_rng(args.seed if modo == "treino" else ep)
        los_f_r = np.exp(1j * rng.uniform(0, 2 * np.pi, K))
        los_f_t = np.exp(1j * rng.uniform(0, 2 * np.pi, K))
        rng_random = np.random.default_rng(ep)          # acoes da politica Random
    e = iniciar(rng, los_f_r, los_f_t)
    s = observar(e)
    metricas = []

    # Algoritmo 1; a volta extra (t = T) so calcula o valor final para o GAE
    for t in range(T + 1):
        if modo == "random":
            if t == T:
                break
            a_H, a_L = rng_random.uniform(-1, 1, act_H), rng_random.uniform(-1, 1, act_L)
        else:
            amostrar = modo == "treino" and t < T
            a_H, logp_H, v_H = agir(hlc, s, amostrar)
            # observacao do LLC: estado, par, beta e fases anteriores
            th_ant = np.concatenate([e["th_r"], e["th_t"]])
            o_L = np.concatenate([s, np.arange(K) == np.argmax(a_H[:K]), np.clip(a_H[K:], -1, 1),
                                  np.cos(th_ant), np.sin(th_ant)]).astype(np.float32)
            a_L, logp_L, v_L = agir(llc, o_L, amostrar)
            if t == T:
                break
        r, r_L, m = slot(e, a_H, a_L)
        metricas.append(m)
        if modo == "treino":
            hlc["buf"].append((s, a_H, logp_H, v_H, r))
            llc["buf"].append((o_L, a_L, logp_L, v_L, r_L))
        s = observar(e)

    aoi[modo].append(np.mean([m["aoi"] for m in metricas]))
    if modo == "random" and ep == 1019:
        print(f"AoI media da politica Random (avaliacao): {np.mean(aoi['random']):.3f}")
    if modo != "treino":
        continue

    # atualizacao PPO dos dois agentes
    stats = []
    for ag, v_fim in ((hlc, v_H), (llc, v_L)):
        obs, act, logp_old, val, rew = (np.array(x, dtype=np.float32) for x in zip(*ag["buf"]))
        ag["buf"] = []
        if args.normalize:
            # normaliza com as estatisticas do episodio e depois as atualiza
            obs_bruta, rew_bruta = obs, rew
            obs = np.clip((obs - ag["norm_obs"][0]) / (np.sqrt(ag["norm_obs"][1]) + 1e-8), -5.0, 5.0)
            rew = rew / (np.sqrt(ag["norm_rew"][1]) + 1e-8)
            for nome, x in (("norm_obs", obs_bruta), ("norm_rew", rew_bruta)):
                media, var, n = ag[nome]
                x = x.astype(np.float64)
                dif, tot = x.mean(axis=0) - media, n + T
                ag[nome] = (media + dif * T / tot,
                            (var * n + x.var(axis=0) * T + dif ** 2 * n * T / tot) / tot, tot)

        # vantagem (GAE)
        adv, acum, v_prox = np.zeros(T, dtype=np.float32), 0.0, v_fim
        for t in reversed(range(T)):
            acum = rew[t] + args.gamma * v_prox - val[t] + args.gamma * lam * acum
            adv[t], v_prox = acum, val[t]
        ret = torch.as_tensor(adv + val)
        adv = torch.as_tensor(adv)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        obs, act, logp_old = (torch.as_tensor(x, dtype=torch.float32) for x in (obs, act, logp_old))

        kls, clipfracs = [], []
        for _ in range(epochs):
            kls_epoca = []
            for mb in torch.randperm(T).split(minibatch):
                dist = torch.distributions.Normal(ag["actor"](obs[mb]), ag["log_std"].exp())
                logp = dist.log_prob(act[mb]).sum(-1)
                ratio = torch.exp(logp - logp_old[mb])

                # perda clipada do PPO
                pi_loss = -torch.min(ratio * adv[mb],
                                     torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv[mb]).mean()
                v_loss = ((ag["critic"](obs[mb]).squeeze(-1) - ret[mb]) ** 2).mean()
                entropia = dist.entropy().sum(-1).mean()
                loss = pi_loss + vf_coef * v_loss - ag["ent_coef"] * entropia

                ag["opt"].zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ag["params"], max_grad_norm)
                ag["opt"].step()

                kls_epoca.append((logp_old[mb] - logp).mean().item())
                clipfracs.append(((ratio - 1).abs() > clip_eps).float().mean().item())
            kls += kls_epoca
            # early-stop por KL
            if ag["target_kl"] > 0 and np.mean(kls_epoca) > ag["target_kl"]:
                break
        stats += [np.mean(clipfracs), np.mean(kls), ag["log_std"].exp().mean().item()]

    # log do episodio
    m = {c: np.mean([x[c] for x in metricas]) for c in ("aoi", "aoi_r", "aoi_t", "outage", "eh", "align_r", "align_t")}
    m["return"] = sum(x["return"] for x in metricas)
    log.writerow([ep, m["aoi"], m["aoi_r"], m["aoi_t"], m["outage"], m["eh"], m["return"], *stats, m["align_r"], m["align_t"]])
    if ep % 50 == 0:
        arq.flush()
        print(f"ep {ep:5d} | AoI {m['aoi']:.2f} (r {m['aoi_r']:.2f}, t {m['aoi_t']:.2f}) "
              f"| outage {m['outage']:.2f} | ret {m['return']:.1f} "
              f"| align r {m['align_r']:.2f} t {m['align_t']:.2f} "
              f"| sig_H {stats[2]:.2f} sig_L {stats[5]:.2f} | {time.time() - t0:.0f}s")

arq.close()
aoi_random, aoi_agente = np.mean(aoi["random"]), np.mean(aoi["avaliacao"])
print(f"\nAvaliacao deterministica - HDRL-PPO: {aoi_agente:.3f} | Random: {aoi_random:.3f}")


# 7. Pesos e grafico

torch.save({nome: {"actor": ag["actor"].state_dict(), "critic": ag["critic"].state_dict(),
                   "log_std": ag["log_std"].detach()} for nome, ag in (("hlc", hlc), ("llc", llc))},
           os.path.join(args.out, "hdrl_ppo.pt"))

hist, win = aoi["treino"], 25
plt.figure(figsize=(7, 4))
plt.plot(range(1, len(hist) + 1), hist, alpha=0.25, color="C0")
if len(hist) >= win:
    plt.plot(range(win, len(hist) + 1), np.convolve(hist, np.ones(win) / win, mode="valid"), color="C0",
             label="HDRL-PPO (treino, media movel 25)")
plt.axhline(aoi_random, color="C3", ls="--", label=f"Random ({aoi_random:.2f})")
plt.axhline(aoi_agente, color="C2", ls=":", label=f"HDRL-PPO deterministico ({aoi_agente:.2f})")
plt.xlabel("Episodio"); plt.ylabel("AoI media (slots)")
plt.title("Convergencia da AoI")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
png = os.path.join(args.out, "convergencia_aoi.png")
plt.savefig(png, dpi=150)
print(f"grafico salvo em {png}")
