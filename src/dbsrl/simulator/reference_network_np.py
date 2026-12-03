"""Reference network (NumPy float64): a literal transcription of CTX_BG_TH_network() in the authors'
code (ModelDB 206232, commit 0addcc04). Variable names, constants and update order follow the
MATLAB source; constants are hard-coded here independently of configs/phase1_sim.yaml.

The only change in method: the source computes each synaptic conductance as a sum of a sampled
kernel over stored spike times (truncated at 1000 ms). Here the identical sum is carried by exact
discrete propagators (alpha: 2 states, bi-exponential: 2 states) plus delay ring buffers.
tests/test_kernels.py proves this equals the source's kernel-table sum.

Vectorised over a batch of network instances: every array has shape (batch, 10).
"""
from __future__ import annotations

import numpy as np

from . import reference_np as R

DT = 0.01
TAU, TAU_I, GPEAK, GPEAK1 = 5.0, 13.0, 0.43, 0.3
CONST = GPEAK / (TAU * np.exp(-1))
CONST1 = GPEAK1 / (TAU * np.exp(-1))


def _biexp_f(td_dummy, taud, taur):
    tp = (taud * taur) / (taud - taur) * np.log(taud / taur)
    return 1.0 / (np.exp(-tp / taud) - np.exp(-tp / taur))


# name: (source population, kind, amplitude, tau or (taud, taur), delay ms)
KERNELS = {
    "S7":   ("th",  "alpha", CONST, TAU, 5.0),
    "S2a":  ("stn", "biexp", GPEAK * _biexp_f(2, 2.5, 0.4), (2.5, 0.4), 2.0),
    "S2an": ("stn", "biexp", GPEAK * _biexp_f(2, 67, 2), (67.0, 2.0), 2.0),
    "S2b":  ("stn", "alpha", CONST, TAU, 1.5),
    "S3a":  ("gpe", "biexp", GPEAK1 * _biexp_f(4, 7.7, 0.4), (7.7, 0.4), 4.0),
    "S3b":  ("gpe", "alpha", CONST1, TAU, 3.0),
    "S3c":  ("gpe", "alpha", CONST1, TAU, 1.0),
    "S4":   ("gpi", "alpha", CONST1, TAU, 5.0),
    "S5":   ("d2",  "alpha", CONST1, TAU, 5.0),
    "S9":   ("d1",  "alpha", CONST1, TAU, 4.0),
    "S6a":  ("rs",  "alpha", CONST, TAU, 5.1),
    "S6b":  ("rs",  "biexp", GPEAK * _biexp_f(5.9, 2.49, 0.5), (2.49, 0.5), 5.9),
    "S6bn": ("rs",  "biexp", GPEAK * _biexp_f(5.9, 90, 2), (90.0, 2.0), 5.9),
}
RING = 600  # > max delay in steps (590)


class Kernels:
    """Exact discrete-time sums of delayed alpha / bi-exponential kernels over past spikes."""

    def __init__(self, shape, dt=DT):
        self.dt, self.k = dt, 0
        self.ring = {p: np.zeros((RING,) + shape) for p in ("th", "stn", "gpe", "gpi", "d2", "d1", "rs")}
        self.st = {}
        for name, (_, kind, amp, tau, td) in KERNELS.items():
            D = int(round(td / dt))
            if kind == "alpha":
                q = np.exp(-dt / tau); self.st[name] = [np.zeros(shape), np.zeros(shape), q, None, D]
            else:
                qd, qr = np.exp(-dt / tau[0]), np.exp(-dt / tau[1])
                self.st[name] = [np.zeros(shape), np.zeros(shape), qd, qr, D]

    def push_and_update(self, spikes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Store this step's spikes, start kernels whose delay has elapsed, return S values."""
        self.k += 1
        for p, s in spikes.items():
            self.ring[p][self.k % RING] = s
        out = {}
        for name, (src, kind, amp, tau, td) in KERNELS.items():
            A, B, q1, q2, D = self.st[name]
            starts = self.ring[src][(self.k - D) % RING] if self.k - D >= 1 else 0.0
            if kind == "alpha":
                B = q1 * (B + A); A = q1 * A + starts
                out[name] = amp * self.dt * B
            else:
                A = q1 * A + starts; B = q2 * B + starts
                out[name] = amp * (A - B)
            self.st[name][0], self.st[name][1] = A, B
        return out


def simulate(inst: dict, pd: float, tmax_ms: float, dbs_freq: float = 0.0, amplitude: float = 300.0,
             PW: float = 0.3, dt: float = DT, record_neurons: bool = False):
    """inst: stacked instance arrays (batch first). Returns per-ms population spike counts
    {pop: (batch, n_ms)}, the anti-aliased LFP proxy sampled at 1 kHz (batch, n_ms) and optionally per-neuron counts."""
    with np.errstate(all="ignore"):
        return _simulate(inst, pd, tmax_ms, dbs_freq, amplitude, PW, dt, record_neurons)


def _simulate(inst, pd, tmax_ms, dbs_freq, amplitude, PW, dt, record_neurons):
    Bn, n = inst["V0_th"].shape
    shp = (Bn, n)
    nsteps = int(round(tmax_ms / dt)); per_ms = int(round(1 / dt)); n_ms = nsteps // per_ms
    perm = inst["perm"]                                   # (batch, 15, 10)
    take = lambda x, j: np.take_along_axis(x, perm[:, j, :], axis=1)

    vth, vsn, vge, vgi = inst["V0_th"].copy(), inst["V0_stn"].copy(), inst["V0_gpe"].copy(), inst["V0_gpi"].copy()
    vstr_indr, vstr_dr = inst["V0_d2"].copy(), inst["V0_d1"].copy()
    ae, be, ce, de, ai, bi, ci, di = 0.02, 0.2, -65, 8, 0.1, 0.2, -65, 2
    ve = np.full(shp, ce, float); ue = np.full(shp, be * ce); vi = np.full(shp, ci, float); ui = np.full(shp, bi * ci)

    gl = [0.05, 0.35, 0.1, 0.1]; El = [-70, -60, -65, -67]; gna = [3, 49, 120, 100]; Ena = [50, 60, 55, 50]
    gk = [5, 57, 30, 80]; Ek = [-75, -90, -80, -100]; gt = [5, 5, 0.5]; Et = 0; gca = [0, 2, 0.15]
    Eca = [0, 140, 120]; Em = -100; gahp = [0, 20, 10]; k1 = [0, 15, 10]; kca = [0, 22.5, 15]
    ga, gL, gcak = 5, 15, 1
    CAsn2 = 0.005 * np.ones(shp); Cao = 2000
    Esyn = [-85, 0, -85, 0, -85, -85, -80]

    N3, N4 = R.gpe_ninf(vge), R.gpe_ninf(vgi); H1 = R.th_hinf(vth); H3, H4 = R.gpe_hinf(vge), R.gpe_hinf(vgi)
    R1 = R.th_rinf(vth); R3, R4 = R.gpe_rinf(vge), R.gpe_rinf(vgi); CA3 = 0.1 * np.ones(shp); CA4 = CA3.copy()
    N2, H2, M2 = R.stn_ninf(vsn), R.stn_hinf(vsn), R.stn_minf(vsn); A2, B2, C2 = R.stn_ainf(vsn), R.stn_binf(vsn), R.stn_cinf(vsn)
    D2, D1, P2, Q2, R2 = R.stn_d2inf(vsn), R.stn_d1inf(vsn), R.stn_pinf(vsn), R.stn_qinf(vsn), R.stn_rinf(vsn)
    ss = lambda a, b, V: a(V) / (a(V) + b(V))
    m5, h5, n5, p5 = ss(R.alpham, R.betam, vstr_indr), ss(R.alphah, R.betah, vstr_indr), ss(R.alphan, R.betan, vstr_indr), ss(R.alphap, R.betap, vstr_indr)
    m6, h6, n6, p6 = ss(R.alpham, R.betam, vstr_dr), ss(R.alphah, R.betah, vstr_dr), ss(R.alphan, R.betan, vstr_dr), ss(R.alphap, R.betap, vstr_dr)

    gcorsna, gcorsnn = inst["gcorsna"], inst["gcorsnn"]
    gcordrstr = (0.07 - 0.044 * pd) + inst["gcordrstr_jitter"]; ggege = inst["ggege"]
    gsngen, gsngea, gsngi = inst["gsngen"], inst["gsngea"], inst["gsngi"]
    ggith, ggesn, gstrgpe, gstrgpi, ggigi, gm, ggaba = 0.112, 0.5, 0.5, 0.5, 0.5, 1, 0.1
    gcorindrstr, gie, gthcor, gei = 0.07, 0.2, 0.15, 0.1

    K = Kernels(shp, dt)
    S = {name: np.zeros(shp) for name in KERNELS}
    S1a, S1b, S1c, S8, Z1a, Z1b = (np.zeros(shp) for _ in range(6))
    rshift = lambda x, k: np.roll(x, -k, axis=1)   # y[j] = x[j+k]

    period = int(round((1000.0 / dbs_freq) / dt)) if dbs_freq > 0 else 0
    pw = int(round(PW / dt))
    pops = ("th", "stn", "gpe", "gpi", "d2", "d1", "rs", "fsi")
    counts = {p: np.zeros((Bn, n_ms), np.int32) for p in pops}
    lfp = np.zeros((Bn, n_ms))
    lp_a = 1.0 - np.exp(-dt * 2 * np.pi * 200.0 / 1000.0); lp = [np.zeros(Bn) for _ in range(4)]  # anti-alias, 4 x 1st order, 200 Hz
    neur = np.zeros((Bn, len(pops), n, n_ms), np.int8) if record_neurons else None

    for step in range(1, nsteps + 1):
        V1, V2, V3, V4, V5, V6, V7, V8 = vth, vsn, vge, vgi, vstr_indr, vstr_dr, ve, vi
        Idbs = amplitude if (period and step % period < pw) else 0.0   # source Idbs(i), i = step + 1
        # shifted synaptic copies (source: S21a(2:n)=S2a(1:n-1) -> j receives j-1, etc.)
        S21a, S21an, S21b = rshift(S["S2a"], -1), rshift(S["S2an"], -1), rshift(S["S2b"], -1)
        S31a, S31b, S31c = rshift(S["S3a"], 1), rshift(S["S3b"], 1), rshift(S["S3c"], 1)
        S32c, S32b = rshift(S["S3c"], -2), rshift(S["S3b"], -2)
        S61b, S61bn = rshift(S["S6b"], 1), rshift(S["S6bn"], 1)
        Sd2 = sum(take(S1c, j) for j in range(4)); Sfsi = sum(take(S1b, j) for j in range(4, 8))
        Srs = sum(take(S1a, j) for j in range(8, 12)); Sd1 = sum(take(S8, j) for j in range(12, 15))
        S5all, S9all = S["S5"].sum(1, keepdims=True), S["S9"].sum(1, keepdims=True)

        m1, m3, m4 = R.th_minf(V1), R.gpe_minf(V3), R.gpe_minf(V4)
        n3, n4, h1, h3, h4 = R.gpe_ninf(V3), R.gpe_ninf(V4), R.th_hinf(V1), R.gpe_hinf(V3), R.gpe_hinf(V4)
        p1, a3, a4, s3, s4 = R.th_pinf(V1), R.gpe_ainf(V3), R.gpe_ainf(V4), R.gpe_sinf(V3), R.gpe_sinf(V4)
        r1, r3, r4 = R.th_rinf(V1), R.gpe_rinf(V3), R.gpe_rinf(V4)
        tn3, tn4, th1, th3, th4 = R.gpe_taun(V3), R.gpe_taun(V4), R.th_tauh(V1), R.gpe_tauh(V3), R.gpe_tauh(V4)
        tr1, tr3, tr4 = R.th_taur(V1), 30, 30
        n2, m2, h2, a2, b2, c2 = R.stn_ninf(V2), R.stn_minf(V2), R.stn_hinf(V2), R.stn_ainf(V2), R.stn_binf(V2), R.stn_cinf(V2)
        d2, d1, p2, q2, r2 = R.stn_d2inf(V2), R.stn_d1inf(V2), R.stn_pinf(V2), R.stn_qinf(V2), R.stn_rinf(V2)
        td2, tr2 = 130, 2
        tn2, tm2, th2, ta2, tb2 = R.stn_taun(V2), R.stn_taum(V2), R.stn_tauh(V2), R.stn_taua(V2), R.stn_taub(V2)
        tc2, td1, tp2, tq2 = R.stn_tauc(V2), R.stn_taud1(V2), R.stn_taup(V2), R.stn_tauq(V2)
        Ecasn = R.con * np.log(Cao / CAsn2)

        Il1 = gl[0] * (V1 - El[0]); Ina1 = gna[0] * m1 ** 3 * H1 * (V1 - Ena[0])
        Ik1 = gk[0] * (0.75 * (1 - H1)) ** 4 * (V1 - Ek[0]); It1 = gt[0] * p1 ** 2 * R1 * (V1 - Et)
        Igith = ggith * (V1 - Esyn[5]) * S["S4"]; Iappth = 1.2

        Ina2 = gna[1] * M2 ** 3 * H2 * (V2 - Ena[1]); Ik2 = gk[1] * N2 ** 4 * (V2 - Ek[1])
        Ia2 = ga * A2 ** 2 * B2 * (V2 - Ek[1]); IL2 = gL * C2 ** 2 * D1 * D2 * (V2 - Ecasn)
        It2 = gt[1] * P2 ** 2 * Q2 * (V2 - Ecasn); Icak2 = gcak * R2 ** 2 * (V2 - Ek[1]); Il2 = gl[1] * (V2 - El[1])
        Igesn = ggesn * ((V2 - Esyn[0]) * (S["S3a"] + S31a))
        Icorsnampa = gcorsna * (V2 - Esyn[1]) * (S["S6b"] + S61b)
        Icorsnnmda = gcorsnn * (V2 - Esyn[1]) * (S["S6bn"] + S61bn)

        Il3 = gl[2] * (V3 - El[2]); Ik3 = gk[2] * N3 ** 4 * (V3 - Ek[2]); Ina3 = gna[2] * m3 ** 3 * H3 * (V3 - Ena[2])
        It3 = gt[2] * a3 ** 3 * R3 * (V3 - Eca[2]); Ica3 = gca[2] * s3 ** 2 * (V3 - Eca[2])
        Iahp3 = gahp[2] * (V3 - Ek[2]) * (CA3 / (CA3 + k1[2]))
        Isngeampa = gsngea * ((V3 - Esyn[1]) * (S["S2a"] + S21a))
        Isngenmda = gsngen * ((V3 - Esyn[1]) * (S["S2an"] + S21an))
        Igege = (0.25 * (pd * 3 + 1)) * ggege * ((V3 - Esyn[2]) * (S31c + S32c))
        Istrgpe = gstrgpe * (V3 - Esyn[5]) * S5all; Iappgpe = 3

        Il4 = gl[2] * (V4 - El[2]); Ik4 = gk[2] * N4 ** 4 * (V4 - Ek[2]); Ina4 = gna[2] * m4 ** 3 * H4 * (V4 - Ena[2])
        It4 = gt[2] * a4 ** 3 * R4 * (V4 - Eca[2]); Ica4 = gca[2] * s4 ** 2 * (V4 - Eca[2])
        Iahp4 = gahp[2] * (V4 - Ek[2]) * (CA4 / (CA4 + k1[2]))
        Isngi = gsngi * ((V4 - Esyn[3]) * (S["S2b"] + S21b))
        Igigi = ggigi * ((V4 - Esyn[4]) * (S31b + S32b))
        Istrgpi = gstrgpi * (V4 - Esyn[5]) * S9all; Iappgpi = 3

        Ina5 = gna[3] * m5 ** 3 * h5 * (V5 - Ena[3]); Ik5 = gk[3] * n5 ** 4 * (V5 - Ek[3]); Il5 = gl[3] * (V5 - El[3])
        Im5 = (2.6 - 1.1 * pd) * gm * p5 * (V5 - Em); Igaba5 = (ggaba / 4) * (V5 - Esyn[6]) * Sd2
        Icorstr5 = gcorindrstr * (V5 - Esyn[1]) * S["S6a"]
        Ina6 = gna[3] * m6 ** 3 * h6 * (V6 - Ena[3]); Ik6 = gk[3] * n6 ** 4 * (V6 - Ek[3]); Il6 = gl[3] * (V6 - El[3])
        Im6 = (2.6 - 1.1 * pd) * gm * p6 * (V6 - Em); Igaba6 = (ggaba / 3) * (V6 - Esyn[6]) * Sd1
        Icorstr6 = gcordrstr * (V6 - Esyn[1]) * S["S6a"]
        Iie = gie * (V7 - Esyn[0]) * Sfsi; Ithcor = gthcor * (V7 - Esyn[1]) * S["S7"]
        Iei = gei * (V8 - Esyn[1]) * Srs

        vth = V1 + dt * (-Il1 - Ik1 - Ina1 - It1 - Igith + Iappth)
        H1 = H1 + dt * ((h1 - H1) / th1); R1 = R1 + dt * ((r1 - R1) / tr1)
        vsn = V2 + dt * (-Ina2 - Ik2 - Ia2 - IL2 - It2 - Icak2 - Il2 - Igesn - Icorsnampa - Icorsnnmda + Idbs)
        N2, H2, M2 = N2 + dt * ((n2 - N2) / tn2), H2 + dt * ((h2 - H2) / th2), M2 + dt * ((m2 - M2) / tm2)
        A2, B2, C2 = A2 + dt * ((a2 - A2) / ta2), B2 + dt * ((b2 - B2) / tb2), C2 + dt * ((c2 - C2) / tc2)
        D2, D1 = D2 + dt * ((d2 - D2) / td2), D1 + dt * ((d1 - D1) / td1)
        P2, Q2, R2 = P2 + dt * ((p2 - P2) / tp2), Q2 + dt * ((q2 - Q2) / tq2), R2 + dt * ((r2 - R2) / tr2)
        CAsn2 = CAsn2 + dt * ((-R.alp * (IL2 + It2)) - (R.Kca * CAsn2))
        vge = V3 + dt * (-Il3 - Ik3 - Ina3 - It3 - Ica3 - Iahp3 - Isngeampa - Isngenmda - Igege - Istrgpe + Iappgpe)
        N3, H3, R3 = N3 + dt * (0.1 * (n3 - N3) / tn3), H3 + dt * (0.05 * (h3 - H3) / th3), R3 + dt * ((r3 - R3) / tr3)
        CA3 = CA3 + dt * (1e-4 * (-Ica3 - It3 - kca[2] * CA3))
        vgi = V4 + dt * (-Il4 - Ik4 - Ina4 - It4 - Ica4 - Iahp4 - Isngi - Igigi - Istrgpi + Iappgpi)
        N4, H4, R4 = N4 + dt * (0.1 * (n4 - N4) / tn4), H4 + dt * (0.05 * (h4 - H4) / th4), R4 + dt * ((r4 - R4) / tr4)
        CA4 = CA4 + dt * (1e-4 * (-Ica4 - It4 - kca[2] * CA4))
        vstr_indr = V5 + dt * (-Ina5 - Ik5 - Il5 - Im5 - Igaba5 - Icorstr5)
        m5, h5 = m5 + dt * (R.alpham(V5) * (1 - m5) - R.betam(V5) * m5), h5 + dt * (R.alphah(V5) * (1 - h5) - R.betah(V5) * h5)
        n5, p5 = n5 + dt * (R.alphan(V5) * (1 - n5) - R.betan(V5) * n5), p5 + dt * (R.alphap(V5) * (1 - p5) - R.betap(V5) * p5)
        S1c = S1c + dt * ((2 * (1 + np.tanh(V5 / 4)) * (1 - S1c)) - (S1c / TAU_I))
        vstr_dr = V6 + dt * (-Ina6 - Ik6 - Il6 - Im6 - Igaba6 - Icorstr6)
        m6, h6 = m6 + dt * (R.alpham(V6) * (1 - m6) - R.betam(V6) * m6), h6 + dt * (R.alphah(V6) * (1 - h6) - R.betah(V6) * h6)
        n6, p6 = n6 + dt * (R.alphan(V6) * (1 - n6) - R.betan(V6) * n6), p6 + dt * (R.alphap(V6) * (1 - p6) - R.betap(V6) * p6)
        S8 = S8 + dt * ((2 * (1 + np.tanh(V6 / 4)) * (1 - S8)) - (S8 / TAU_I))

        ve = V7 + dt * ((0.04 * V7 ** 2) + (5 * V7) + 140 - ue - Iie - Ithcor)
        ue_new = ue + dt * (ae * ((be * V7) - ue))
        rs_fire = V7 >= 30
        ve = np.where(rs_fire, ce, ve); ue = np.where(rs_fire, ue + de, ue_new)
        uce = np.where((V7 < -10) & (ve > -10), CONST / dt, 0.0)
        S1a = S1a + dt * Z1a; Z1a = Z1a + dt * (uce - 2 / TAU * Z1a - 1 / TAU ** 2 * S1a)
        vi = V8 + dt * ((0.04 * V8 ** 2) + (5 * V8) + 140 - ui - Iei)
        ui_new = ui + dt * (ai * ((bi * V8) - ui))
        fsi_fire = V8 >= 30
        vi = np.where(fsi_fire, ci, vi); ui = np.where(fsi_fire, ui + di, ui_new)
        uci = np.where((V8 < -10) & (vi > -10), CONST / dt, 0.0)
        S1b = S1b + dt * Z1b; Z1b = Z1b + dt * (uci - 2 / TAU * Z1b - 1 / TAU ** 2 * S1b)

        up = lambda a, b, th: ((a < th) & (b > th)).astype(float)
        S = K.push_and_update({"th": up(V1, vth, -10), "stn": up(V2, vsn, -10), "gpe": up(V3, vge, -10),
                               "gpi": up(V4, vgi, -10), "d2": up(V5, vstr_indr, -10), "d1": up(V6, vstr_dr, -10),
                               "rs": rs_fire.astype(float)})

        ms = (step - 1) // per_ms
        rec = lambda a, b: (a <= -20) & (b > -20)
        sp = [rec(V1, vth), rec(V2, vsn), rec(V3, vge), rec(V4, vgi), rec(V5, vstr_indr), rec(V6, vstr_dr),
              rec(V7, ve), rec(V8, vi)]
        for i, p in enumerate(pops):
            counts[p][:, ms] += sp[i].sum(1)
            if record_neurons:
                neur[:, i, :, ms] += sp[i]
        Vref = -60.0                                      # fixed driving force (project LFP proxy, CHANGE_LOG 1.3-E2)
        x = (ggesn * (Vref - Esyn[0]) * (S["S3a"] + S31a) + gcorsna * (Vref - Esyn[1]) * (S["S6b"] + S61b)
             + gcorsnn * (Vref - Esyn[1]) * (S["S6bn"] + S61bn)).sum(1)
        for i in range(4):
            lp[i] = lp[i] + lp_a * (x - lp[i]); x = lp[i]
        lfp[:, ms] = x                                    # sample at the end of each ms

    return counts, lfp, neur
