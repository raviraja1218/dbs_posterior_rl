"""Independent Brian2 implementation of the Kumaravelu et al. 2016 network (step 1.4 cross-check).

Written separately from the JAX simulator: Brian2 equation strings, Brian2 synapses with native delays,
and kernel conductances as linear ODEs triggered by spike events (alpha: s' = -s/tau + z, z' = -z/tau,
z += C; bi-exponential: two decaying traces). Forward Euler at the same dt, run on the CPU.
Variables are dimensionless; every equation is divided by ms. Parameters come from
configs/phase1_sim.yaml and the network instance (structure.make_instance).

Source timing kept: synaptic events on upward -10 mV crossings (HH cells) or Izhikevich resets;
recorded spikes on upward -20 mV crossings; Izhikevich reset applied when the previous step's v >= 30.
"""
from __future__ import annotations

import math
import shutil

import numpy as np

N = 10


def _setup(dt_ms: float, target: str | None):
    import brian2 as b2
    b2.start_scope()
    b2.prefs.codegen.target = target or ("cython" if shutil.which("gcc") else "numpy")
    b2.defaultclock.dt = dt_ms * b2.ms
    return b2


def _alpha_C(peak, tau):
    return peak / (tau * math.exp(-1))


def _biexp_amp(peak, taud, taur):
    tp = taud * taur / (taud - taur) * math.log(taud / taur)
    return peak / (math.exp(-tp / taud) - math.exp(-tp / taur))


def simulate(inst: dict, pd: float, tmax_ms: float, dt_ms: float = 0.01, target: str | None = None) -> dict:
    """One network instance (unstacked arrays). Returns recorded spike counts per 1 ms bin per population
    (dict pop -> (n_ms,)) and the code-generation target used."""
    b2 = _setup(dt_ms, target)
    ms = b2.ms
    track = """
    vprev : 1
    uprev : 1
    """
    events_hh = {"up10": "v > -10 and vprev < -10", "rec": "v > -20 and vprev <= -20"}
    end_update = "vprev = v"

    # ---------------- thalamus
    th = b2.NeuronGroup(N, """
    dv/dt = (-0.05*(v+70) - 3*(1/(1+exp(-(v+37)/7)))**3*H*(v-50) - 5*(0.75*(1-H))**4*(v+75)
             - 5*(1/(1+exp(-(v+60)/6.2)))**2*R*v - 0.112*(v+85)*s_gi + 1.2)/ms : 1
    dH/dt = (1/(1+exp((v+41)/4)) - H)/(1/(0.128*exp(-(v+46)/18) + 4/(1+exp(-(v+23)/5))))/ms : 1
    dR/dt = (1/(1+exp((v+84)/4)) - R)/(0.15*(28+exp(-(v+25)/10.5)))/ms : 1
    ds_gi/dt = (-s_gi/5 + z_gi)/ms : 1
    dz_gi/dt = -z_gi/5/ms : 1
    """ + track, events=dict(events_hh), method="euler", name="th")

    # ---------------- STN
    stn = b2.NeuronGroup(N, """
    Eca = 12.83877*log(2000/Ca) : 1
    IL = 15*C**2*D1*D2*(v-Eca) : 1
    It = 5*P**2*Q*(v-Eca) : 1
    dv/dt = (-49*M**3*H*(v-60) - 57*Nk**4*(v+90) - 5*A**2*B*(v+90) - IL - It - 1*Rr**2*(v+90)
             - 0.35*(v+60) - 0.5*(v+85)*amp_ge*(Age-Bge) - gcorsna*v*amp_ca*(Aca-Bca)
             - gcorsnn*v*amp_cn*(Acn-Bcn))/ms : 1
    dNk/dt = (1/(1+exp(-(v+41)/14)) - Nk)/(11/(exp((v+40)/40)+exp(-(v+40)/50)))/ms : 1
    dH/dt = (1/(1+exp((v+45.5)/6.4)) - H)/(24.5/(exp((v+50)/15)+exp(-(v+50)/16)))/ms : 1
    dM/dt = (1/(1+exp(-(v+40)/8)) - M)/(0.2+3/(1+exp((v+53)/0.7)))/ms : 1
    dA/dt = (1/(1+exp(-(v+45)/14.7)) - A)/(1+1/(1+exp((v+40)/0.5)))/ms : 1
    dB/dt = (1/(1+exp((v+90)/7.5)) - B)/(200/(exp((v+60)/30)+exp(-(v+40)/10)))/ms : 1
    dC/dt = (1/(1+exp(-(v+30.6)/5)) - C)/(45+10/(exp((v+27)/20)+exp(-(v+50)/15)))/ms : 1
    dD2/dt = (1/(1+exp((v-0.1)/0.02)) - D2)/130/ms : 1
    dD1/dt = (1/(1+exp((v+60)/7.5)) - D1)/(400+500/(exp((v+40)/15)+exp(-(v+20)/20)))/ms : 1
    dP/dt = (1/(1+exp(-(v+56)/6.7)) - P)/(5+0.33/(exp((v+27)/10)+exp(-(v+102)/15)))/ms : 1
    dQ/dt = (1/(1+exp((v+85)/5.8)) - Q)/(400/(exp((v+50)/15)+exp(-(v+50)/16)))/ms : 1
    dRr/dt = (1/(1+exp(-(v-0.17)/0.08)) - Rr)/2/ms : 1
    dCa/dt = (-(1/(2*96485))*(IL+It) - 2e-3*Ca)/ms : 1
    dAge/dt = -Age/7.7/ms : 1
    dBge/dt = -Bge/0.4/ms : 1
    dAca/dt = -Aca/2.49/ms : 1
    dBca/dt = -Bca/0.5/ms : 1
    dAcn/dt = -Acn/90/ms : 1
    dBcn/dt = -Bcn/2/ms : 1
    gcorsna : 1
    gcorsnn : 1
    amp_ge : 1 (shared)
    amp_ca : 1 (shared)
    amp_cn : 1 (shared)
    """ + track, events=dict(events_hh), method="euler", name="stn")

    # ---------------- GPe / GPi (shared intrinsic equations)
    gp_intr = """
    Ica = 0.15*(1/(1+exp(-(v+35)/2)))**2*(v-120) : 1
    It = 0.5*(1/(1+exp(-(v+57)/2)))**3*R*(v-120) : 1
    Iint = 0.1*(v+65) + 30*Nk**4*(v+80) + 120*(1/(1+exp(-(v+37)/10)))**3*H*(v-55) + It + Ica
           + 10*(v+80)*(CA/(CA+10)) : 1
    dNk/dt = 0.1*(1/(1+exp(-(v+50)/14)) - Nk)/(0.05+0.27/(1+exp((v+40)/12)))/ms : 1
    dH/dt = 0.05*(1/(1+exp((v+58)/12)) - H)/(0.05+0.27/(1+exp((v+40)/12)))/ms : 1
    dR/dt = (1/(1+exp((v+70)/2)) - R)/30/ms : 1
    dCA/dt = 1e-4*(-Ica - It - 15*CA)/ms : 1
    """
    gpe = b2.NeuronGroup(N, gp_intr + """
    dv/dt = (-Iint - gsngea*v*amp_sa*(Asa-Bsa) - gsngen*v*amp_sn*(Asn-Bsn)
             - ggege_eff*(v+85)*s_gg - 0.5*(v+85)*s_st + 3)/ms : 1
    dAsa/dt = -Asa/2.5/ms : 1
    dBsa/dt = -Bsa/0.4/ms : 1
    dAsn/dt = -Asn/67/ms : 1
    dBsn/dt = -Bsn/2/ms : 1
    ds_gg/dt = (-s_gg/5 + z_gg)/ms : 1
    dz_gg/dt = -z_gg/5/ms : 1
    ds_st/dt = (-s_st/5 + z_st)/ms : 1
    dz_st/dt = -z_st/5/ms : 1
    gsngea : 1
    gsngen : 1
    ggege_eff : 1
    amp_sa : 1 (shared)
    amp_sn : 1 (shared)
    """ + track, events=dict(events_hh), method="euler", name="gpe")
    gpi = b2.NeuronGroup(N, gp_intr + """
    dv/dt = (-Iint - gsngi*v*s_sg - 0.5*(v+85)*s_ggi - 0.5*(v+85)*s_d1 + 3)/ms : 1
    ds_sg/dt = (-s_sg/5 + z_sg)/ms : 1
    dz_sg/dt = -z_sg/5/ms : 1
    ds_ggi/dt = (-s_ggi/5 + z_ggi)/ms : 1
    dz_ggi/dt = -z_ggi/5/ms : 1
    ds_d1/dt = (-s_d1/5 + z_d1)/ms : 1
    dz_d1/dt = -z_d1/5/ms : 1
    gsngi : 1
    """ + track, events=dict(events_hh), method="euler", name="gpi")

    # ---------------- striatum (D2 indirect, D1 direct)
    msn = """
    am = 0.32*(54+v)/(1-exp((-54-v)/4)) : 1
    bm = 0.28*(v+27)/(exp((27+v)/5)-1) : 1
    an = 0.032*(52+v)/(1-exp((-52-v)/5)) : 1
    ap = 3.209e-4*(30+v)/(1-exp((-30-v)/9)) : 1
    bp = -3.209e-4*(30+v)/(1-exp((30+v)/9)) : 1
    dv/dt = (-100*m**3*h*(v-50) - 80*n**4*(v+100) - 0.1*(v+67) - gm_eff*p*(v+100)
             - ggaba_eff*(v+80)*Sg - gcs*v*s_c)/ms : 1
    dm/dt = (am*(1-m) - bm*m)/ms : 1
    dh/dt = (0.128*exp((-50-v)/18)*(1-h) - 4/(1+exp((-27-v)/5))*h)/ms : 1
    dn/dt = (an*(1-n) - 0.5*exp((-57-v)/40)*n)/ms : 1
    dp/dt = (ap*(1-p) - bp*p)/ms : 1
    dS/dt = (2*(1+tanh(v/4))*(1-S) - S/13)/ms : 1
    ds_c/dt = (-s_c/5 + z_c)/ms : 1
    dz_c/dt = -z_c/5/ms : 1
    Sg : 1
    gcs : 1
    gm_eff : 1 (shared)
    ggaba_eff : 1 (shared)
    """
    d2 = b2.NeuronGroup(N, msn + track, events=dict(events_hh), method="euler", name="d2")
    d1 = b2.NeuronGroup(N, msn + track, events=dict(events_hh), method="euler", name="d1")

    # ---------------- cortex (Izhikevich RS / FSI)
    izh = """
    dv/dt = (0.04*v**2 + 5*v + 140 - u - Isyn)/ms : 1
    du/dt = a*(b*v - u)/ms : 1
    a : 1 (shared)
    b : 1 (shared)
    c : 1 (shared)
    d : 1 (shared)
    """
    rs = b2.NeuronGroup(N, izh + """
    Isyn = 0.2*(v+85)*s_f + 0.15*v*s_th : 1
    ds_f/dt = (-s_f/5 + z_f)/ms : 1
    dz_f/dt = -z_f/5/ms : 1
    ds_th/dt = (-s_th/5 + z_th)/ms : 1
    dz_th/dt = -z_th/5/ms : 1
    """ + track, threshold="vprev >= 30", reset="v = c; u = uprev + d",
                        events=dict(events_hh), method="euler", name="rs")
    fsi = b2.NeuronGroup(N, izh + """
    Isyn = 0.1*v*s_r : 1
    ds_r/dt = (-s_r/5 + z_r)/ms : 1
    dz_r/dt = -z_r/5/ms : 1
    """ + track, threshold="vprev >= 30", reset="v = c; u = uprev + d",
                         events=dict(events_hh), method="euler", name="fsi")
    groups = dict(th=th, stn=stn, gpe=gpe, gpi=gpi, d2=d2, d1=d1, rs=rs, fsi=fsi)
    for g in groups.values():
        g.run_regularly("vprev = v\n" + ("uprev = u" if g in (rs, fsi) else ""), when="end")

    # ---------------- parameters and initial state
    for g, key in ((th, "V0_th"), (stn, "V0_stn"), (gpe, "V0_gpe"), (gpi, "V0_gpi"), (d2, "V0_d2"), (d1, "V0_d1")):
        g.v = inst[key]
    th.H = "1/(1+exp((v+41)/4))"; th.R = "1/(1+exp((v+84)/4))"
    stn.Nk = "1/(1+exp(-(v+41)/14))"; stn.H = "1/(1+exp((v+45.5)/6.4))"; stn.M = "1/(1+exp(-(v+40)/8))"
    stn.A = "1/(1+exp(-(v+45)/14.7))"; stn.B = "1/(1+exp((v+90)/7.5))"; stn.C = "1/(1+exp(-(v+30.6)/5))"
    stn.D2 = "1/(1+exp((v-0.1)/0.02))"; stn.D1 = "1/(1+exp((v+60)/7.5))"; stn.P = "1/(1+exp(-(v+56)/6.7))"
    stn.Q = "1/(1+exp((v+85)/5.8))"; stn.Rr = "1/(1+exp(-(v-0.17)/0.08))"; stn.Ca = 0.005
    for g in (gpe, gpi):
        g.Nk = "1/(1+exp(-(v+50)/14))"; g.H = "1/(1+exp((v+58)/12))"; g.R = "1/(1+exp((v+70)/2))"; g.CA = 0.1
    for g in (d2, d1):
        g.m = "am/(am+bm)"; g.h = "0.128*exp((-50-v)/18)/(0.128*exp((-50-v)/18) + 4/(1+exp((-27-v)/5)))"
        g.n = "an/(an+0.5*exp((-57-v)/40))"; g.p = "ap/(ap+bp)"
        g.gm_eff = (2.6 - 1.1 * pd); g.ggaba_eff = 0.1 / (4 if g is d2 else 3)
    d2.gcs = 0.07; d1.gcs = (0.07 - 0.044 * pd) + inst["gcordrstr_jitter"]
    rs.a, rs.b, rs.c, rs.d = 0.02, 0.2, -65, 8; fsi.a, fsi.b, fsi.c, fsi.d = 0.1, 0.2, -65, 2
    rs.v = -65; rs.u = 0.2 * -65; fsi.v = -65; fsi.u = 0.2 * -65
    for g in groups.values():
        g.vprev = g.v
    rs.uprev = rs.u; fsi.uprev = fsi.u
    stn.gcorsna = inst["gcorsna"]; stn.gcorsnn = inst["gcorsnn"]
    stn.amp_ge = _biexp_amp(0.3, 7.7, 0.4); stn.amp_ca = _biexp_amp(0.43, 2.49, 0.5); stn.amp_cn = _biexp_amp(0.43, 90, 2)
    gpe.gsngea = inst["gsngea"]; gpe.gsngen = inst["gsngen"]; gpe.ggege_eff = 0.25 * (3 * pd + 1) * inst["ggege"]
    gpe.amp_sa = _biexp_amp(0.43, 2.5, 0.4); gpe.amp_sn = _biexp_amp(0.43, 67, 2)
    gpi.gsngi = inst["gsngi"]

    # ---------------- synapses
    syns = []
    j = np.arange(N)

    def connect(pre, post, on, event, delay, offsets=None, perms=None, model=""):
        if perms is not None:
            ii = np.concatenate([inst["perm"][m] for m in perms]); jj = np.tile(j, len(perms))
        elif offsets == "all":
            ii = np.repeat(j, N); jj = np.tile(j, N)
        else:
            ii = np.concatenate([(j + k) % N for k in offsets]); jj = np.tile(j, len(offsets))
        s = b2.Synapses(pre, post, model=model, on_pre=on, on_event=event, method="euler")
        s.connect(i=ii.astype(int), j=jj.astype(int))
        if delay:
            s.delay = delay * ms
        syns.append(s)

    C43, C30 = _alpha_C(0.43, 5), _alpha_C(0.3, 5)
    connect(gpi, th, f"z_gi_post += {C30}", "up10", 5.0, [0])
    connect(gpe, stn, "Age_post += 1; Bge_post += 1", "up10", 4.0, [0, 1])
    connect(rs, stn, "Aca_post += 1; Bca_post += 1; Acn_post += 1; Bcn_post += 1", "spike", 5.9, [0, 1])
    connect(stn, gpe, "Asa_post += 1; Bsa_post += 1; Asn_post += 1; Bsn_post += 1", "up10", 2.0, [0, -1])
    connect(gpe, gpe, f"z_gg_post += {C30}", "up10", 1.0, [1, -2])
    connect(d2, gpe, f"z_st_post += {C30}", "up10", 5.0, "all")
    connect(stn, gpi, f"z_sg_post += {C43}", "up10", 1.5, [0, -1])
    connect(gpe, gpi, f"z_ggi_post += {C30}", "up10", 3.0, [1, -2])
    connect(d1, gpi, f"z_d1_post += {C30}", "up10", 4.0, "all")
    connect(rs, d2, f"z_c_post += {C43}", "spike", 5.1, [0])
    connect(rs, d1, f"z_c_post += {C43}", "spike", 5.1, [0])
    connect(th, rs, f"z_th_post += {C43}", "up10", 5.0, [0])
    connect(fsi, rs, f"z_f_post += {C43}", "up10", 0.0, perms=range(4, 8))
    connect(rs, fsi, f"z_r_post += {C43}", "up10", 0.0, perms=range(8, 12))
    for pre, perms in ((d2, range(0, 4)), (d1, range(12, 15))):
        s = b2.Synapses(pre, pre, model="Sg_post = S_pre : 1 (summed)")
        s.connect(i=np.concatenate([inst["perm"][m] for m in perms]).astype(int), j=np.tile(j, len(perms)))
        syns.append(s)

    mons = {k: b2.EventMonitor(g, "rec") for k, g in groups.items()}
    net = b2.Network(*groups.values(), *syns, *mons.values())
    net.run(tmax_ms * ms)
    n_ms = int(round(tmax_ms))
    counts = {}
    for k, m in mons.items():
        t = np.asarray(m.t / ms)
        counts[k] = np.bincount(np.minimum((t // 1).astype(int), n_ms - 1), minlength=n_ms)
    return {"counts": counts, "target": b2.prefs.codegen.target}
