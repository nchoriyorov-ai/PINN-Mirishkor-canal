import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, os, canal as C
from style import *
D = 'data/'; F = 'fig/'
TRUE = dict(n1=0.025, n2=0.030, k=0.25, beta=0.8)
def load(n): return pickle.load(open(D + f'run_{n}.pkl', 'rb'))
def fig4():
    runs = [r for r in ['main', 'seed1', 'seed2'] if os.path.exists(D + f'run_{r}.pkl')]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4)); axs = axs.ravel()
    labels = {'main': 'seed 0', 'seed1': 'seed 1', 'seed2': 'seed 2'}
    for j, r in enumerate(runs):
        h = np.array(load(r)['hist']); it = h[:, 0]
        c = CAT[j]
        axs[0].semilogy(it, h[:, 1], color=c, lw=1.2, label=labels[r])
        for a, col, key in zip(axs[1:5], [2, 3, 4, 5], ['n1', 'n2', 'k', 'beta']):
            a.plot(it, h[:, col], color=c, lw=1.2)
    axs[0].set_title('(a) Total loss'); axs[0].set_xlabel('Iteration'); axs[0].legend(loc='upper right')
    for a, key, t, unit in zip(axs[1:5], ['n1', 'n2', 'k', 'beta'], ['(b) n₁ (zone 1)', '(c) n₂ (zone 2)', '(d) k_f (m/day)', '(e) β'], ['', '', '', '']):
        a.axhline(TRUE[key], color=INK, lw=1, ls='--'); a.set_title(t); a.set_xlabel('Iteration')
        a.axvline(10000, color=INK2, lw=0.6, ls=':')
    axs[1].text(10300, 0.0226, 'L-BFGS', fontsize=6.5, color=INK2)
    axs[1].set_ylim(0.0222, 0.0262); axs[2].set_ylim(0.0222, 0.0312); axs[3].set_ylim(0.15, 0.55); axs[4].set_ylim(-0.6, 1.4)
    axs[1].text(500, 0.02515, 'true', fontsize=6.5, va='bottom')
    axs[5].axis('off')
    axs[5].text(0, 0.5, 'Dashed line: true value of\nthe twin experiment.\nInitial guesses: n₁ = n₂ = 0.0225,\nk_f = 0.5 m/day, β = 0.\nDotted line: switch from\nAdam to L-BFGS-B.', fontsize=7, va='center', color=INK2)
    fig.tight_layout(); fig.savefig(F + 'fig4_training.png'); plt.close(fig)
def fig5():
    from eval_run import evaluate
    e = evaluate('main'); d = dict(np.load(D + 'twin_A.npz'))
    x = d['x'] / 1000; t = d['ts'] / 3600; err = (e['hp'] - d['H']) * 100
    fig = plt.figure(figsize=(7.2, 6.0)); gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.3)
    a = fig.add_subplot(gs[0, :])
    v = 1.5
    im = a.pcolormesh(x, t, err, cmap='RdBu_r', vmin=-v, vmax=v, shading='auto'); a.grid(False)
    for gx in d['gauges'] / 1000: a.axvline(gx, color=INK, lw=0.6, ls='--')
    cb = fig.colorbar(im, ax=a, pad=0.01); cb.set_label('PINN − reference depth (cm)')
    a.set_xlabel('Distance (km)'); a.set_ylabel('Time (h)'); a.set_title(f"(a) Reconstruction error of h(x,t); RMSE = {e['rmse_h']*100:.2f} cm, NSE = {e['nse_h']:.4f} (dashed: gauges)")
    b = fig.add_subplot(gs[1, 0])
    for j, xs in enumerate([30.0, 70.0]):
        i = np.argmin(np.abs(d['x'] / 1000 - xs))
        b.plot(t, d['H'][:, i], color=SEQ[1 + 2 * j], lw=2.2, label=f'Reference, x = {xs:.0f} km')
        b.plot(t, e['hp'][:, i], color=CAT[1], lw=1.0, ls='--', label='PINN' if j == 0 else None)
    b.set_xlim(0, 72); b.set_xticks(range(0, 73, 12)); b.set_xlabel('Time (h)'); b.set_ylabel('Depth (m)'); b.set_title('(b) Depth at two ungauged sections'); b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=6.5)
    c = fig.add_subplot(gs[1, 1])
    for j, tt in enumerate([5.0, 30.0, 60.0]):
        k = np.argmin(np.abs(t - tt))
        c.plot(x, d['Q'][k], color=SEQ[j * 2], lw=2.2, label=f'Reference, t = {tt:.0f} h')
        c.plot(x, e['Qp'][k], color=CAT[1], lw=1.0, ls='--', label='PINN' if j == 0 else None)
    c.set_xlabel('Distance (km)'); c.set_ylabel('Discharge (m³/s)'); c.set_title('(c) Discharge profiles (no discharge gauges inside)'); c.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=6.5)
    fig.savefig(F + 'fig5_reconstruction.png'); plt.close(fig)
    return e
def fig6():
    from eval_run import evaluate
    e = evaluate('main'); d = dict(np.load(D + 'twin_A.npz')); t = d['ts'] / 3600
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a.plot(t, e['seep_true'], color=INK, lw=2.2, label='True (reference model)')
    a.plot(t, e['seep_id'], color=CAT[0], lw=1.4, ls='--', label='PINN-identified law')
    Q0 = d['Q0_true']; kost = 1.9 / Q0 ** 0.4 / 100 * Q0 * C.L / 1000
    a.plot(t, kost, color=CAT[1], lw=1.2, label='Kostyakov (medium soil)')
    a.set_xlim(0, 72); a.set_xticks(range(0, 73, 12)); a.set_xlabel('Time (h)'); a.set_ylabel('Seepage from pool 1 (m³/s)'); a.set_title('(a) Pool seepage, scenario A'); a.legend(fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 0.02))
    a.set_ylim(0, 32)
    h = np.linspace(3.8, 5.6, 100); b0, m0 = 22.8, 3.6
    qt = C.seepage(h, b0, m0, 0.25 / 86400, 0.8) * 1000; qi = C.seepage(h, b0, m0, e['p']['k'] / 86400, e['p']['beta']) * 1000
    b.axvspan(4.12, 5.27, color=GRID, alpha=0.7, lw=0); b.text(4.17, qt.max() * 1.02, 'depth range\nseen in data', fontsize=6.5, color=INK2, va='top')
    b.plot(h, qt, color=INK, lw=2.2, label='True: k_f = 0.25, β = 0.8')
    b.plot(h, qi, color=CAT[0], lw=1.4, ls='--', label=f"PINN: k_f = {e['p']['k']:.3f}, β = {e['p']['beta']:.2f}")
    b.set_xlabel('Depth h (m)'); b.set_ylabel('q_f per km (m³/s·km⁻¹)'); b.set_title('(b) Seepage law at a mean cross-section'); b.legend(fontsize=6.5, loc='lower right')
    fig.tight_layout(); fig.savefig(F + 'fig6_seepage.png'); plt.close(fig)
def fig7():
    I = pickle.load(open(D + 'identifiability.pkl', 'rb')); d = dict(np.load(D + 'twin_A.npz'))
    Jh = I['Jh'].reshape(len(d['ts']), 5, 4); t = d['ts'] / 3600
    th0 = np.array([0.025, 0.030, 0.25, 1.0])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]), constrained_layout=True)
    names = ['n₁ +10 %', 'n₂ +10 %', 'k_f +10 %', 'β +0.1']
    for gi, ax, title in [(1, a, '(a) Sensitivity of depth at G2 (20 km)'), (4, b, '(b) Sensitivity of depth at G5 (gate)')]:
        for j in range(4):
            ax.plot(t, Jh[:, gi, j] * th0[j] * 0.1 * 100, color=CAT[j], lw=1.3, label=names[j])
        ax.axhline(0, color=INK2, lw=0.6); ax.set_xlim(0, 72); ax.set_xticks(range(0, 73, 24)); ax.set_xlabel('Time (h)'); ax.set_ylabel('Δh (cm)'); ax.set_title(title, fontsize=7.5)
    fig.legend(*a.get_legend_handles_labels(), loc='outside lower center', ncol=4)
    corr = I['h+Q']['corr']; lab = ['n₁', 'n₂', 'k_f', 'β']
    im = c.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1); c.grid(False)
    for i in range(4):
        for j in range(4): c.text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center', fontsize=6.5, color='white' if abs(corr[i, j]) > 0.6 else INK)
    c.set_xticks(range(4)); c.set_xticklabels(lab); c.set_yticks(range(4)); c.set_yticklabels(lab); c.set_title('(c) Parameter correlation (CRLB)', fontsize=7.5)
    fig.savefig(F + 'fig7_identifiability.png'); plt.close(fig)

def fig8():
    v1 = pickle.load(open(D + 'validB_main_noseep.pkl', 'rb')); v2 = pickle.load(open(D + 'validB_more.pkl', 'rb'))
    v3 = pickle.load(open(D + 'validB_seed1_seed2.pkl', 'rb'))
    B = dict(np.load(D + 'twin_B.npz'))
    fig = plt.figure(figsize=(7.2, 5.4)); gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.32)
    series = [('PINN (this study)', v1['PINN-main'], CAT[0], '-'), ('Differential evolution', v2['DE'], CAT[1], '-'),
              ('PINN without seepage', v1['PINN-noseep'], CAT[3], '-'), ('Design n, no seepage', v1['design n, no seepage'], CAT[4], '-')]
    for gi, pos, title in [(0, gs[0, 0], '(a) Scenario B, depth at G1 (PK 0)'), (4, gs[0, 1], '(b) Scenario B, depth at G5 (PK 793)')]:
        a = fig.add_subplot(pos); t = v1['PINN-main']['ts'] / 3600
        a.plot(t, v1['PINN-main']['hgt'][:, gi], color=INK, lw=2.6, label='Truth')
        for name, v, c, ls in series: a.plot(t, v['hg'][:, gi], color=c, lw=1.2, ls=ls, label=name)
        a.set_xlim(0, 72); a.set_xticks(range(0, 73, 12)); a.set_xlabel('Time (h)'); a.set_ylabel('Depth (m)'); a.set_title(title)
        if gi == 0: fig.legend(*a.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.515), ncol=5, fontsize=6.5)
    a = fig.add_subplot(gs[1, :])
    rows = [('PINN, 3 gauges', v2['PINN-g3']), ('PINN, seed 2', v3['PINN-seed2']), ('PINN, seed 0', v1['PINN-main']), ('PINN, seed 1', v3['PINN-seed1']),
            ('Differential evolution', v2['DE']), ('Design n, no seepage', v1['design n, no seepage']), ('PINN without seepage', v1['PINN-noseep']),
            ('Design n, Kostyakov seepage', v1['design n, Kostyakov k'])]
    vals = [r[1]['rmse'] * 100 for r in rows]; names = [r[0] for r in rows]
    y = np.arange(len(rows))[::-1]
    cols = [CAT[0] if n.startswith('PINN,') else '#a9a8a2' for n in names]
    a.scatter(vals, y, color=cols, s=36, zorder=3); a.set_xscale('log')
    for yi, vv in zip(y, vals): a.text(vv * 1.15, yi, f'{vv:.2f} cm', va='center', fontsize=7, color=INK)
    a.set_yticks(y); a.set_yticklabels(names); a.set_xlabel('RMSE of predicted depth over the whole pool, scenario B (cm, log scale)')
    a.set_xlim(0.3, 120); a.grid(axis='y', visible=True)
    a.set_title('(c) Prediction error on the independent scenario B')
    fig.savefig(F + 'fig8_validation.png'); plt.close(fig)

def fig9():
    T2 = pickle.load(open(D + 'table2.pkl', 'rb')); de = pickle.load(open(D + 'de_A.pkl', 'rb'))['x']
    cfg = [('PINN, seed 0', 'main'), ('PINN, seed 1', 'seed1'), ('PINN, seed 2', 'seed2'), ('PINN, 3 gauges', 'g3'),
           ('PINN, exact withdrawals', 'exactF'), ('PINN, noise 3 cm / 5 %', 'noisy')]
    rows = [(lab, T2[k]['n1'], T2[k]['n2'], T2[k]['k'], T2[k]['beta']) for lab, k in cfg] + [('Differential evolution', *de)]
    y = np.arange(len(rows))[::-1]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True, constrained_layout=True)
    e1 = [(r[1] / 0.025 - 1) * 100 for r in rows]; e2 = [(r[2] / 0.030 - 1) * 100 for r in rows]
    axs[0].scatter(e1, y + 0.12, color=CAT[0], s=22, label='n₁', zorder=3); axs[0].scatter(e2, y - 0.12, color=CAT[1], s=22, label='n₂', zorder=3)
    axs[0].axvline(0, color=INK, lw=0.8); axs[0].set_xlabel('Relative error (%)'); axs[0].set_title('(a) Roughness'); axs[0].legend(loc='upper left', ncol=2)
    axs[0].set_xlim(-0.6, 0.6)
    ek = [(r[3] / 0.25 - 1) * 100 for r in rows]
    axs[1].scatter(ek, y, color=CAT[2], s=22, zorder=3); axs[1].axvline(0, color=INK, lw=0.8); axs[1].set_xlabel('Relative error (%)'); axs[1].set_title('(b) Seepage coefficient k_f'); axs[1].set_xlim(-14, 2)
    axs[2].scatter([r[4] for r in rows], y, color=CAT[3], s=22, zorder=3); axs[2].axvline(0.8, color=INK, lw=0.8)
    axs[2].axvspan(0.8 - 0.067, 0.8 + 0.067, color=GRID, lw=0); axs[2].text(0.86, len(rows) - 0.6, 'true ± CRLB', fontsize=6.5, color=INK2)
    axs[2].set_xlabel('β (–)'); axs[2].set_title('(c) Pressure exponent β'); axs[2].set_xlim(-1.1, 1.2)
    axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in rows])
    for a in axs: a.grid(axis='y', visible=True)
    fig.savefig(F + 'fig9_robustness.png'); plt.close(fig)

if __name__ == '__main__':
    import sys
    for f in sys.argv[1:]: globals()[f]()
