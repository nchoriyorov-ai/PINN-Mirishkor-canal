"""Figures added in the revision: hydraulic control of seepage (Fig. 6) and seepage under the
recorded 2017-2022 operation (Fig. 7)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, calendar
from style import plt, CAT, SEQ, INK, INK2, GRID
import process_annual as PA

F = 'fig/'
P = PA.P; TRUE = (0.025, 0.030, 0.25, 0.8)
AN = pickle.load(open('data/annual.pkl', 'rb'))
GREY = '#8c8a85'


def fig6():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    lv = [(4.5, SEQ[0]), (5.0, SEQ[2]), (5.5, SEQ[4])]
    kq, ks = AN['kost_curve']
    for hs, c in lv:
        Q, S = PA.curve('level', TRUE, hs)
        ax[0].plot(Q, S, color=c, label='check level %.1f m' % hs)
        ax[1].loglog(Q, 100 * S / Q, color=c)
    Q, S = PA.curve('free', TRUE, None)
    ax[0].plot(Q, S, color=CAT[1], label='no check (free flow)')
    ax[1].loglog(Q, 100 * S / Q, color=CAT[1])
    sel = kq > 0
    ax[0].plot(kq[sel], ks[sel], color=GREY, ls='--', label='Kostyakov formula')
    ax[1].loglog(kq[sel], 100 * ks[sel] / kq[sel], color=GREY, ls='--')
    for a in ax[:2]:
        a.axvspan(70, 130, color=GRID, alpha=0.6, lw=0)
    ax[0].text(100, 1.0, 'range of\nscenario A', ha='center', fontsize=6.5, color=INK2)
    ax[0].set_xlabel('Head discharge $Q_0$ (m$^3$ s$^{-1}$)'); ax[0].set_ylabel('Seepage from pool 1 (m$^3$ s$^{-1}$)')
    ax[0].set_ylim(0, 26); ax[0].set_xlim(0, 145); ax[0].legend(loc='upper left', fontsize=6.5)
    ax[0].set_title('(a) Seepage rate')
    ax[1].set_xlabel('Head discharge $Q_0$ (m$^3$ s$^{-1}$)'); ax[1].set_ylabel('Seepage / head discharge (%)')
    ax[1].set_xlim(10, 145); ax[1].set_ylim(5, 80)
    ax[1].set_yticks([5, 10, 20, 40, 80]); ax[1].set_yticklabels(['5', '10', '20', '40', '80'])
    ax[1].set_xticks([10, 20, 50, 100]); ax[1].set_xticklabels(['10', '20', '50', '100'])
    from matplotlib.ticker import NullFormatter
    ax[1].yaxis.set_minor_formatter(NullFormatter()); ax[1].xaxis.set_minor_formatter(NullFormatter())
    ax[1].set_title('(b) Loss fraction')
    for r in P['grid']:
        if r[2] == TRUE and r[1] in (40.0, 110.0) and r[3] in (5.0, None):
            c = SEQ[2] if r[0] == 'level' else CAT[1]
            ls = '-' if r[1] == 110.0 else ':'
            ax[2].plot(r[11] / 1000, r[9] * 1000, color=c, ls=ls,
                       label='%s, $Q_0$ = %d' % ('check 5.0 m' if r[0] == 'level' else 'free flow', r[1]))
    ax[2].set_xlabel('Distance from head regulator (km)'); ax[2].set_ylabel('Seepage (m$^3$ s$^{-1}$ km$^{-1}$)')
    ax[2].set_ylim(0, 0.17); ax[2].legend(loc='lower left', fontsize=6.2); ax[2].set_title('(c) Seepage along the pool')
    fig.tight_layout(); fig.savefig(F + 'fig6_control.png', dpi=600); fig.savefig(F + 'fig6_control.tif', dpi=600)
    plt.close(fig)


def fig7():
    C = AN['cases']
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.45, wspace=0.62)
    a0 = fig.add_subplot(gs[0, :])
    r = C['level 5.0']; n = len(r); t = np.arange(n)
    a0.bar(t, r[:, 2], color=GREY, width=0.8, label='head discharge (monthly mean)')
    for nm, c, lab in (('level 5.0', SEQ[3], 'seepage, check held at 5.0 m'),
                       ('pulsed 70, level 5.0', CAT[2], 'seepage, pulsed delivery at 70 m$^3$ s$^{-1}$'),
                       ('free flow', CAT[1], 'seepage, no check (free flow)')):
        rr = C[nm]; sec = np.array([calendar.monthrange(int(y), int(m))[1] * 86400 for y, m in rr[:, :2]])
        a0.plot(t, rr[:, 4] * 1e6 / sec, color=c, lw=1.4, marker='o', ms=2.2, label=lab)
    a0.set_xticks(np.arange(0, n, 12) + 5.5); a0.set_xticklabels([str(y) for y in range(2017, 2023)])
    for k in range(12, n, 12): a0.axvline(k - 0.5, color=GRID, lw=0.8)
    a0.set_ylabel('m$^3$ s$^{-1}$'); a0.set_xlim(-0.8, n - 0.2); a0.grid(axis='x', visible=False)
    a0.legend(ncol=2, loc='upper right', fontsize=6.5, bbox_to_anchor=(1.0, 1.18))
    a0.set_title('(a) Recorded monthly intake of the canal and simulated seepage from pool 1', pad=18)
    a1 = fig.add_subplot(gs[1, 0])
    yrs = np.arange(2017, 2023); cases = [('level 5.5', SEQ[4]), ('level 5.0', SEQ[2]), ('level 4.5', SEQ[0]),
                                          ('pulsed 70, level 5.0', CAT[2]), ('free flow', CAT[1])]
    w = 0.16
    for i, (nm, c) in enumerate(cases):
        rr = C[nm]; frac = [100 * rr[rr[:, 0] == y, 4].sum() / rr[rr[:, 0] == y, 3].sum() for y in yrs]
        lab = {'level 5.5': 'check 5.5 m', 'level 5.0': 'check 5.0 m', 'level 4.5': 'check 4.5 m',
               'pulsed 70, level 5.0': 'pulsed', 'free flow': 'free flow'}[nm]
        a1.bar(yrs + (i - 2) * w, frac, width=w, color=c, label=lab)
    tot = [AN['monthly_input'][y] for y in yrs]
    a1b = [sum(v) for v in tot]
    a1.set_xticks(yrs); a1.set_xticklabels(['%d\n%d' % (y, round(v)) for y, v in zip(yrs, a1b)], fontsize=6.3)
    a1.set_xlabel('Year / annual intake (Mm$^3$)', fontsize=7)
    a1.set_ylim(0, 37); a1.set_ylabel('Annual seepage / annual intake (%)'); a1.grid(axis='x', visible=False)
    a1.legend(ncol=3, fontsize=5.8, loc='upper left', bbox_to_anchor=(0, 0.95), handlelength=1.0, columnspacing=0.8); a1.set_title('(b) Annual loss fraction of pool 1')
    a2 = fig.add_subplot(gs[1, 1])
    labs = ['beta=0.0', 'beta=0.4', 'beta=1.2', 'PINN seed 0', 'PINN seed 1', 'PINN seed 2', 'PINN 3 gauges',
            'PINN exact withdrawals', 'PINN noise 3 cm', 'Differential evolution']
    names = ['$\\beta$ = 0 (equal fit)', '$\\beta$ = 0.4 (equal fit)', '$\\beta$ = 1.2 (equal fit)', 'PINN, seed 0', 'PINN, seed 1',
             'PINN, seed 2', 'PINN, 3 gauges', 'PINN, exact withdrawals', 'PINN, noise 3 cm', 'Differential evolution']
    base = {m: AN['prop'][('beta=0.8', m)] for m in ('level', 'free')}
    y = np.arange(len(labs))[::-1]
    for mode, c, mk in (('level', SEQ[2], 'o'), ('free', CAT[1], 's')):
        v = [100 * (AN['prop'][(l, mode)] / base[mode] - 1) for l in labs]
        a2.scatter(np.clip(v, -50, 60), y, color=c, marker=mk, s=14, zorder=3,
                   label='check held at 5.0 m' if mode == 'level' else 'free flow')
        for vi, yi in zip(v, y):
            if vi > 60: a2.annotate('%+.0f%% →' % vi, (60, yi), xytext=(-2, 4), textcoords='offset points', fontsize=6, color=c, ha='right')
    a2.axvline(0, color=INK2, lw=0.8); a2.set_yticks(y); a2.set_yticklabels(names, fontsize=6.3)
    a2.set_xlim(-50, 62); a2.set_xlabel('Error in mean annual seepage 2017–2022 (%)')
    a2.legend(fontsize=5.8, loc='upper left', handletextpad=0.1, borderaxespad=0.2); a2.set_title('(c) Equifinal and identified seepage laws')
    fig.savefig(F + 'fig7_operation.png', dpi=600); fig.savefig(F + 'fig7_operation.tif', dpi=600); plt.close(fig)


if __name__ == '__main__':
    fig6(); fig7()
