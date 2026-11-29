"""Figure 6 of the revision: the designed drawdown test makes the depth exponent observable."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle
from style import plt, CAT, SEQ, INK, INK2, GRID
D = 'data/'
F = 'fig/'
C3 = pickle.load(open(D + 'design_C_2.5_30.pkl', 'rb'))
C1 = pickle.load(open(D + 'design_C_1.0_90.pkl', 'rb'))
C2 = pickle.load(open(D + 'design_C_2.0_40.pkl', 'rb'))
tw = dict(np.load(D + 'twin_C.npz'))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.15, 0.9, 1.15]))
t = tw['ts'] / 3600
for i, c in zip(range(5), [SEQ[0], SEQ[1], SEQ[2], SEQ[3], SEQ[4]]):
    ax[0].plot(t, tw['H'][:, np.argmin(abs(tw['x'] - tw['gauges'][i]))], color=c, lw=1.3, label='G%d' % (i + 1))
ax[0].set_xlabel('Time (h)'); ax[0].set_ylabel('Depth (m)'); ax[0].set_ylim(1.5, 5.2); ax[0].set_xlim(0, 60)
ax[0].text(59, 1.68, 'Head discharge 90 → 30 → 90 m$^3$ s$^{-1}$\ncheck level lowered by 2.5 m', fontsize=5.6, ha='right', color=INK2)
ax[0].legend(ncol=5, fontsize=5.5, loc='upper center', columnspacing=0.5, handlelength=0.9, bbox_to_anchor=(0.5, 1.02))
ax[0].set_title('(a) Drawdown test C3')
labs = ['A', 'C1', 'C2', 'C3', 'A+C3']
sd = [C3['A']['sd'][3], C1['C']['sd'][3], C2['C']['sd'][3], C3['C']['sd'][3], C3['A+C']['sd'][3]]
rho = [C3['A']['corr'][2, 3], C1['C']['corr'][2, 3], C2['C']['corr'][2, 3], C3['C']['corr'][2, 3], C3['A+C']['corr'][2, 3]]
cols = [CAT[1], GRID, SEQ[1], SEQ[3], SEQ[4]]
b = ax[1].bar(range(5), sd, color=[CAT[1], '#b9b7b1', SEQ[1], SEQ[3], SEQ[4]], width=0.65)
for i, (s, r) in enumerate(zip(sd, rho)):
    ax[1].text(i, s + 0.002, '%.3f\n$\\rho$ %.2f' % (s, r), ha='center', fontsize=5.3, color=INK)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(labs); ax[1].set_ylim(0, 0.1); ax[1].grid(axis='x', visible=False)
ax[1].set_ylabel('Cramér–Rao SD of $\\beta$'); ax[1].set_title('(b) Information on $\\beta$')
# PINN trajectories
for nm, c, ls, lab in (('main', CAT[1], '-', 'routine records (A), 3 seeds'), ('seed1', CAT[1], '-', None), ('seed2', CAT[1], '-', None),
                       ('C_s0', SEQ[3], '-', 'drawdown test (C3), 2 seeds'), ('C_s1', SEQ[3], '-', None)):
    h = pickle.load(open(D + 'run_%s.pkl' % nm, 'rb'))['hist']
    it = [x[0] for x in h]; be = [x[5] for x in h]
    ax[2].plot([0] + it, [0.0] + be, color=c, lw=1.2, ls=ls, label=lab, alpha=0.9)
sdC = C3['C']['sd'][3]
ax[2].axhspan(0.8 - sdC, 0.8 + sdC, color=SEQ[0], alpha=0.35, lw=0)
ax[2].axhline(0.8, color=INK, ls='--', lw=0.9); ax[2].text(11800, 0.82, 'true', fontsize=6.5, ha='right', color=INK)
ax[2].axvline(10000, color=INK2, ls=':', lw=0.8)
ax[2].set_xlabel('Training iteration'); ax[2].set_ylabel('Identified $\\beta$'); ax[2].set_ylim(-0.05, 1.45); ax[2].set_xlim(0, 11800)
ax[2].legend(fontsize=6, loc='upper right'); ax[2].set_title('(c) PINN estimate of $\\beta$')
fig.tight_layout(); fig.savefig(F + 'fig6_designtest.png', dpi=600); fig.savefig(F + 'fig6_designtest.tif', dpi=600)
