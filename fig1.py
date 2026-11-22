import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, canal as C
from style import *
A = dict(np.load('data/twin_A.npz')); B = dict(np.load('data/twin_B.npz'))
fig = plt.figure(figsize=(7.2, 7.0)); gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1], hspace=0.75, wspace=0.28)
ax = fig.add_subplot(gs[0, :])
x = A['x'] / 1000; z = -C.J * A['x']; eta = z + A['H'][0]
ax.fill_between(x, z - 0.6, z, color='#d8d2c4', lw=0); ax.plot(x, z, color=INK2, lw=1, label='Bed')
ax.plot(x, eta, color=CAT[0], lw=1.8, label='Water surface, t = 0 (110 m³/s)')
for i, gx in enumerate(A['gauges'] / 1000):
    ax.plot(gx, np.interp(gx, x, eta) + 0.5, 'v', color=INK, ms=6); ax.text(gx, np.interp(gx, x, eta) + 1.0, f'G{i+1}', ha='center', fontsize=7)
names = {'Toyintiruvchi': 'Toyintiruvchi', 'UR-10': 'UR-10', 'UR-1': 'UR-1', 'UR-2': 'UR-2'}
for k, xk in C.OUTLETS.items():
    xe = xk / 1000; ax.annotate('', xy=(xe, -3.6), xytext=(xe, np.interp(xe, x, z)), arrowprops=dict(arrowstyle='->', color=CAT[1], lw=1))
    off = {'Toyintiruvchi': (0.8, -3.3, 'left'), 'UR-10': (-0.6, -3.95, 'right'), 'UR-1': (0, -4.2, 'center'), 'UR-2': (0.6, -3.95, 'left')}[k]
    ax.text(xe + off[0], off[1], names[k], fontsize=6.5, color=INK, ha=off[2])
ax.axvspan(22, 64, ymin=0.0, ymax=0.08, color=CAT[1], alpha=0.25, lw=0); ax.text(43, -3.3, 'small pumps (PK 220–640)', fontsize=6.5, ha='center', color=INK2)
ax.plot([79.335, 79.335], [z[-1], eta[-1] + 0.3], color=INK, lw=3); ax.text(78.3, -1.3, 'Check gate\nPK 793+35', fontsize=6.5, ha='right')
ax.axvline(40, color=INK2, lw=0.8, ls='--'); ax.text(20, 6.4, 'roughness zone 1 (n₁)', ha='center', fontsize=7, color=INK2); ax.text(60, 6.4, 'roughness zone 2 (n₂)', ha='center', fontsize=7, color=INK2)
ax.set_xlim(-1, 81); ax.set_ylim(-4.3, 7.2); ax.set_xlabel('Distance from head regulator (km)'); ax.set_ylabel('Elevation (m, local datum)')
ax.legend(loc='upper right', ncol=2, bbox_to_anchor=(0.97, 0.62)); ax.set_title('(a) Pool 1 of the Mirishkor main canal: geometry, gauges and outlets')
def flows(ax, D, title):
    t = D['ts'] / 3600
    lat = sum(D['out_true_' + k] for k in C.OUTLETS) + D['pumps_true']
    ax.plot(t, D['Q0_true'], color=CAT[0], label='Head discharge Q₀'); ax.plot(t, D['QL_true'], color=CAT[1], label='Check-gate discharge Q_L')
    ax.plot(t, lat, color=CAT[2], label='Total withdrawals'); ax.plot(t, D['seep_true'], color=CAT[3], label='Seepage (true)')
    ax.set_xlim(0, 72); ax.set_xticks(range(0, 73, 12)); ax.set_ylabel('Discharge (m³/s)'); ax.set_xlabel('Time (h)'); ax.set_title(title)
def levels(ax, D, title):
    t = D['ts'] / 3600; hg = np.array([np.interp(D['gauges'], D['x'], h) for h in D['H']])
    for i in range(5): ax.plot(t, hg[:, i], color=SEQ[i], lw=1.4, label=f'G{i+1}')
    ax.set_xlim(0, 72); ax.set_xticks(range(0, 73, 12)); ax.set_ylabel('Depth (m)'); ax.set_xlabel('Time (h)'); ax.set_title(title)
a1 = fig.add_subplot(gs[1, 0]); flows(a1, A, '(b) Scenario A (identification): discharges')
a2 = fig.add_subplot(gs[1, 1]); flows(a2, B, '(c) Scenario B (validation): discharges')
a1.legend(loc='upper center', bbox_to_anchor=(1.1, -0.28), ncol=4)
a3 = fig.add_subplot(gs[2, 0]); levels(a3, A, '(d) Scenario A: depth at gauges G1–G5')
a4 = fig.add_subplot(gs[2, 1]); levels(a4, B, '(e) Scenario B: depth at gauges G1–G5')
a3.legend(loc='upper center', bbox_to_anchor=(1.1, -0.28), ncol=5)
a1.set_ylim(0, 140); a2.set_ylim(0, 140)
plt.savefig('fig/fig1_study_scenarios.png'); print('ok')
