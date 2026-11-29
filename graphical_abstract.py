import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np
from style import plt, CAT, SEQ, INK, INK2
import process_annual as PA
TRUE = (0.025, 0.030, 0.25, 0.8)
fig, ax = plt.subplots(figsize=(50/25.4, 60/25.4))
Q, S = PA.curve('level', TRUE, 5.0); ax.plot(Q, 100*S/Q, color=SEQ[3], lw=1.6)
Q2, S2 = PA.curve('free', TRUE, None); ax.plot(Q2, 100*S2/Q2, color=CAT[1], lw=1.6)
ax.text(32, 36, 'check level\nheld', color=SEQ[3], fontsize=6.5)
ax.text(70, 19, 'free flow', color=CAT[1], fontsize=6.5)
ax.set_xlim(15, 140); ax.set_ylim(0, 60)
ax.set_xlabel('Inflow (m$^3$ s$^{-1}$)', fontsize=6.5); ax.set_ylabel('Seepage loss (% of inflow)', fontsize=6.5)
ax.tick_params(labelsize=6)
ax.set_title('Operation controls\ncanal seepage', fontsize=7, loc='center')
fig.tight_layout(pad=0.3); fig.savefig('fig/graphical_abstract.png', dpi=600); fig.savefig('fig/graphical_abstract.tif', dpi=600)
