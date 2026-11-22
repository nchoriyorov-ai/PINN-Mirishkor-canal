import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7})
fig,ax=plt.subplots(figsize=(12.5,6.0),dpi=220); ax.set_xlim(0,123.5); ax.set_ylim(0,56); ax.axis('off')
def box(x,y,w,h,t,fc='#eef3f9',ec='#2b4a74',fs=6.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',fc=fc,ec=ec,lw=1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(pts,c='#333'):
    for (x1,y1),(x2,y2) in zip(pts[:-2],pts[1:-1]): ax.plot([x1,x2],[y1,y2],color=c,lw=1)
    (x1,y1),(x2,y2)=pts[-2],pts[-1]
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1,color=c))
box(1,40,9,6,'x  (0–79.3 km)'); box(1,30,9,6,'t  (0–72 h)'); box(12.5,34,9,8,'Scaling\nto [−1, 1]')
arr([(10,43),(12.5,39.5)]); arr([(10,33),(12.5,36.5)])
xs=[27,34,41,48]
for x0 in xs:
    for j in range(6): ax.add_patch(plt.Circle((x0,29+j*3.2),1.0,fc='#d9e6f5',ec='#2b4a74',lw=0.8))
    ax.text(x0,25,'50 tanh',ha='center',fontsize=6.5)
for a,b in zip(xs[:-1],xs[1:]):
    for i in range(6):
        for j in range(6): ax.plot([a+1,b-1],[29+i*3.2,29+j*3.2],color='#9fb3cc',lw=0.25)
arr([(22,38),(26,38)])
ax.text(37.5,48.5,'Fully connected network N(x,t; θ): 4 hidden layers × 50 neurons, 7 906 trainable weights',ha='center',fontsize=7.5,fontweight='bold')
box(53,40,8,6,'ĥ'); box(53,30,8,6,'N̂')
for j in range(6):
    ax.plot([49,53],[29+j*3.2,43],color='#9fb3cc',lw=0.3); ax.plot([49,53],[29+j*3.2,33],color='#9fb3cc',lw=0.3)
box(64,37,24,11,'Output layer with hard constraints\nh = 4.8 + 0.6 ĥ\nQ = 90 + 40 N̂ − Σₖ Qₖ(t) Sₖ(x)\n(measured outlet withdrawals built in)',fc='#f6f1e4',ec='#8a6d1f')
arr([(61,43),(64,43)]); arr([(61,33),(64,39)])
box(64,21,24,9,'Forward-mode tangents (exact)\n∂h/∂x, ∂h/∂t, ∂Q/∂x, ∂Q/∂t\npropagated layer by layer',fc='#f6f1e4',ec='#8a6d1f')
arr([(76,37),(76,30)])
box(93,19,28,16,'Saint-Venant residuals at 4 000 collocation\npoints (resampled every 500 iterations)\nr_c = T hₜ + Nₓ + q_p + q_f(h; k_f, β)\nr_m = Qₜ + (Q²/A)ₓ + gA(hₓ − S₀)\n        + gA n(x)² Q|Q| /(A²R⁴ᐟ³)\nn(x) = n₁(1 − w(x)) + n₂ w(x)',fc='#e8f4ea',ec='#2e6b3a')
arr([(88,25.5),(93,26)])
box(93,2,28,12,'Data misfit (10-min records, 72 h)\n5 water-level gauges, σ = 1 cm\nQ₀(t) at the head regulator\nQ_L(t) at the check gate PK 793+35',fc='#e8f4ea',ec='#2e6b3a')
arr([(88.4,46),(122.6,46),(122.6,8),(121.5,8)])
box(46,2,40,11,'Loss  L = w_d (L_h + L_Q) + w_f (‖r_c‖² + ‖r_m‖²)\nreverse-mode automatic differentiation → ∇L\nw.r.t. θ and the physical parameters (n₁, n₂, k_f, β)',fc='#fbe9e7',ec='#9c2f20')
arr([(107,19),(107,16.5),(84,16.5),(84,13.4)]); arr([(93,5),(86.4,5)])
box(1,2,40,11,'Optimiser: Adam, 10 000 iterations\n(lr 10⁻³ network, 5·10⁻³ physical parameters)\nthen L-BFGS-B, 1 500 iterations\ntrainable: θ, log n₁, log n₂, log k_f, β',fc='#fbe9e7',ec='#9c2f20')
arr([(46,7.5),(41.4,7.5)])
ax.annotate('',xy=(36,26.5),xytext=(21,13.4),arrowprops=dict(arrowstyle='->',lw=1,color='#9c2f20',connectionstyle='arc3,rad=-0.3'))
ax.text(20,19,'update',fontsize=7,color='#9c2f20')
plt.savefig('fig/fig3_pinn_architecture.png',bbox_inches='tight'); print('ok')
