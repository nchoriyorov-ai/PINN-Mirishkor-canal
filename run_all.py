"""Bitta buyruq bilan ishga tushirish / One-command runner.

    python run_all.py demo      # ~5-10 daqiqa: ma'lumot, bitta PINN, tekshirish, rasmlar
    python run_all.py full      # ~3-5 soat: maqoladagi barcha hisoblar
    python run_all.py demo --iters 1000   # yanada tezroq sinov

Natijalar: data/ (hisob fayllari) va fig/ (rasmlar) papkalarida.
"""
import os, sys, subprocess, time, pickle
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs('data', exist_ok=True); os.makedirs('fig', exist_ok=True)
PY = sys.executable

def step(title, args):
    print('\n' + '=' * 70 + f'\n>>> {title}\n' + '=' * 70, flush=True)
    t0 = time.time()
    r = subprocess.run([PY, '-u'] + args)
    if r.returncode != 0:
        print(f'!!! XATO: "{title}" bajarilmadi (kod {r.returncode}). Yuqoridagi xabarni o\'qing.'); sys.exit(1)
    print(f'--- tugadi: {time.time() - t0:.0f} s', flush=True)

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'demo'
    iters = int(sys.argv[sys.argv.index('--iters') + 1]) if '--iters' in sys.argv else (3000 if mode == 'demo' else 10000)
    lb = '300' if mode == 'demo' else '1500'
    step('1. Egizak tajriba ma\'lumotlarini yaratish (Preissmann simulyatori)', ['make_data.py'])
    step(f'2. PINN: n1, n2, k_f, beta ni aniqlash ({iters} Adam + {lb} L-BFGS iteratsiya)',
         ['run_cfg.py', 'main', '100', str(iters), f'lbfgs={lb}'])
    if mode == 'full':
        import numpy as np, canal as C
        d = dict(np.load('data/twin_A.npz')); rng = np.random.default_rng(7)
        hg = np.array([np.interp(d['gauges'], d['x'], h) for h in d['H']])
        d2 = dict(d); d2['h_obs'] = hg + rng.normal(0, 0.03, hg.shape)
        d2['Q0_obs'] = d['Q0_true'] * (1 + rng.normal(0, 0.05, d['ts'].size)); d2['QL_obs'] = d['QL_true'] * (1 + rng.normal(0, 0.05, d['ts'].size))
        np.savez('data/twin_A_noisy.npz', **d2)
        d3 = dict(d)
        for k in C.OUTLETS: d3['out_obs_' + k] = d['out_true_' + k]
        d3['pumps_obs'] = d['pumps_true']; np.savez('data/twin_A_exactforcing.npz', **d3)
        for name, extra in [('seed1', ['seed=1']), ('seed2', ['seed=2']), ('g3', ['gauges=024']), ('noseep', ['seep=0']),
                            ('noisy', ['data=twin_A_noisy']), ('exactF', ['data=twin_A_exactforcing'])]:
            step(f'PINN varianti: {name}', ['run_cfg.py', name, '100', str(iters), f'lbfgs={lb}'] + extra)
        step('Differential Evolution kalibrlash (uzoq, ~1 soat)', ['calib_de.py'])
        step('Fisher axboroti (identifikatsiyalanuvchanlik)', ['identifiability.py'])
        step('B ssenariysida tekshirish', ['validate_B.py', 'main', 'noseep'])
        step('B ssenariysida tekshirish (seed1, seed2)', ['validate_B.py', 'seed1', 'seed2'])
        step('B ssenariysida tekshirish (DE, 3 datchik)', ['validate_more.py'])
        step('2-jadval', ['table2.py'])
        step('Rasmlar', ['fig1.py']); step('PINN sxemasi', ['fig_arch.py'])
        step('Natija rasmlari', ['fig_results.py', 'fig4', 'fig5', 'fig6', 'fig7', 'fig8', 'fig9'])
    else:
        step('3. B ssenariysida mustaqil tekshirish', ['validate_B.py', 'main'])
        step('4. Rasmlar', ['fig1.py']); step('5. PINN sxemasi', ['fig_arch.py'])
        step('6. Natija rasmlari', ['fig_results.py', 'fig4', 'fig5', 'fig6'])
    p = pickle.load(open('data/run_main.pkl', 'rb'))['params']
    print('\n' + '#' * 70)
    print('ASOSIY NATIJA (haqiqiy qiymatlar: n1=0.025, n2=0.030, k_f=0.25 m/sut, beta=0.8)')
    print(f"  n1   = {p['n1']:.5f}   xato {(p['n1']/0.025-1)*100:+.2f} %")
    print(f"  n2   = {p['n2']:.5f}   xato {(p['n2']/0.030-1)*100:+.2f} %")
    print(f"  k_f  = {p['k']:.4f} m/sut  xato {(p['k']/0.25-1)*100:+.1f} %")
    print(f"  beta = {p['beta']:.3f}  (aniqlanmaydi, maqolaga qarang)")
    print('Rasmlar: fig/ papkasida;  hisob fayllari: data/ papkasida')
    if mode == 'demo':
        print('Eslatma: demo rejimida iteratsiyalar kam; maqoladagi aniqlik uchun "python run_all.py full".')

if __name__ == '__main__':
    main()
