"""Regenerates every table and (except fig_heatmaps) every figure of the QST manuscript from stored results."""
import json,sys,os,numpy as np,warnings; warnings.filterwarnings('ignore')
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H=os.path.dirname(os.path.abspath(__file__))+'/'; OUT=sys.argv[1]+'/'; F=OUT+'Figures/'; T=OUT+'tables/'; os.makedirs(T,exist_ok=True)
J=lambda f:json.load(open(H+f)); N=lambda f:np.load(H+'archive/'+f,allow_pickle=True)
plt.rcParams.update({'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8.5,'legend.fontsize':7,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'lines.linewidth':1.3,'lines.markersize':4,'pdf.fonttype':42,'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica'],'mathtext.fontset':'cm','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'grid.linewidth':.5})
ST={'uniform':('#0072B2','o','-','uniform'),'random':('#8c8c8c','v',':','random pair'),'alpha':('#D55E00','s','-',r'AQKA-GP $|\alpha_i\alpha_j|$'),'loo':('#CC79A7','D','--','AQKA-GP LOO'),'marg':('#009E73','^','-.','AQKA-GP marginal')}
W=6.02
se=lambda a,ax=0:a.std(ax,ddof=1)/np.sqrt(a.shape[ax])
def line(ax,x,a,k,label=None): c,m,l,n=ST[k]; ax.errorbar(x,a.mean(0),yerr=se(a),color=c,marker=m,ls=l,capsize=2,elinewidth=.8,label=label or n)
def save(f,n,h=None,nc=None):
    if h:
        o={}
        for a in f.axes: o.update({l:q for q,l in zip(*a.get_legend_handles_labels())})
        f.legend(o.values(),o.keys(),loc='upper center',ncol=nc or len(o),frameon=False,columnspacing=1.4); f.tight_layout(pad=.5,rect=(0,0,1,1-(.22 if not nc else .38)/f.get_figheight()))
    else: f.tight_layout(pad=.5)
    f.savefig(F+n+'.pdf'); plt.close(f)
def lab(ax,s): ax.set_title(s,loc='left')
classic=J('classic.json'); quantum=J('quantum.json'); assert len(classic)==960 and len(quantum)==560
def grp(R):
    G={}
    for r in R: G.setdefault((r['name'],r['B']),[]).append(r)
    assert all(len(v)==40 for v in G.values()); return G
C=grp(classic); Q=grp(quantum); BS=[200000,1000000,5000000,20000000]; SN=['dense','sparse','energy','concrete','kin8nm','california']
NM={'dense':'dense GP prior','sparse':'planted-sparse'}; nm=lambda s:NM.get(s,r'\texttt{%s}'%s)
col=lambda v,a,k:np.array([r[a][k] for r in v])
pct=lambda x:('$%+.1f\\%%$'%x); pv=lambda p:'<0.001' if p<.001 else '%.3f'%p
def cmpr(x,u): return 100*(x.mean()/u.mean()-1),stats.ttest_rel(x,u)[1]
def wr(n,s): open(T+n+'.tex','w').write(s.replace('$-0$','$0$').replace('$+0$','$0$').replace('$-0.0\\%$','$0.0\\%$').replace('$+0.0\\%$','$0.0\\%$'))
B10={200000:r'$2\times10^5$',1000000:r'$10^6$',5000000:r'$5\times10^6$',20000000:r'$2\times10^7$'}
# ---- tables
o=''; best=[]
for s in SN:
    o+=nm(s)
    for B in BS:
        g,p=cmpr(col(C[s,B],'alpha','rmse_code'),col(C[s,B],'uniform','rmse_code')); best.append((s,B,g,p)); b=p<.05
        o+=' & '+(r'$\mathbf{%+.1f\%%}$'%g if b else pct(g))+' ($%s$)'%pv(p)
    o+=r'\\'+'\n'
wr('rep40',o); print('rep',best); print('Bonferroni24',[(s,B) for s,B,g,p in best if p<.05/24])
xg=J('xgb.json'); o=''; rep={}
for s in SN:
    v=C[s,10**6]; m=lambda k:np.mean([r[k] for r in v])
    o+=nm(s)+' & %.2f & %s & %.2f'%(m('const'),'%.2f'%np.mean(xg[s]) if s in xg else '--',m('exact'))
    for k in ['code','thy','loo']:
        u,a=col(v,'uniform','rmse_'+k),col(v,'alpha','rmse_'+k); g,p=cmpr(a,u); rep[s,k]=(u.mean(),a.mean(),g,p); o+=' & %.3f & %.3f'%(u.mean(),a.mean())
    o+=r'\\'+'\n'
wr('absolute',o); print('abs',{k:tuple(np.round(v,3)) for k,v in rep.items()})
o=''
for B in BS:
    f=lambda a,k:np.mean([r[a][k] for s in SN for r in C[s,B]])
    o+=B10[B]+' & %d & %.2f & %.2f & %.3f & %.2f\\\\\n'%(round(B/20100,-1) if B>2e5 else 10,f('uniform','op'),f('alpha','op'),.09+f('uniform','j_code'),.09+f('uniform','j_thy'))
wr('opnorm',o)
o=''; ml={}
for s in SN:
    for B in BS[1:]:
        E={a:np.abs(np.array([r[a]['Lsig'] for r in C[s,B]])) for a in ['uniform','alpha','marg']}
        row=(r'\multirow{3}{*}{%s}'%nm(s) if B==BS[1] else '')+' & '+B10[B]+' & %.1f'%E['uniform'][:,0].mean()
        for a in ['alpha','marg']:
            g,p=cmpr(E[a][:,0],E['uniform'][:,0]); row+=' & %.1f & %s ($%s$)'%(E[a][:,0].mean(),(r'$\mathbf{%+.0f\%%}$'%g if p<.05 and g<0 else '$%+.0f\\%%$'%g),pv(p)); ml[s,B,a]=(g,p)
        bu=E['uniform'].mean(0).argmin(); ba=E['alpha'].mean(0).argmin(); g,p=cmpr(E['alpha'][:,ba],E['uniform'][:,bu]); ml[s,B,'best']=(g,p)
        row+=' & %s ($%s$)'%((r'$\mathbf{%+.0f\%%}$'%g if p<.05 and g<0 else '$%+.0f\\%%$'%g),pv(p)); o+=row+r'\\'+'\n'
    if s!=SN[-1]: o+='\\midrule\n'
wr('mlerr',o); print('ml',{k:(round(v[0]),round(v[1],3)) for k,v in ml.items()})
o=''
for k,n,mp in [('Q_full_50',50,'ZZ, full'),('Q_linear_50',50,'ZZ, linear'),('Q_pauliy_50',50,r'Pauli [Y, YY, ZZ]'),('Q_full_20',20,'ZZ, full'),('Q_full_40',40,'ZZ, full'),('Q_full_80',80,'ZZ, full'),('Q_full_120',120,'ZZ, full')]:
    m=n*(n+1)//2
    for B in sorted(b for q,b in Q if q==k):
        v=Q[k,B]; u,a=col(v,'uniform','rmse_code'),col(v,'alpha','rmse_code'); g,p=cmpr(a,u); gl,pl=cmpr(col(v,'alpha','rmse_loo'),col(v,'uniform','rmse_loo'))
        o+='%s & %d & %d & %.3f & %.3f & %s ($%s$) & %.3f & %.3f & %.2f\\\\\n'%(mp,n,B//m,u.mean(),a.mean(),r'$\mathbf{%+.1f\%%}$'%g if p<.05 else pct(g),pv(p),col(v,'uniform','rmse_loo').mean(),col(v,'alpha','rmse_loo').mean(),np.mean([r['exact'] for r in v]))
        print(k,B//m,'code',round(g,1),pv(p),'loo',round(gl,1),pv(pl),'const',round(np.mean([r['const'] for r in v]),3))
    if k=='Q_pauliy_50': o+='\\midrule\n'
wr('quantum',o)
Y=grp(J('yacht.json')); o=''
for B in BS:
    v=Y['yacht',B]; u,a=col(v,'uniform','rmse_code'),col(v,'alpha','rmse_code'); g,p=cmpr(a,u); o+=B10[B]+' & %.3f & %.3f & %s ($%s$)\\\\\n'%(u.mean(),a.mean(),pct(g),pv(p))
wr('yacht',o); print('yacht exact/const',np.mean([r['exact'] for r in Y['yacht',10**6]]),np.mean([r['const'] for r in Y['yacht',10**6]]))
ns=lambda k,B:[round(cmpr(col(C[s,B],'alpha',k),col(C[s,B],'uniform',k))[0],1) for s in SN]
print('k* sampled code',ns('rmseS_code',10**6),'loo',ns('rmseS_loo',10**6)); print('fro',[round(np.mean([cmpr(col(C[s,B],'alpha','fro'),col(C[s,B],'uniform','fro'))[0] for s in SN]),1) for B in BS])
print('loo gaps all B',[(s,B)+tuple(np.round(cmpr(col(C[s,B],'alpha','rmse_loo'),col(C[s,B],'uniform','rmse_loo')),3)) for s in SN for B in BS])
for a in ['alphaJ','predJ']: print(a,'loo@1e6',[round(cmpr(col(C[s,10**6],a,'rmse_loo'),col(C[s,10**6],'uniform','rmse_loo'))[0],1) for s in SN])
# ---- figures
z=N('phase0_gp_server.npz'); f,ax=plt.subplots(1,2,figsize=(W,2.35))
for a,s,t in [(ax[0],'sparse','(a) planted-sparse'),(ax[1],'dense','(b) dense GP prior')]:
    for k,m in [('uniform','uniform'),('random','random'),('alpha','gp_alpha'),('loo','gp_loo'),('marg','gp_marg')]: line(a,z['budgets'][1:],z[f'{s}_{m}_rmse'][:,1:],k)
    a.axhline(z[f'{s}_oracle_rmse'],color='k',ls=(0,(1,1)),lw=1,label='exact kernel'); a.set_xscale('log'); a.set_xlabel('total shot budget $B$'); a.set_ylabel('test RMSE'); lab(a,t)
save(f,'fig_synth',1)
f,ax=plt.subplots(1,3,figsize=(W,2.1),sharey=True)
for i,(a,b) in enumerate(zip(ax,[2,3,4])):
    D=[z[f'dense_{m}_rmse'][:,b] for m in ['uniform','random','gp_alpha','gp_loo','gp_marg']]; ks=['uniform','random','alpha','loo','marg']
    vp=a.violinplot(D,showextrema=False,widths=.8)
    for q,k in zip(vp['bodies'],ks): q.set_facecolor(ST[k][0]); q.set_alpha(.3)
    for j,(d,k) in enumerate(zip(D,ks)): a.plot(np.full(10,j+1)+np.linspace(-.1,.1,10),d,ST[k][1],color=ST[k][0],ms=2.5); a.hlines(d.mean(),j+.7,j+1.3,color='k',lw=1)
    a.axhline(z['dense_oracle_rmse'],color='k',ls=(0,(1,1)),lw=1); a.set_xticks(range(1,6)); a.set_xticklabels(['uniform','random',r'$|\alpha_i\alpha_j|$','LOO','marginal'],rotation=35,ha='right'); lab(a,('(%s) $B=$%s'%('abc'[i],B10[int(z['budgets'][b])])).replace('$$','')); a.grid(axis='x',visible=False)
ax[0].set_ylabel('test RMSE'); save(f,'fig_boxplot')
cv=J('curve.json'); L={s:[r for r in cv['R'] if r['name']==s] for s in SN}; assert all(len(v)==40 for v in L.values())
f,ax=plt.subplots(figsize=(3.3,2.4)); x=np.linspace(0,1,101)
for s,c,l in zip(SN,['#D55E00','#0072B2','#009E73','#CC79A7','#8c8c8c','#E69F00'],['-','--','-.',':',(0,(5,1)),(0,(3,1,1,1))]): ax.plot(x,np.mean([r['lor'] for r in L[s]],0),color=c,ls=l,label='%s (%.2f)'%(NM.get(s,s),np.mean([r['gini'] for r in L[s]])))
ax.plot([0,1],[0,1],'k:',lw=.7); ax.set_xlabel('fraction of pairs, largest first'); ax.set_ylabel(r'share of $\sum|\alpha_i\alpha_j|$'); ax.legend(frameon=False,title='setting (Gini)',title_fontsize=7); save(f,'fig_concentration')
fl=J('floor.json'); f,ax=plt.subplots(1,2,figsize=(W,2.35)); CC=['#8c8c8c','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9']; fr={}
for a,s,t in [(ax[0],'dense','(a) dense GP prior'),(ax[1],'energy','(b) energy')]:
    g=lambda k:np.array([[r[k] for r in fl if r['name']==s and r['B']==B] for B in BS]).T
    line(a,BS,g('uniform'),'uniform')
    for r,c,m in zip([0,.1,.2,.3,.5,.7],CC,'v^<>sP'): d=g(f'rho{r}'); a.errorbar(BS,d.mean(0),yerr=se(d),color=c,marker=m,capsize=2,elinewidth=.8,lw=1.8 if r==.5 else 1.1,label=r'$\rho=%g$'%r)
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('total shot budget $B$'); a.set_ylabel('test RMSE'); lab(a,t); a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g')); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_yticks([.3,.5,1,2])
ax[1].legend(frameon=False); save(f,'fig_floor')
o=''
for s in ['dense','sparse','energy','concrete']:
    for B in BS[:2]:
        g=lambda k:np.array([r[k] for r in fl if r['name']==s and r['B']==B]); o+=(r'\multirow{2}{*}{%s}'%nm(s) if B==BS[0] else '')+' & '+B10[B]+''.join(' & $%+.0f$'%cmpr(g(f'rho{r}'),g('uniform'))[0] for r in [0,.1,.2,.3,.5,.7])+' & '+' & '.join('$%+.0f$'%cmpr(g(f'rw{r}'),g('uniform'))[0] for r in [0,.05,.2])+r'\\'+'\n'
wr('floor',o)
z=N('phase0_gp_uci_v2.npz'); f,ax=plt.subplots(2,2,figsize=(W,4.2))
for a,s,t in zip(ax.flat,['energy','concrete','kin8nm','california'],'abcd'):
    for k,m in [('uniform','uniform'),('random','random'),('alpha','gp_alpha'),('loo','gp_loo'),('marg','gp_marg')]: line(a,z['budgets'],z[f'{s}_{m}_rmse'],k)
    a.set_xscale('log'); lab(a,f'({t}) {s}'); a.set_ylabel('test RMSE'); a.set_xlabel('total shot budget $B$')
save(f,'fig_uci',1)
f,ax=plt.subplots(1,3,figsize=(W,2.2)); JG=np.array(cv['JG'])
for a,s,t in zip(ax,['dense','energy','california'],'abc'):
    for k in ['uniform','alpha']:
        d=np.array([r[k] for r in L[s]]); c,m,l,n=ST[k]; a.plot(JG,d.mean(0),color=c,ls=l if k=='uniform' else '--',label=n); a.fill_between(JG,d.mean(0)-se(d),d.mean(0)+se(d),color=c,alpha=.2,lw=0)
    for k,l in [('jc',r'$j_{\mathrm{lin}}$'),('jt',r'$j_{\mathrm{sqrt}}$')]: x=np.mean([r['uniform_'+k] for r in L[s]]); a.axvline(x,color='k',ls=':',lw=.8); a.text(x*1.1,.97,l,transform=a.get_xaxis_transform(),va='top',fontsize=8)
    a.set_xscale('log'); a.set_xlabel('diagonal regularizer $j$'); lab(a,f'({t}) {NM.get(s,s)}')
ax[0].set_ylabel('test RMSE'); save(f,'fig_jitter',1)
M1=J('mech.json'); M2=J('mech2.json'); assert len(M1)==len(M2)==2400
mg=lambda M,s,B:[r for r in M if r['name']==s and r['B']==B]
f,ax=plt.subplots(2,3,figsize=(W,3.7))
for a,s_,t in zip(ax.flat,SN,'abcdef'):
    for k,nk in [('uniform','uniform'),('alpha','own')]:
        c,m,_,n=ST[k]
        for q,ls,mf,lb in [('logdet','-',c,r'$\frac{1}{2}\log|\mathbf{A}|$'),('fit','--','white',r'data fit')]:
            d=np.array([[r[nk][q] for r in mg(M2,s_,B)] for B in BS]).T; assert d.shape==(100,4)
            a.errorbar(BS,d.mean(0),yerr=se(d),color=c,ls=ls,marker=m,mfc=mf,capsize=2,elinewidth=.8,label=('uniform' if k=='uniform' else 'AQKA-GP')+', '+lb)
    a.axhline(0,color='k',lw=.6); a.set_xscale('log'); lab(a,f'({t}) {NM.get(s_,s_)}')
for a in ax[:,0]: a.set_ylabel('signed error')
for a in ax[1]: a.set_xlabel('total shot budget $B$')
save(f,'fig_nll',1)
q2=json.load(open(H+'archive/phase0_gp_quantum_v2.json')); f,ax=plt.subplots(1,3,figsize=(W,2.3),gridspec_kw=dict(width_ratios=[1.1,1,1]))
M=np.array([[next(r['gain_pct'] for r in q2['uci'] if r['dataset']==d and r['q']==q) for q in (4,6,8)] for d in ['energy','concrete','kin8nm']]); P=np.array([[next(r['p_value'] for r in q2['uci'] if r['dataset']==d and r['q']==q) for q in (4,6,8)] for d in ['energy','concrete','kin8nm']])
ax[0].imshow(M,cmap='RdBu_r',vmin=-20,vmax=20,aspect='auto'); ax[0].grid(False); ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['$q=4$','$q=6$','$q=8$']); ax[0].set_yticks(range(3)); ax[0].set_yticklabels(['energy','concrete','kin8nm'])
for i in range(3):
    for j in range(3): ax[0].text(j,i,'%+.1f%%'%M[i,j],ha='center',va='center',fontsize=7.5)
lab(ax[0],'(a) tabular data, ZZ map'); print('uciZZ',M.round(1),P.round(3))
for i,(k,l) in enumerate([('Q_full_50','ZZ full'),('Q_linear_50','ZZ linear'),('Q_pauliy_50','Pauli Y')]):
    for j,(B,c,h) in enumerate([(63750,'#D55E00',''),(255000,'#F5C6A5','//')]):
        u,a=col(Q[k,B],'uniform','rmse_code'),col(Q[k,B],'alpha','rmse_code'); ax[1].bar(i+(j-.5)*.36,100*(a.mean()/u.mean()-1),.34,yerr=100*se(a-u)/u.mean(),color=c,hatch=h,edgecolor='k',lw=.5,capsize=2,error_kw=dict(elinewidth=.8),label=['50 shots/pair','200 shots/pair'][j] if i==0 else None)
ax[1].axhline(0,color='k',lw=.6); ax[1].set_xticks(range(3)); ax[1].set_xticklabels(['ZZ full','ZZ linear','Pauli Y']); ax[1].set_ylabel('RMSE change (%)'); ax[1].set_ylim(-9.5,0); ax[1].legend(frameon=False,loc='lower right'); lab(ax[1],'(b) feature maps')
nsz=[20,40,80,120]
for k in ['uniform','alpha']: line(ax[2],nsz,np.array([col(Q[f'Q_full_{n}',50*n*(n+1)//2],k,'rmse_code') for n in nsz]).T,k)
ax[2].set_xlabel('training-set size $n_{tr}$'); ax[2].set_ylabel('test RMSE'); ax[2].legend(frameon=False); lab(ax[2],'(c) ZZ full, 50 shots/pair'); save(f,'fig_qkernel')
f,ax=plt.subplots(2,3,figsize=(W,3.9)); A=ax.flat
def two(a,fn,arms,t,yl,log=False,orc=True):
    z=N(fn)
    for m,k,l in arms: line(a,z['budgets'],z[m],k,l)
    if orc: a.axhline(z['oracle'],color='k',ls=(0,(1,1)),lw=1)
    a.set_xscale('log'); a.set_xlabel('total shot budget $B$'); a.set_ylabel(yl); lab(a,t)
    if log: a.set_yscale('log')
two(A[0],'phase0_gp_bquad.npz',[('uniform','uniform','uniform'),('aqka_bq','loo','quadrature sensitivity'),('aqka_alpha','alpha',None)],'(a) Bayesian quadrature',r'$|\widehat I-I_{\mathrm{exact}}|$',True,False)
two(A[1],'phase0_gp_hetero.npz',[('uniform','uniform',None),('aqka_hetero','alpha',None)],'(b) heteroscedastic GP','test RMSE')
two(A[2],'phase0_gp_multioutput.npz',[('uniform','uniform',None),('aqka_mtgp','alpha',None)],'(c) multi-output GP','test RMSE')
two(A[3],'phase0_gp_sparse_vfe.npz',[('uniform','uniform',None),('aqka_vfe','alpha',None)],'(d) sparse VFE, $m=30$','test RMSE')
z=N('phase0_gp_online.npz'); x=np.arange(1,61)
for m,k in [('uniform','uniform'),('aqka_alpha','alpha'),('aqka_marg','marg')]: c,_,l,n=ST[k]; A[4].plot(x,z[m].mean(0),color=c,ls=l,label=n)
A[4].set_xlabel('streaming step'); A[4].set_ylabel('running MSE'); lab(A[4],'(e) online streaming')
z=N('phase0_gp_bo_loop.npz'); x=np.arange(1,21)
for m,k in [('uniform','uniform'),('aqka_alpha','alpha'),('aqka_marg','marg')]: c,_,l,n=ST[k]; A[5].plot(x,z[m].mean(0),color=c,ls=l,label=n); A[5].fill_between(x,z[m].mean(0)-se(z[m]),z[m].mean(0)+se(z[m]),color=c,alpha=.13,lw=0)
A[5].set_xlabel('iteration'); A[5].set_ylabel('simple regret'); lab(A[5],'(f) Hartmann-6 loop'); save(f,'fig_tasks',1)
HS=J('hyper_sweep.json'); CS=['0','0.02','0.05','0.1','0.2','0.4','1']
f,ax=plt.subplots(1,2,figsize=(W,2.5))
for k,c,l,m,lb in [('uniform','#0072B2','-','o','uniform'),('alpha','#D55E00','-','s',r'AQKA-GP $|\alpha_i\alpha_j|$'),('redraw','#7B3FA0','--','x','redrawn outcomes')]:
    d=np.array([[abs(np.log(r['traj'][-1]/.15)) for r in HS if r['B']==200000 and r['g0']==.04 and r['arm']==k and r['rule']==c_] for c_ in CS]).T; assert d.shape==(100,7)
    ax[0].errorbar([.01 if c_=='0' else float(c_) for c_ in CS],d.mean(0),yerr=se(d),color=c,ls=l,marker=m,capsize=2,elinewidth=.8,label=lb)
ax[0].axhline(np.mean([abs(np.log(r['traj'][-1]/.15)) for r in HS if r['B']==200000 and r['g0']==.04 and r['arm']=='exact']),color='k',ls=(0,(1,1)),lw=1,label='exact kernel')
ax[0].set_xscale('log'); ax[0].set_xticks([.01,.02,.05,.1,.2,.4,1]); ax[0].set_xticklabels(['0','0.02','0.05','0.1','0.2','0.4','1']); ax[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax[0].set_xlabel(r'regularizer $j/j_{\mathrm{sqrt}}$'); ax[0].set_ylabel(r'$|\log(\gamma/\gamma_{\mathrm{true}})|$'); ax[0].set_ylim(0,1.05); lab(ax[0],'(a) bandwidth learning')
z=N('phase0_gp_nscale.npz')
for k,m in [('uniform','uniform'),('alpha','gp_alpha'),('loo','gp_loo'),('marg','gp_marg')]: line(ax[1],z['ns'],z[m],k)
ax[1].set_xlabel('training-set size $n_{tr}$'); ax[1].set_ylabel('test RMSE'); lab(ax[1],'(b) scaling at 50 shots/pair'); save(f,'fig_hyper_nscale',1,4)

# ---- tables from the archived 10-seed runs
sn5=[('synth_dense','dense GP prior'),('energy',r'\texttt{energy}'),('concrete',r'\texttt{concrete}'),('kin8nm',r'\texttt{kin8nm}'),('california',r'\texttt{california}')]
A=lambda f:J('archive/phase0_gp_%s.json'%f)
for f in ['baselines_v2','poolexact','tworound']:
    d=A(f)
    for k,_ in sn5: print(f,k,{a:(round(float(np.mean(v)),3),round(cmpr(np.array(v),np.array(d[k].get('uniform',d[k].get('headline'))))[0],1)) for a,v in d[k].items() if isinstance(v,list) and len(v)==10})
hw=J('archive/gp_hw_n20_mult50_final.json'); assert all(r['used']==10500 for r in hw)
g=lambda a:np.array([r['rmse'] for r in hw if r['arm']==a]); print('hw20',{a:(g(a).mean().round(4),se(g(a)).round(4)) for a in ['uniform','aqka_alpha','aqka_marg']},[cmpr(g(a),g('uniform')) for a in ['aqka_alpha','aqka_marg']],'mean rel gain',[(100*(g(a)/g('uniform')-1)).mean() for a in ['aqka_alpha','aqka_marg']])
h=J('archive/gp_hw_scale_n80_702_703_partial.json')[:6]+J('archive/gp_hw_scale_n80_more_resume_final.json'); assert all(r['used']==162000 for r in h)
g=lambda a:np.array([r['rmse'] for r in h if r['arm']==a]); print('hw80 4 seeds',{a:g(a).round(3) for a in ['uniform','aqka_alpha','aqka_marg']},[(100*(g(a)/g('uniform')-1)).round(1) for a in ['aqka_alpha','aqka_marg']])
o=''
for f,n,m in [('bquad',r'Bayesian quadrature, $|\alpha_i\alpha_j|$','aqka_alpha'),('bquad','Bayesian quadrature, label-free','aqka_bq'),('hetero','Heteroscedastic GP','aqka_hetero'),('multioutput','Multi-output GP','aqka_mtgp'),('sparse_vfe','Sparse VFE, $m=30$','aqka_vfe')]:
    z=N(f'phase0_gp_{f}.npz'); c=[cmpr(z[m][:,i],z['uniform'][:,i]) for i in range(4)]; print(f,m,z['budgets'],z['uniform'].mean(0).round(4),z[m].mean(0).round(4))
    o+=n+' & %d'%len(z['uniform'])+''.join(' & %s ($%s$)'%(r'$\mathbf{%+.1f\%%}$'%g if p<.05 else pct(g),pv(p)) for g,p in c)+r'\\'+'\n'
wr('tasks',o); print(o)
z=N('phase0_gp_nscale.npz'); print('nscale',z['ns'],[tuple(np.round(cmpr(z['gp_alpha'][:,i],z['uniform'][:,i]),3)) for i in range(5)])
for s in ['dense','sparse']:
    z=N('phase0_gp_server.npz'); print(s,z['budgets'],{m:[tuple(np.round(cmpr(z[f'{s}_{m}_rmse'][:,i],z[f'{s}_uniform_rmse'][:,i]),3)) for i in range(5)] for m in ['gp_alpha','gp_loo','gp_marg']},z[f'{s}_oracle_rmse'],'sd',{m:z[f'{s}_{m}_rmse'].std(0,ddof=1).round(3) for m in ['uniform','gp_alpha','gp_loo','gp_marg']})
d=A('spectrum'); o=''
for k,l in sn5:
    assert len(d[k])==10; g=lambda a,s,f:np.mean([r[a][s][f] if s else r[a][f] for r in d[k]])
    o+=l+' & $%.2f$ & $%.2f$ & %.0f\\%% & %.0f\\%% & %.1f & %.1f & %.1f & %.0f\\%% & %.0f\\%%\\\\\n'%(g('uniform','raw','lambda_min'),g('gp_alpha','raw','lambda_min'),100*g('uniform','raw','frac_neg'),100*g('gp_alpha','raw','frac_neg'),g('K_true',0,'r_eff_pos'),g('uniform','raw','r_eff_pos'),g('gp_alpha','raw','r_eff_pos'),100*g('uniform','clip','top50_over_abs'),100*g('gp_alpha','clip','top50_over_abs'))
wr('spectrum',o); print(o)

for s in SN: u=np.mean([r['uniform'][0] for r in L[s]]); a=np.mean([r['alpha'][0] for r in L[s]]); print('j->0',s,JG[0],round(u,3),round(a,3),round(100*(a/u-1),1))

# ---- controls
o=''; rng_={}
for s in SN:
    for B in BS[1:3]:
        v=mg(M1,s,B); w=mg(M2,s,B); assert len(v)==len(w)==100; u=np.array([r['uniform']['rmse_code'] for r in v]); u2=np.array([r['uniform']['rmse_code'] for r in w]); assert np.allclose(u,u2)
        o+=(r'\multirow{2}{*}{%s}'%nm(s) if B==BS[1] else '')+' & '+B10[B]+' & %.3f'%u.mean()
        for X,k in [(v,'own'),(v,'redraw'),(v,'indep'),(v,'exact'),(w,'var_est'),(w,'lev_est')]:
            g,p=cmpr(np.array([r[k]['rmse_code'] for r in X]),u); o+=' & '+(r'$\mathbf{%+.1f}$'%g if p<.05 else '$%+.1f$'%g)
        o+=r'\\'+'\n'
o=o.replace('$-0.0$','$0.0$').replace('$+0.0$','$0.0$'); wr('controls',o); print(o)
for B in BS:
    for k,X in [('own',M1),('redraw',M1),('indep',M1),('exact',M1),('smooth',M1),('var_est',M2),('lev_est',M2),('mix_own_0.7',M2),('mix_own_0.3',M2),('mix_exact_0.7',M2)]:
        L_=[cmpr(np.array([r[k]['rmse_code'] for r in mg(X,s,B)]),np.array([r['uniform']['rmse_code'] for r in mg(X,s,B)])) for s in SN]; print(B,k,'range',round(min(a for a,_ in L_),1),round(max(a for a,_ in L_),1),'nsig',sum(p<.05 for _,p in L_),'nbonf6',sum(p<.05/6 for _,p in L_))
    print(B,'align',{k:(round(min(np.mean([r['align'][k] for r in mg(M2,s,B)]) for s in SN),2),round(max(np.mean([r['align'][k] for r in mg(M2,s,B)]) for s in SN),2)) for k in ['own','indep','exact','after']})
    print(B,'lin',{k:[(round(min(x),2),round(max(x),2)) for x in np.array([np.mean([r['lin_'+k] for r in mg(M1,s,B)],0) for s in SN]).T] for k in ['none','lin','sqrt']})
o=''
for s in SN:
    for B in BS[1:]:
        v=mg(M2,s,B); g=lambda a,k:np.array([r[a][k] for r in v]); o+=(r'\multirow{3}{*}{%s}'%nm(s) if B==BS[1] else '')+' & '+B10[B]
        for h in [lambda a:np.abs(g(a,'fit')),lambda a:np.abs(g(a,'logdet')),lambda a:np.abs(g(a,'fit')+g(a,'logdet'))]:
            c,p=cmpr(h('own'),h('uniform')); o+=' & %.1f & %.1f & %s'%(h('uniform').mean(),h('own').mean(),(r'$\mathbf{%+.0f\%%}$'%c if p<.05 else '$%+.0f\%%$'%c))
        o+=r'\\'+'\n'
    if s!=SN[-1]: o+='\\midrule\n'
wr('mlerr',o); print(o)
h=lambda a,c,B,f,g0=.04:np.array([f(r) for r in HS if r['B']==B and r['g0']==g0 and r['arm']==a and r['rule']==c])
for B in BS[:2]:
    for c in CS: print(B,c,{a:(h(a,c,B,lambda r:r['traj'][-1]).mean().round(3),h(a,c,B,lambda r:r['rmse']).mean().round(3)) for a in ['uniform','alpha','redraw']},'p rmse',pv(cmpr(h('alpha',c,B,lambda r:r['rmse']),h('uniform',c,B,lambda r:r['rmse']))[1]))
    print('exact',h('exact','0',B,lambda r:r['rmse']).mean())
