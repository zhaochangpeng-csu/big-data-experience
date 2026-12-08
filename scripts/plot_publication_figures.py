"""Publication figures; paired panel adapted from nature-figure's paired template.

Input tables are exported from the saved experimental predictions and logs.
The example trace is the first machine and first 180 test points, not selected
by model performance. Full data and exclusion rules are described in captions.
"""
import csv,json,os,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parents[1]; src=root/'source_data'; out=root/'figures'; out.mkdir(exist_ok=True)
skill_scripts=Path(os.environ.get('NATURE_FIGURE_SCRIPTS',Path.home()/'.codex/skills/nature-figure/scripts'))
if skill_scripts.is_dir():
 sys.path.insert(0,str(skill_scripts)); from audit_panel_alignment import require_matplotlib_panel_alignment
else:
 require_matplotlib_panel_alignment=None
 if os.environ.get('REQUIRE_NATURE_AUDIT')=='1': raise SystemExit('nature-figure alignment auditor unavailable')
base='#2557D6'; proposed='#E85049'; faint='#9CB0D9'; observed='#1646A1'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.7,'ytick.major.width':.7,'svg.fonttype':'none','pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
def read(name):
 with (src/name).open(newline='') as f:return list(csv.DictReader(f))
def label(ax,text):
 ax.annotate(text,xy=(0,1),xycoords='axes fraction',xytext=(-24,9),textcoords='offset points',fontweight='bold',fontsize=10,ha='left',va='bottom',clip_on=False)
def save(fig,stem):
 fig.canvas.draw()
 if require_matplotlib_panel_alignment:
  require_matplotlib_panel_alignment(fig,json_out=out/(stem+'.alignment.json'),overlay_svg=out/(stem+'.alignment.svg'),strict=True)
 else: print('NOTE: layout audit unavailable; install nature-figure for QA',file=sys.stderr)
 fig.savefig(out/(stem+'.pdf'),facecolor='white')
 fig.savefig(out/(stem+'.svg'),facecolor='white')
 fig.savefig(out/(stem+'.png'),dpi=600,facecolor='white')
 fig.savefig(out/(stem+'.tiff'),dpi=600,facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
 for path in (out/(stem+'.svg'),out/(stem+'.alignment.svg')):
  if path.exists(): path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
 plt.close(fig)

def figure_baseline():
 trace=read('baseline_trace.csv'); val=read('baseline_validation.csv')
 t=np.array([float(r['minute']) for r in trace]); actual=np.array([float(r['observed_cpu_percent']) if r['observed'] == '1' else np.nan for r in trace]); predicted=np.array([float(r['prediction_cpu_percent']) for r in trace])
 fig,axs=plt.subplots(1,2,figsize=(178/25.4,73/25.4));fig.subplots_adjust(left=.095,right=.985,bottom=.22,top=.82,wspace=.36)
 a,b=axs; label(a,'a');label(b,'b')
 for ax in axs:
  ax.set_facecolor('#F5F8FF'); ax.set_axisbelow(True); ax.grid(axis='y',color='#DEE8FA',linewidth=.55)
 a.plot(t,actual,color=observed,lw=1.15,label='Observed',zorder=3)
 a.plot(t,predicted,color=proposed,lw=.95,ls='--',label='TFEGRU',zorder=2)
 a.set(xlabel='Minutes from start of test segment',ylabel='CPU utilization (%)',xlim=(0,30))
 a.set_title('One machine · first 30 min',loc='left',fontsize=8,pad=8)
 a.legend(loc='upper center',bbox_to_anchor=(.5,1.22),ncol=2,handlelength=2,columnspacing=1,frameon=False)
 a.spines['left'].set_bounds(0,100);a.set_ylim(0,100);a.set_yticks([0,25,50,75,100]);a.set_xticks([0,10,20,30]);a.tick_params(length=3)
 colors=('#2455D6','#009E86','#AE3FBE'); styles=('-','--',':')
 for seed,color,style in zip((41,42,43),colors,styles):
  group=[r for r in val if int(r['seed'])==seed]
  b.plot([int(r['epoch']) for r in group],[float(r['validation_mae_cpu_pp']) for r in group],color=color,ls=style,lw=1.25,label=f'Seed {seed}')
 b.set(xlabel='Training epoch',ylabel='Validation MAE (CPU pp)');b.set_title('Baseline convergence',loc='left',fontsize=8,pad=8); b.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5));b.yaxis.set_major_locator(MaxNLocator(nbins=4));b.legend(loc='upper center',bbox_to_anchor=(.5,1.22),ncol=3,handlelength=1.5,columnspacing=.9,frameon=False);b.tick_params(length=3)
 save(fig,'figure1_baseline')

def figure_improvement():
 rows=read('observed_mae_pairs.csv'); meta=json.loads((src/'paired_effect.json').read_text()); seeds=(41,42,43)
 def get(seed,method):
  v=[float(r['mae_cpu_pp']) for r in rows if int(r['seed'])==seed and r['model']==method]
  if len(v)!=1:raise ValueError('incomplete or repeated seed/method pairs')
  return v[0]
 original=np.array([get(s,'TFEGRU') for s in seeds]); modified=np.array([get(s,'TFEGRU + Smooth L1') for s in seeds]); differences=modified-original
 fig,axs=plt.subplots(1,2,figsize=(178/25.4,73/25.4));fig.subplots_adjust(left=.10,right=.985,bottom=.23,top=.82,wspace=.48)
 a,b=axs;label(a,'a');label(b,'b')
 for ax in axs:
  ax.set_facecolor('#F5F8FF');ax.set_axisbelow(True)
 a.grid(axis='y',color='#DEE8FA',linewidth=.55)
 # The paired structure follows nature-figure's paired CSV template; for n=3
 # individual replicates and their connecting lines are more honest than boxes.
 for x,y in zip(original,modified): a.plot([0,1],[x,y],color=faint,lw=.9,zorder=1)
 a.scatter(np.zeros(3),original,s=27,color=base,edgecolors='white',linewidths=.45,zorder=3)
 a.scatter(np.ones(3),modified,s=27,color=proposed,edgecolors='white',linewidths=.45,zorder=3)
 a.set_xticks([0,1],['TFEGRU','+ Smooth L1']);a.set_xlim(-.38,1.38);a.set_ylim(2.68,2.76);a.set_yticks([2.68,2.70,2.72,2.74,2.76]);a.set_ylabel('Test MAE (CPU pp)');a.set_title('Observed targets · 3 seeds',loc='left',fontsize=8,pad=8);a.tick_params(length=3)
 ci=np.array(meta['confidence_interval']);mean=float(meta['point_estimate']);b.axvline(0,color='#8E9AA2',lw=.8,ls='--',zorder=1)
 b.scatter(differences,[3,2,1],s=26,color=base,edgecolors='white',linewidths=.4,zorder=3)
 b.errorbar(mean,0,xerr=np.array([[mean-ci[0]],[ci[1]-mean]]),fmt='D',markersize=5,color=proposed,elinewidth=2,capsize=0,zorder=4)
 reduction=100*(original.mean()-modified.mean())/original.mean()
 b.set_yticks([3,2,1,0],['Seed 41','Seed 42','Seed 43','Mean + 95% CI']);b.set_ylim(-.6,3.6);b.set_xlim(-.045,.007);b.set_xticks([-.04,-.03,-.02,-.01,0]);b.set_xlabel('MAE change (CPU pp)');b.set_title(f'Paired effect · {reduction:.2f}% lower MAE',loc='left',fontsize=8,pad=8);b.tick_params(length=3)
 save(fig,'figure2_improvement')
if __name__=='__main__':
 figure_baseline();figure_improvement()
