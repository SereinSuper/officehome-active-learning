"""Evidence plots for the narrative report, with paired observations and explicit units."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
from pathlib import Path

def build_figures(out,rows,high_budget):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':190})
    blue='#2479A6';navy='#16324F';orange='#D17E31';green='#388375'
    def save(fig,name):
        fig.savefig(out/name,bbox_inches='tight',facecolor='white');plt.close(fig)
    f,ax=plt.subplots(figsize=(10,5.2));ax.set_xlim(0,10);ax.set_ylim(0,5.2);ax.axis('off')
    def box(x,y,w,h,t,color='#EFF4F8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',facecolor=color,edgecolor=blue,lw=1.2))
        ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=11,color=navy)
    def arrow(a,b,label=None):
        ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','lw':1.5,'color':blue})
        if label:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.12,label,ha='center',fontsize=9,color=navy)
    box(.1,3.8,2.2,.9,'源域 S\n已有商品图标签')
    box(.1,2.1,2.2,.9,'目标候选池 U\n未查询标签不可见')
    box(3.6,3.8,2.4,.9,'表示 f ＋分类器 g\n域权重与可选传播')
    box(3.6,2.1,2.4,.9,'查询 Q：每轮 65 张\n由当前模型与规则选择')
    box(7.1,2.1,2.7,.9,'揭示真实标签\n加入累计集合 L_b')
    box(7.1,3.8,2.7,.9,'固定测试集 T\n只计算指标，无反馈','#F7F1E7')
    arrow((2.38,4.25),(3.5,4.25));arrow((6.08,4.25),(7.0,4.25),'预测')
    arrow((2.38,2.55),(3.5,2.55));arrow((4.8,3.7),(4.8,3.1),'池预测')
    arrow((6.1,2.55),(7.0,2.55));arrow((8.4,3.1),(6.0,3.8),'训练反馈')
    box(.1,.15,9.7,1.0,'固定标签对照：锁定 L_b，只改变表示或训练规则\n完整闭环对照：共享首批后，各方法自行选择后续 Q')
    save(f,'research_workflow.png')
    f,ax=plt.subplots(figsize=(8.6,3.5));vals=[1.23,1.52,.68]
    ax.bar(['Real 实拍','Clipart 剪贴画','Art 艺术图'],vals,color=[blue,orange,green],width=.48)
    ax.axhline(13,color=navy,ls='--');ax.text(2.35,13.3,'每批上限 13',ha='right',fontsize=10)
    for i,v in enumerate(vals):ax.text(i,v+.2,f'{v:.2f}',ha='center')
    ax.set_ylim(0,15);ax.set_ylabel('每批实际探索位置（个）');save(f,'adaptive_quota.png')
    f,ax=plt.subplots(figsize=(8.6,3.7));x=range(3);a=[91.33,77.71,82.79];b=[96.64,92.50,91.09]
    ax.bar([i-.18 for i in x],a,width=.34,label='CLIP B/16',color=blue)
    ax.bar([i+.18 for i in x],b,width=.34,label='SigLIP 2 Base',color=orange)
    for i in x:
        ax.text(i-.18,a[i]+1,f'{a[i]:.2f}',ha='center',fontsize=10);ax.text(i+.18,b[i]+1,f'{b[i]:.2f}',ha='center',fontsize=10)
    ax.set_xticks(list(x),['Real','Clipart','Art']);ax.set_ylim(0,115);ax.set_ylabel('测试准确率（%）');ax.legend(loc='upper left',ncol=2,frameon=False);save(f,'matched_backbone.png')
    f,ax=plt.subplots(figsize=(8.6,3.6));x=range(3)
    for shift,v,label,c in [(-.18,[4.18,1.20,.25],'三域均值',blue),(.18,[6.29,1.76,.29],'Clipart',orange)]:
        ax.bar([i+shift for i in x],v,width=.34,label=label,color=c)
        for i,y in enumerate(v):ax.text(i+shift,y+.12,f'+{y:.2f}',ha='center',fontsize=10)
    ax.set_xticks(list(x),['65 张','130 张','195 张']);ax.set_ylabel('准确率差值（百分点）');ax.set_ylim(0,7.6);ax.legend(frameon=False);save(f,'weight_gain.png')
    f,axes=plt.subplots(1,2,figsize=(10,4.8),sharex=True,sharey=True)
    for ax,b in zip(axes,[130,260]):
        ax.axvline(0,color=navy,lw=1)
        for j,(d,c) in enumerate([('Real',blue),('Clipart',orange),('Art',green)]):
            rr=[r for r in rows if r['budget']==b and r['domain']==d and r['arm']=='fixed']
            dif=[]
            for r in rr:
                s=next(s for s in rows if s['arm']=='propagation' and all(s[k]==r[k] for k in ['budget','domain','split','seed']))
                dif.append((s['accuracy']-r['accuracy'])*100)
            yy=[j*7+i for i in range(6)];ax.scatter(dif,yy,c=c,s=35,label=d,zorder=3)
            for xx,y in zip(dif,yy):ax.plot([0,xx],[y,y],color=c,alpha=.35,lw=1)
        ax.set_title(f'{b} 张标签，18 个配对');ax.set_xlabel('传播 − 固定标签（百分点）');ax.grid(axis='x',alpha=.15)
        ax.set_yticks([2.5,9.5,16.5],['Real','Clipart','Art']);ax.invert_yaxis()
    axes[1].tick_params(labelleft=True);f.tight_layout();save(f,'propagation_pairs.png')

    f,ax=plt.subplots(figsize=(10,2.65))
    ax.set(xlim=(0,10),ylim=(0,2.65))
    ax.axis('off')
    box(.08,.33,2.54,1.94,'目标训练池\n\n已标图的类别为杯\n每轮恢复真标签')
    arrow((2.72,1.30),(3.14,1.30))
    box(3.25,.33,3.03,1.94,'相近图像更新类别概率\n\n图甲：杯，0.86\n图乙：杯，0.91')
    arrow((6.38,1.30),(6.81,1.30))
    box(6.92,.33,2.99,1.94,'教师一致性筛选\n\n图甲：教师判杯，纳入\n图乙：教师判碗，舍弃','#E8F3EF')
    save(f,'propagation_example.png')

    domains = {'Real':'实拍图', 'Clipart':'剪贴画', 'Art':'艺术图'}
    budgets = [520, 780, 1040, 1300, 1560]
    f, axes = plt.subplots(1, 3, figsize=(10, 3.55), sharey=True)
    for ax, (domain, label) in zip(axes, domains.items()):
        records = high_budget['domains'][domain]
        observed = [records[str(b)]['accuracy'] for b in budgets]
        full = records['full']
        ax.plot(budgets, observed, color=blue, lw=1.9, marker='o', ms=4)
        ax.plot([budgets[-1], full['budget']], [observed[-1], full['accuracy']], color=green, lw=1.5, ls='--')
        ax.scatter(full['budget'], full['accuracy'], color=green, marker='D', s=29, zorder=5)
        full_gain = (full['accuracy'] - records['1040']['accuracy']) * 100
        ax.set_title(f'{label}   {full_gain:+.2f} 个百分点', loc='left', color=navy)
        ax.set_xticks([520, 1040, full['budget']])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('独立测试集准确率')
    f.supxlabel('每个目标域的真实标注数（张）', y=.02, fontsize=10)
    f.tight_layout(rect=(0,.06,1,1))
    save(f, 'high_budget_accuracy.png')
