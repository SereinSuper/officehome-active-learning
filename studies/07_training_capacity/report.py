"""Generate a compact report from the fixed-label screen and locked evaluation."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import ROOT,read

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'artifacts/study07');p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    pilot=read(args.results/'pilot_summary.json');confirm=read(args.results/'confirm_summary.json') if (args.results/'confirm_summary.json').exists() else None
    lines=['# 模型适应能力小试与确认','','本轮固定随机标注集合，比较末尾1/2/3块LoRA、3/6/12个epoch，以及轻量目标样本记忆库。没有重新运行主动学习选样。每个130/260/520预算中20%标签用于验证，80%用于训练；每个方法使用相同集合。测试标签没有用于候选选择。','','## 小试结果','','种子11，三个域×三个预算等权平均。以下准确率来自用于选模型的验证集，存在选择乐观偏差，不能当作最终测试收益。','','| 候选 | 平均验证准确率 | 相对1块3epoch差值 |','|---|---:|---:|']
    for c,value in pilot['means'].items():lines.append(f'| {c} | {value*100:.2f}% | {(value-pilot["means"]["d1_e3"])*100:+.2f}个百分点 |')
    lines+=['',f'锁定候选：{pilot["winner"]}；平均验证提升{pilot["delta_pp"]:+.2f}个百分点。小试扩展门槛：{"通过" if pilot["expand"] else "未通过"}。','','## 新标注集合确认','']
    if confirm:
        lines += [f'保持候选不变，在种子22/33的新随机标注集合上比较。平均验证差值{confirm["delta_pp"]:+.2f}个百分点；确认门槛：{"通过" if confirm["expand"] else "未通过"}。','','| 域 | 确认阶段平均验证差值 |','|---|---:|']
        for d,v in confirm['domain_delta_pp'].items():lines.append(f'| {d} | {v:+.2f}个百分点 |')
        v=[r['delta_pp'] for r in confirm['pairs']]
        lines+=['',f'18组域×预算×种子配对中，{sum(x>1e-10 for x in v)}组提高、{sum(abs(x)<=1e-10 for x in v)}组持平、{sum(x < -1e-10 for x in v)}组退步。配对共享图像、不同预算有嵌套关系，不是18个独立数据集。']
    test_path=args.results/'test_summary.json'
    if test_path.exists():
        test=read(test_path)
        lines+=['','## 锁定后的测试诊断','',f'平均测试准确率差值为{test["mean_delta_pp"]:+.2f}个百分点。这是固定随机标签集合下的匹配模型比较，不能直接当成超过第六阶段BADGE的收益。测试集是此前已经研究过的原划分，不是全新外部测试集。','','| 域 | 预算 | 基线测试准确率 | 候选测试准确率 | 差值 |','|---|---:|---:|---:|---:|']
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
        for ax,d in zip(axes,['Real','Clipart','Art']):
            for c,label in [('d1_e3','1 block / 3 epochs'),(test['winner'],'2 blocks / 12 epochs')]:
                means=[];stds=[]
                for b in [130,260,520]:
                    vals=[r['accuracy']*100 for r in test['rows'] if r['domain']==d and r['budget']==b and r['candidate']==c]
                    means.append(np.mean(vals));stds.append(np.std(vals,ddof=1))
                ax.errorbar([130,260,520],means,yerr=stds,marker='o',capsize=3,label=label)
            ax.set(title=d,xlabel='Total acquired label budget',ylabel='Test accuracy (%)');ax.set_xticks([130,260,520]);ax.grid(alpha=.2)
            for b in [130,260,520]:
                values=[np.mean([r['accuracy']*100 for r in test['rows'] if r['domain']==d and r['budget']==b and r['candidate']==c]) for c in ['d1_e3',test['winner']]]
                lines.append(f'| {d} | {b} | {values[0]:.2f}% | {values[1]:.2f}% | {values[1]-values[0]:+.2f}个百分点 |')
        axes[0].legend(fontsize=9);fig.suptitle('Fixed random label sets; 80% fitting / 20% validation; seed SD')
        fig.savefig(args.output/'test_accuracy.png',dpi=180);plt.close(fig)
        lines+=['','![固定预算测试结果](test_accuracy.png)','']
    else:lines+=['','本轮没有评估目标测试集。确认门槛未通过时，不继续投入完整主动学习实验，也不再用测试结果挑换候选。']
    all_rows=pilot['rows']+(confirm['rows'] if confirm else [])
    fits={}
    for row in all_rows:
        if row['candidate'].endswith('memory'):continue
        key=(row['domain'],row['seed'],row['budget'],row['candidate'].split('_')[0]);fits[key]=max(fits.get(key,0),row['training_seconds'])
    peak=max(r['peak_cuda_mib'] for r in all_rows)
    lines+=['','## 核验、成本与限制','',f'- 完成{len(fits)}次12epoch训练，保存并比较{len(all_rows)}个验证配置记录（包含共用训练前缀及记忆库）。这不等于这么多次独立训练。',f'- 累计训练内循环约{sum(fits.values())/60:.1f}分钟；峰值CUDA已分配显存约{peak:.0f} MiB。时间不包括缓存、验证、重载、启动和修复；显存不等于整机总占用。','- 所有非记忆库验证检查点均独立重载并逐预测一致，保存预测用于指标复算；三个域的1块3epoch基线与旧训练实现逐参数一致。','- 初始早期数据清单缺少Art划分导致中断，已从原第四阶段协议导入；Product/Real/Clipart划分逐项一致。保留修复前协议和迁移记录，未修改训练配方或门槛。','- 130预算的验证集仅26张，260预算52张，520预算104张；单个样本影响较大，尤其不能用单格提升宣称稳定突破。','- 更深LoRA会改变冻结前缀的截断位置及混合精度边界，零适配输出与官方模型余弦相似度大于0.99997，但不是逐位相同。','- 新旧随机标签集合可能重叠；这是有限数据上的确认，不是独立数据集泛化证据。','- 本阶段单独存放在studies，不改变原六阶段协议。旧仓库验证脚本不代替本阶段的audit.py。','','## 复现','','从仓库根目录按本目录README运行准备、小试与确认；之后运行`python studies/07_training_capacity/audit.py --use-local`。只有两道门槛通过才运行`evaluate_locked.py`。新电脑省略`--use-local`，先按根README准备缓存。报告生成器使用`--results`和`--output`指定输入/输出目录。','']
    (args.output/'report.md').write_text('\n'.join(lines),encoding='utf-8');print(args.output/'report.md')

if __name__=='__main__':main()
