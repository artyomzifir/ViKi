"""Post-hoc RQ3 plot atlas. Reads saved artifacts; never runs IK.

Table overlap is a separate geometric compatibility measurement. The original
acceptance and kinematic flags remain byte-for-byte unchanged in the source.
"""
import csv
import html
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, SymLogNorm
import numpy as np

from .storage import digest, write_csv, write_json
from .rq3_config import ROOT, local_path

ARMS = ('ur10', 'iiwa14')
METHODS = ('B1', 'B2', 'B3', 'B4')
COLORS = {'B1':'#2471a3', 'B2':'#169c83', 'B3':'#df861d', 'B4':'#8753ad'}
NAMES = {'B1':'B1: последовательная', 'B2':'B2: B1 + SG',
         'B3':'B3: пакетная без геометрии', 'B4':'B4: пакетная с геометрией'}
DCT = ('position_mm','orientation_deg','reference','vi_reference','smoothness','solver')
NUM = ('position_rmse_mm','orientation_rmse_deg','jerk_rms','solve_seconds','minimum_floor_m',
       'minimum_joint_rad','minimum_velocity_rad_s','kinematic_frame_fraction','frames',
       'floor_violating_frames','joint_violating_frames','velocity_segments','velocity_valid_segments')


def balanced(rows, fn):
    """One value per episode, then equal participant weights."""
    people = defaultdict(list)
    for r in rows:
        value = fn(r)
        if value is not None and np.isfinite(value):
            people[r['episode'].split('-')[0]].append(float(value))
    return float(np.mean([np.mean(v) for v in people.values()])) if people else np.nan


def axis_rms(row, name):
    v = np.asarray(row['smoothness'][name + '_rms_per_axis'], float)
    return float(np.sqrt(np.mean(v*v)))


def frame_metrics(arrays, policy):
    """Keep table depth and numerical constraints as separate measurements."""
    joint, collision, velocity = (arrays[k] for k in ('joint_margin_rad','collision_margin_m','velocity_margin_rad_s'))
    segment = np.isfinite(velocity) & (velocity >= -policy['velocity_epsilon_rad_s'])
    numerical = np.isfinite(joint) & np.isfinite(collision)
    numerical &= (joint >= -policy['joint_epsilon_rad']) & (collision >= -policy['geometry_epsilon_m'])
    numerical[:-1] &= segment; numerical[1:] &= segment
    floor = arrays['floor_margin_m']
    original = numerical & np.isfinite(floor) & (floor >= -policy['geometry_epsilon_m'])
    depth = np.maximum(-floor, 0.) * 1000
    return dict(numerical_without_table_fraction=float(numerical.mean()),
        numerical_without_table_episode=bool(numerical.all()),
        original_kinematic_fraction=float(original.mean()),
        table_depth_max_mm=float(depth.max()),
        table_deeper_1mm_percent=float(np.mean(depth > 1.) * 100),
        table_deeper_01mm_percent=float(np.mean(depth > .1) * 100),
        speed_excess_max_rad_s=float(np.maximum(-velocity,0).max()),
        speed_violating_percent=float(np.mean(~segment) * 100),
        joint_excess_max_rad=float(np.maximum(-joint,0).max()),
        collision_violating_frames=int((collision < -policy['geometry_epsilon_m']).sum()))


def load(report, root=ROOT):
    meta = json.loads((report/'manifest.json').read_text())
    for name, sha in meta['files'].items():
        if digest(report/name) != sha:
            raise ValueError(f'changed source report file: {name}')
    policy = json.loads((report/'acceptance-policy.json').read_text())
    with (report/'results.csv').open() as f:
        requests = list(csv.DictReader(f))
    rows, checks = [], {}
    fields = ('floor_margin_m','joint_margin_rad','collision_margin_m','velocity_margin_rad_s',
              'position_mm','orientation_deg','vi_reference_position_mm','vi_reference_orientation_deg')
    for source in requests:
        if source['status'] != 'complete':
            continue
        r = dict(source)
        for k in DCT: r[k] = json.loads(source[k])
        for k in NUM: r[k] = float(source[k])
        for k in ('kinematic_valid','accuracy_pass','episode_accepted','solver_converged'):
            r[k] = source[k] == 'True'
        path = local_path(r['checks_path'], root)
        manifest_path = root/r['output']/'manifest.json'
        if digest(manifest_path) != r['manifest_sha256']:
            raise ValueError('changed condition manifest')
        manifest = json.loads(manifest_path.read_text())
        if digest(path) != manifest['artifact_outputs'][str(path.relative_to(root))]:
            raise ValueError('changed frame checks')
        with np.load(path, allow_pickle=False) as a:
            arrays = {k:a[k].copy() for k in fields}
        r.update(frame_metrics(arrays, policy))
        if abs(r['original_kinematic_fraction'] - r['kinematic_frame_fraction']) > 1e-12:
            raise ValueError('frame audit differs from archived kinematic score')
        if int((arrays['floor_margin_m'] < -policy['geometry_epsilon_m']).sum()) != r['floor_violating_frames']:
            raise ValueError('table frame audit differs')
        checks[r['key']] = arrays
        rows.append(r)
    return requests, rows, checks, policy


def distributions(ax, rows, fn, methods=METHODS, logarithmic=False):
    for i, method in enumerate(methods):
        sub = [r for r in rows if r['method']==method]
        if not sub: continue
        ax.bar(i, balanced(sub, fn), width=.55, color=COLORS[method], alpha=.22)
        # Deterministic paired episode points: five subject_1, four subject_2.
        for j,r in enumerate(sorted(sub,key=lambda r:r['episode'])):
            x=i + (j-(len(sub)-1)/2)*.035
            ax.scatter(x, fn(r), s=27, marker='o' if r['episode'].startswith('subject_1-') else '^',
                       color=COLORS[method], alpha=.85, zorder=3)
        mean=balanced(sub,fn)
        ax.plot([i-.23,i+.23],[mean,mean],color='#17202a',lw=2,zorder=4)
    ax.set_xticks(range(len(methods)),methods)
    if logarithmic: ax.set_yscale('log')
    ax.grid(axis='y',alpha=.18,zorder=0)


class Atlas:
    def __init__(self,out):
        self.out=out; self.pages=[]
    def save(self,fig,slug,title,caption,group):
        fig.suptitle(title,fontsize=15,fontweight='bold',y=.99)
        fig.text(.5,.015,'D9: 9 эпизодов, 2 участника. Точки - эпизоды; чёрная черта - среднее по участникам.',
                 ha='center',fontsize=8,color='#52606d')
        fig.tight_layout(rect=(0,.045,1,.95),pad=1.5)
        fig.savefig(self.out/(slug+'.png'),dpi=180,facecolor='white')
        fig.savefig(self.out/(slug+'.svg'),facecolor='white')
        plt.close(fig)
        self.pages.append(dict(slug=slug,title=title,caption=caption,group=group))


def heat(ax, values, labels, norm, cmap='RdBu_r', units=''):
    a=np.asarray(values,float); masked=np.ma.masked_invalid(a)
    cm=plt.get_cmap(cmap).copy();cm.set_bad('#eef1f4')
    im=ax.imshow(masked,cmap=cm,norm=norm,aspect='auto')
    ax.set_xticks(range(len(labels)),labels)
    ax.set_yticks(range(4),METHODS)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            if np.isfinite(a[y,x]):
                value=a[y,x]
                s=f'{value:+.1f}' if units=='delta' else f'{value:.2g}'
                dark = abs(norm(value)-.5)>.34 if cmap=='RdBu_r' else norm(value)>.65
                ax.text(x,y,s,ha='center',va='center',fontsize=9,
                        color='white' if dark else '#15202b')
            else: ax.text(x,y,'-',ha='center',va='center',color='#8a949e')
    return im


def render(report, out, *, root=ROOT):
    report=Path(report).resolve();out=Path(out).resolve()
    if out.exists():raise ValueError('select a fresh plot output directory')
    out.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.unicode_minus':False,'svg.fonttype':'none','savefig.bbox':None})
    requests,rows,checks,policy=load(report,root)
    if len(requests)!=468 or len(rows)!=449:raise ValueError('this atlas expects the completed D9 v1 report')
    c0=[r for r in rows if r['ablation']=='C0']
    if any(len([r for r in c0 if r['arm']==arm and r['method']==m])!=9 for arm in ARMS for m in METHODS):
        raise ValueError('C0 must use all nine paired episodes')
    lookup={(r['episode'],r['arm'],r['method'],r['ablation']):r for r in rows}
    with (report/'groups.csv').open() as stream:
        for expected in csv.DictReader(stream):
            sub=[r for r in rows if (r['arm'],r['method'],r['ablation'])==
                 (expected['arm'],expected['method'],expected['ablation'])]
            for field, column in [('position_rmse_mm','position_mm'),('orientation_rmse_deg','orientation_deg')]:
                if abs(balanced(sub,lambda r,k=field:r[k])-float(expected[column]))>1e-10:
                    raise ValueError('participant aggregation differs from archived group results')
    atlas=Atlas(out)

    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for i,arm in enumerate(ARMS):
        subset=[r for r in c0 if r['arm']==arm]
        for j,(fn,label) in enumerate([(lambda r:r['position_rmse_mm'],'Положение: RMSE (мм)'),(lambda r:r['orientation_rmse_deg'],'Ориентация: RMSE (град.)')]):
            distributions(axes[i,j],subset,fn);axes[i,j].set_ylabel(label);axes[i,j].set_title(arm.upper())
    atlas.save(fig,'01_accuracy_c0','Точность отслеживания входной цели ViKi: C0',
        'Показаны все девять эпизодов каждой руки. Это Q-V: FK против собственной цели, не физически измеренная точность робота. Кружки - subject_1; треугольники - subject_2.', 'Основное')

    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,arm in enumerate(ARMS):
        subset=[r for r in c0 if r['arm']==arm]
        for j,(name,label) in enumerate([('velocity','Скорость (рад/с)'),('acceleration','Ускорение (рад/с²)'),('jerk','Рывок (рад/с³)')]):
            distributions(axes[i,j],subset,lambda r,n=name:axis_rms(r,n),logarithmic=True)
            axes[i,j].set_title(arm.upper()+' / '+label);axes[i,j].set_ylabel('RMS по активным осям; лог. шкала')
    atlas.save(fig,'02_smoothness_c0','Динамика суставных команд: скорость, ускорение, рывок',
        'Использован RMS в пересчёте на ось: RMS нормы вектора делится на sqrt(числа осей). Одинаковая размерность сравнения для 6- и 7-осевых моделей. Обратите внимание на логарифмические шкалы.', 'Основное')

    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for j,key in enumerate(('position_rmse_mm','orientation_rmse_deg')):
        for arm,marker in [('ur10','o'),('iiwa14','^')]:
            for m in METHODS:
                sub=[r for r in rows if r['arm']==arm and r['method']==m]
                axes[j].scatter([axis_rms(r,'jerk') for r in sub],[r[key] for r in sub],
                    marker=marker,color=COLORS[m],s=22,alpha=.55,label=f'{arm} / {m}')
        axes[j].set_xscale('log');axes[j].set_xlabel('Рывок: RMS на ось (рад/с³), лог. шкала')
        axes[j].set_ylabel('RMSE позиции (мм)' if j==0 else 'RMSE ориентации (град.)');axes[j].grid(alpha=.16)
    axes[1].legend(fontsize=8,ncol=2,loc='upper right')
    atlas.save(fig,'03_tradeoff_all','Точность и плавность: все 449 численных результатов',
        'Каждая точка - эпизод × рука × B/C. 19 отказов C7 не имеют координат и показаны отдельно в вычислительных статусах. Эти 449 точек не являются независимой выборкой участников.', 'Основное')

    paired=[]
    fig,axes=plt.subplots(2,2,figsize=(15,8))
    for i,arm in enumerate(ARMS):
        for j,(name,limit,lin) in enumerate([('position_rmse_mm',18,1),('orientation_rmse_deg',130,2)]):
            values=np.full((4,7),np.nan); notes={}
            for y,m in enumerate(METHODS):
                for x,c in enumerate([f'C{k}' for k in range(1,8)]):
                    sub=[r for r in rows if (r['arm'],r['method'],r['ablation'])==(arm,m,c)]
                    pairs=[r|{'delta':r[name]-lookup[(r['episode'],arm,m,'C0')][name]} for r in sub]
                    if pairs:
                        values[y,x]=balanced(pairs,lambda r:r['delta']);notes[y,x]=len(pairs)
                        paired.append(dict(arm=arm,method=m,ablation=c,metric=name,delta=values[y,x],pairs=len(pairs),requested=9))
            im=heat(axes[i,j],values,[f'C{k}' for k in range(1,8)],SymLogNorm(linthresh=lin,vmin=-limit,vmax=limit),units='delta')
            for (y,x),n in notes.items():
                if n<9:axes[i,j].text(x,y+.32,f'n={n}/9',ha='center',fontsize=7,color='#303030')
            axes[i,j].set_title(arm.upper()+(' / положение (мм)' if j==0 else ' / ориентация (град.)'))
            fig.colorbar(im,ax=axes[i,j],shrink=.8,label='Абляция минус C0; меньше лучше')
    atlas.save(fig,'04_ablation_accuracy','Парные изменения точности относительно C0',
        'Сначала разность внутри одного эпизода, затем среднее по участникам. Синий - ошибка уменьшилась, красный - выросла. Цветовая шкала симметрично-логарифмическая. Серое поле - неприменимый вариант. C7 содержит только выжившие пары; их число подписано.', 'Абляции')

    fig,axes=plt.subplots(1,2,figsize=(15,5.6))
    for i,arm in enumerate(ARMS):
        values=np.full((4,7),np.nan); ratios={}
        for y,m in enumerate(METHODS):
            for x,c in enumerate([f'C{k}' for k in range(1,8)]):
                sub=[r for r in rows if (r['arm'],r['method'],r['ablation'])==(arm,m,c)]
                pairs=[r|{'ratio':axis_rms(r,'jerk')/axis_rms(lookup[(r['episode'],arm,m,'C0')],'jerk')} for r in sub]
                if pairs:
                    ratio=balanced(pairs,lambda r:r['ratio']);values[y,x]=np.log10(ratio);ratios[y,x]=(ratio,len(pairs))
        im=heat(axes[i],values,[f'C{k}' for k in range(1,8)],TwoSlopeNorm(vmin=-1.2,vcenter=0,vmax=3),units='none')
        for text in list(axes[i].texts):text.remove()
        for (y,x),(ratio,n) in ratios.items():
            axes[i].text(x,y,f'{ratio:.2g}x'+(f'\n{n}/9' if n<9 else ''),ha='center',va='center',fontsize=9,
                         color='white' if values[y,x]>2 else '#17202a')
        axes[i].set_title(arm.upper());fig.colorbar(im,ax=axes[i],shrink=.8,label='log10 отношения к C0')
    atlas.save(fig,'05_ablation_jerk','Как абляции меняют рывок суставов',
        'В клетках указано отношение RMS рывка к своему C0 на одинаковых эпизодах. Меньше 1x - более плавно. Снижение ошибки в C7 сопровождается ростом рывка на сотни раз. Для C7 видна неполная опора.', 'Абляции')

    fig,axes=plt.subplots(2,2,figsize=(14,8))
    for i,arm in enumerate(ARMS):
        sub=[r for r in c0 if r['arm']==arm]
        for j,(fn,label,symlog) in enumerate([(lambda r:r['table_depth_max_mm'],'Максимальная глубина за эпизод (мм)',True),(lambda r:r['table_deeper_1mm_percent'],'Кадры с глубиной более 1 мм (%)',False)]):
            distributions(axes[i,j],sub,fn);axes[i,j].set_title(arm.upper());axes[i,j].set_ylabel(label)
            if symlog:axes[i,j].set_yscale('symlog',linthresh=.1)
    atlas.save(fig,'06_table_compatibility','Стол отдельно: геометрическая цена переноса человеческого движения',
        'Пересечение с принятой плоскостью стола - показатель совместимости исходного движения и геометрии робота. Человеческая рука может лежать на столе, а робот иметь значительно больший объём. Этот график не объявляет пересечение программной ошибкой. Порог 1 мм используется только для описательной доли кадров; исходные допуски не менялись.', 'Геометрия')

    fig,axes=plt.subplots(2,2,figsize=(15,8))
    for i,arm in enumerate(ARMS):
        for j,(key,label) in enumerate([('speed_violating_percent','Сегменты с превышением скорости (%)'),('speed_excess_max_rad_s','Максимальное превышение (рад/с)')]):
            a=np.full((4,8),np.nan)
            for y,m in enumerate(METHODS):
                for x,c in enumerate([f'C{k}' for k in range(8)]):
                    sub=[r for r in rows if (r['arm'],r['method'],r['ablation'])==(arm,m,c)]
                    if sub:a[y,x]=balanced(sub,lambda r,k=key:r[k])
            im=heat(axes[i,j],a,[f'C{k}' for k in range(8)],SymLogNorm(linthresh=.01 if j==0 else .001,vmin=0,vmax=max(np.nanmax(a),.02)),cmap='YlOrRd')
            axes[i,j].set_title(arm.upper()+' / '+label);fig.colorbar(im,ax=axes[i,j],shrink=.8)
    atlas.save(fig,'07_speed_constraints','Численные ограничения: скорость без смешивания со столом',
        'Здесь оценивается фактическая скорость сохранённых команд по исходным часам. Стол не участвует в этой метрике. Средние максимумов относятся к эпизодам; неуспешные C7-команды отсутствуют. B1 и пакетные варианты имеют разные пути внутреннего численного контроля.', 'Ограничения')

    fig,axes=plt.subplots(1,2,figsize=(15,5.6))
    for i,arm in enumerate(ARMS):
        a=np.full((4,8),np.nan);nvals={}
        for y,m in enumerate(METHODS):
            for x,c in enumerate([f'C{k}' for k in range(8)]):
                req=[r for r in requests if (r['arm'],r['method'],r['ablation'])==(arm,m,c)]
                if req:
                    n=sum(r['status']=='complete' for r in req);a[y,x]=n/len(req);nvals[y,x]=(n,len(req))
        im=heat(axes[i],a,[f'C{k}' for k in range(8)],TwoSlopeNorm(vmin=-.001,vcenter=.5,vmax=1),cmap='Blues')
        for text in list(axes[i].texts):text.remove()
        for (y,x),(n,total) in nvals.items():axes[i].text(x,y,f'{n}/{total}',ha='center',va='center',color='white' if n/total>.65 else '#17202a')
        axes[i].set_title(arm.upper())
    atlas.save(fig,'08_computation_status','Какие расчёты вернули численный результат',
        'Знаменатели включают все 468 запросов. 19 отказов находятся в C7: UR10 B3/B4 по 6; iiwa14 B3 - 3, B4 - 4. Это вычислительные статусы, не доля успешных манипуляций и не оценка допустимости. В B1 нарушение может дойти до внешней проверки, тогда как пакетная QP выбрасывает исключение раньше.', 'Статусы')

    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for i,arm in enumerate(ARMS):
        sub=[r for r in c0 if r['arm']==arm and r['method']!='B2']
        distributions(axes[i,0],sub,lambda r:r['solve_seconds'],methods=('B1','B3','B4'),logarithmic=True)
        distributions(axes[i,1],sub,lambda r:r['solver']['peak_rss_mb'],methods=('B1','B3','B4'))
        axes[i,0].set_ylabel('Wall time уникального расчёта (с), лог. шкала')
        axes[i,1].set_ylabel('Пиковый RSS процесса (МБ)')
        for ax in axes[i]:ax.set_title(arm.upper());ax.set_xticks(range(3),['B1+B2','B3','B4'])
    atlas.save(fig,'09_resources','Время и память C0',
        'B1/B2 используют общий расчёт, поэтому время не посчитано дважды. Показан сохранённый solve_seconds с загрузкой/проверкой внутри адаптера; это wall time, не сумма CPU-времени ядер и не полный wall time очереди. RSS - пиковая память процесса. Прогон всей D9 занял 4 ч 58 мин на 10 воркерах.', 'Ресурсы')

    fig,axes=plt.subplots(2,2,figsize=(14,8))
    for i,arm in enumerate(ARMS):
        sub=[r for r in c0 if r['arm']==arm]
        for j,key in enumerate(('position_mm','orientation_deg')):
            for k,m in enumerate(METHODS):
                group=[r for r in sub if r['method']==m]
                own=balanced(group,lambda r,kk=key:r[kk]['rmse'])
                ref=balanced(group,lambda r,kk=key:r['reference'][kk]['rmse'])
                axes[i,j].bar(k-.17,own,.34,color='#2471a3',label='Q-V: своя цель' if k==0 else None)
                axes[i,j].bar(k+.17,ref,.34,color='#df861d',label='Q-G: HO-Cap' if k==0 else None)
            input_error=balanced([r for r in sub if r['method']=='B1'],lambda r,kk=key:r['vi_reference'][kk]['rmse'])
            axes[i,j].axhline(input_error,ls='--',color='#333',label='V-G: вход ViKi')
            axes[i,j].set_xticks(range(4),METHODS);axes[i,j].set_ylabel('RMSE (мм)' if j==0 else 'RMSE (град.)');axes[i,j].set_title(arm.upper());axes[i,j].legend(fontsize=8);axes[i,j].grid(axis='y',alpha=.16)
    atlas.save(fig,'10_reference_errors','Три измерения ошибки: вход, отслеживание, HO-Cap',
        'V - ViKi, G - референс HO-Cap, Q - FK команд. Эти ошибки не складываются. График использует уже сохранённые P2-результаты; формальное сравнение P1/P2 в RQ3.4 ещё не выполнено и причинный вклад восприятия здесь не выделен.', 'Основное')

    # Time-series of a documented nontrivial orientation failure.
    episode='subject_1-20231025_170650';arm='ur10'
    fig,axes=plt.subplots(2,1,figsize=(14,8),sharex=True)
    for m,c,label,color,ls in [(m,'C0',m,COLORS[m],'-') for m in METHODS]+[('B4','C3','B4/C3: без home','#222','--')]:
        r=lookup[episode,arm,m,c];a=checks[r['key']]
        with np.load(local_path(r['checks_path'],root).parent/'arm.npz',allow_pickle=False) as saved:
            t=(saved['timestamps']-saved['timestamps'][0])/1e6
        axes[0].plot(t,a['position_mm'],lw=1.0,label=label,color=color,ls=ls)
        axes[1].plot(t,a['orientation_deg'],lw=1.0,label=label,color=color,ls=ls)
    for ax in axes:ax.axvline(115*.033333,color='#c0392b',ls=':',lw=1);ax.grid(alpha=.15);ax.legend(ncol=5,fontsize=8)
    axes[0].set_ylabel('Ошибка позиции Q-V (мм)');axes[1].set_ylabel('Ошибка ориентации Q-V (град.)');axes[1].set_xlabel('Время исходной записи (с)')
    atlas.save(fig,'11_orientation_case','UR10: локальный провал ориентации и влияние home',
        'subject_1-20231025_170650, вся запись. Красная вертикаль - кадр 115: B4/C0 179,22°, B4/C3 24,11°. Ошибка входа относительно HO-Cap в этом кадре 9,43°. Это специально выбранный диагностический случай, а не средний результат D9.', 'Примеры')

    worst=max((r for r in c0 if r['arm']=='ur10' and r['method']=='B3'),key=lambda r:r['table_depth_max_mm']);episode=worst['episode']
    fig,axes=plt.subplots(2,2,figsize=(15,8))
    probes=[]
    for i,arm in enumerate(ARMS):
        for m in ('B1','B3','B4'):
            r=lookup[episode,arm,m,'C0'];a=checks[r['key']]
            path=local_path(r['checks_path'],root).parent/'arm.npz'
            with np.load(path,allow_pickle=False) as saved:
                times=(saved['timestamps']-saved['timestamps'][0])/1e6
                target_z=saved['target_position'][:,2]*1000
            axes[i,0].plot(times,a['floor_margin_m']*1000,lw=1,color=COLORS[m],label=m+': нижняя точка робота')
            axes[i,1].plot(times,a['position_mm'],lw=1,color=COLORS[m],label=m)
            if m=='B3':
                axes[i,0].plot(times,target_z,lw=1,ls='--',color='#555',label='Цель запястья: z')
                probes.append(dict(episode=episode,arm=arm,method=m,key=r['key'],frame=int(np.argmin(a['floor_margin_m'])),minimum_z_mm=float(a['floor_margin_m'].min()*1000)))
        axes[i,0].axhline(0,color='#17202a',lw=1);axes[i,0].set_ylabel(arm.upper()+': z над плоскостью (мм)')
        axes[i,1].set_ylabel(arm.upper()+': ошибка Q-V (мм)')
        for ax in axes[i]:ax.grid(alpha=.15);ax.set_xlabel('Время (с)');ax.legend(fontsize=8)
    atlas.save(fig,'12_table_case','Запястье и объём манипулятора относительно плоскости стола',
        f'{episode}. Выбран эпизод с наибольшим пересечением UR10/B3/C0. База имеет z=0 и поворот только вокруг z, поэтому z цели уже совпадает с вертикалью модели стола. Геометрия робота толще человеческой руки; график показывает её нижнюю точку отдельно от цели запястья.', 'Геометрия')

    worst=max((r for r in c0 if r['arm']=='ur10' and r['method']=='B2'),key=lambda r:r['speed_excess_max_rad_s']);episode=worst['episode']
    fig,axes=plt.subplots(3,2,figsize=(14,10),sharex=True)
    geom=json.loads(local_path(json.loads((report/'protocol.json').read_text())['source_geometry'],root).read_text())['models']['ur10']
    limits=np.asarray(geom['velocity_limit_rad_s'])
    for m in ('B1','B2','B4'):
        r=lookup[episode,'ur10',m,'C0']
        with np.load(local_path(r['checks_path'],root).parent/'arm.npz',allow_pickle=False) as a:
            t=(a['timestamps']-a['timestamps'][0])/1e6;v=np.diff(a['q'],axis=0)/np.diff(t)[:,None];mid=(t[1:]+t[:-1])/2
        for k,ax in enumerate(axes.flat):ax.plot(mid,v[:,k],color=COLORS[m],lw=.8,alpha=.85,label=m)
    for k,ax in enumerate(axes.flat):
        ax.axhline(limits[k],color='#555',ls='--',lw=.8);ax.axhline(-limits[k],color='#555',ls='--',lw=.8)
        ax.set_title('Ось '+str(k+1));ax.set_ylabel('Скорость (рад/с)');ax.set_xlabel('Время (с)');ax.grid(alpha=.15);ax.legend(fontsize=8)
    atlas.save(fig,'13_joint_velocity_case','Скорости всех шести осей: B1, SG и пакетная оптимизация',
        f'{episode}. Специально выбран наибольший скоростной остаток UR10/B2/C0. Пунктир - исходные ограничения скорости из модели. Траектории и время не изменялись.', 'Примеры')

    # All supplemental numeric observations remain separate from archived acceptance flags.
    write_csv(out/'plot-data.csv',[{k:r[k] for k in ('key','episode','arm','method','ablation','position_rmse_mm','orientation_rmse_deg','source_coverage','table_depth_max_mm','table_deeper_1mm_percent','speed_excess_max_rad_s','speed_violating_percent','numerical_without_table_fraction','numerical_without_table_episode','original_kinematic_fraction')} for r in rows])
    write_csv(out/'paired-plot-data.csv',paired)
    write_json(out/'table-probe-requests.json',probes)
    write_json(out/'pages.json',atlas.pages)
    write_json(out/'provenance.json',dict(schema='viki_rq3_plot_atlas_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        source_report=str(report.relative_to(root)),source_results_sha256=digest(report/'results.csv'),source_manifest_sha256=digest(report/'manifest.json'),
        requested=len(requests),numerical_results=len(rows),failed=len(requests)-len(rows),episodes=9,participants=2,IK_executed=False,
        interpretation='table overlap shown independently as geometric compatibility; original flags and source results unchanged',
        frame_audit='all 449 archived kinematic fractions and floor counts reproduced from saved checks',
        plot_script_sha256=digest(Path(__file__)),files={p.name:digest(p) for p in out.iterdir() if p.is_file()}))
    gallery(out,atlas.pages)
    return dict(out=str(out),figures=len(atlas.pages),source_results=len(rows),failed=len(requests)-len(rows))


def gallery(out,pages):
    sections=[]
    for i,p in enumerate(pages,1):
        sections.append(f'<section data-group="{html.escape(p["group"])}"><h2>{i:02d}. {html.escape(p["title"])}</h2><p>{html.escape(p["caption"])}</p><a href="{p["slug"]}.png"><img loading="lazy" src="{p["slug"]}.png" alt="{html.escape(p["title"])}"></a><p><a href="{p["slug"]}.svg">SVG</a> · <a href="{p["slug"]}.png">PNG</a></p></section>')
    groups=['Все']+list(dict.fromkeys(p['group'] for p in pages))
    buttons=''.join(f'<button onclick="pick(this,\'{g}\')">{g}</button>' for g in groups)
    page='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RQ3 D9 - атлас результатов</title><style>body{margin:0;background:#f4f6f8;color:#182330;font:16px/1.6 system-ui}main{max-width:1250px;margin:auto;padding:28px}h1{font-size:32px;line-height:1.2}nav{position:sticky;top:0;padding:12px;background:#f4f6f8eF;backdrop-filter:blur(8px);z-index:2}button{border:1px solid #ccd4dc;background:white;border-radius:20px;padding:8px 14px;margin:3px;cursor:pointer}button:focus{outline:2px solid #2471a3}section{background:white;border:1px solid #e0e5ea;border-radius:12px;margin:24px 0;padding:22px}img{width:100%;height:auto}p{max-width:1100px}a{color:#17659a}.scope{padding:18px;border-left:4px solid #2471a3;background:white}h2{font-size:23px}</style><main><h1>RQ3 / D9: результаты переноса движения</h1><p class="scope">468 запросов, 449 численных результатов, 19 отказов. Девять эпизодов, два участника. Новая IK не запускалась. Стол показан отдельно как геометрический компромисс; исходные оценки сохранены. E19 и P1/P2 ещё не выполнены.</p><p><a href="RQ3-D9-atlas.pdf">PDF-атлас</a> · <a href="plot-data.csv">Численные данные графиков</a> · <a href="paired-plot-data.csv">Парные эффекты</a></p><nav>BUTTONS</nav>SECTIONS</main><script>function pick(b,g){document.querySelectorAll('section').forEach(s=>s.hidden=g!=='Все'&&s.dataset.group!==g);document.querySelectorAll('button').forEach(x=>x.style.background=x===b?'#dcebf7':'white');}</script></html>'''
    (out/'index.html').write_text(page.replace('BUTTONS',buttons).replace('SECTIONS',''.join(sections)))
