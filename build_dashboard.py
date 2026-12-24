"""Собирает интерактивный дашборд dashboard.html из результатов ноутбука TOBD_02_analiz.ipynb.

Запуск: python build_dashboard.py (рядом с папкой data).
Данные встраиваются в страницу, поэтому она открывается без интернета.
"""
import json
from pathlib import Path

import pandas as pd

METHODS = ['Пороги', 'EWMA', 'Махаланобис', 'MEWMA', 'Isolation Forest', 'Автоэнкодер', 'Half-Space Trees']
LIVE_SENSORS = ['vibration', 'skim_fat', 'motor_current', 'rpm', 'feed_flow', 'feed_temp']
LIVE = [('normal', 'исправная машина'), ('sludge_overfill', 'переполнение шлама'), ('imbalance', 'дисбаланс барабана'),
        ('cold_feed', 'холодное молоко'), ('flow_surge', 'скачок подачи'), ('speed_drop', 'падение оборотов'),
        ('sensor_stuck', 'завис датчик жира'), ('bearing_wear', 'износ подшипника')]
TRAIN_SESSIONS = 24


def clean(value):
    """Пропуски и числа numpy -> типы, понятные JSON."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, 'item') else value


def live_shifts(win):
    """Смены для проигрывания: по одной на сценарий, у износа - ранняя тревога и последняя смена."""
    shifts = []
    for kind, title in LIVE:
        if kind == 'normal':
            bad = set(win.loc[win['label'] != 'normal', 'session'])
            ids = [next(s for s in win['session'].unique() if s >= TRAIN_SESSIONS and s not in bad)]
        else:
            ids = sorted(win.loc[win['label'] == kind, 'session'].unique())
            ids = [ids[29], ids[-1]] if kind == 'bearing_wear' and len(ids) >= 30 else ids[:1]
        for n, s in enumerate(ids):
            g = win[win['session'] == s].reset_index(drop=True)
            hit = g.index[g['label'] == kind] if kind not in ('normal', 'sensor_stuck') else []
            name = title + (f', смена {30 if n == 0 else 40}' if kind == 'bearing_wear' and len(ids) > 1 else '')
            shifts.append({'kind': kind, 'name': name, 'n': len(g),
                           'from': int(hit[0]) if len(hit) else None, 'to': int(hit[-1]) if len(hit) else None,
                           'x': {c: [round(float(v), 4) for v in g[c]] for c in LIVE_SENSORS},
                           'a': {m: g[f'alarm_{m}'].astype(int).tolist() for m in METHODS}})
    return shifts


def collect(root):
    res = Path(root) / 'results'
    table = lambda name, **kw: pd.read_csv(res / f'{name}.csv', encoding='utf-8-sig', **kw)
    win = pd.read_parquet(res / 'windows.parquet')
    base = win[win['session'] < TRAIN_SESSIONS]
    wear = win[win['label'] == 'bearing_wear']
    by_shift = wear.groupby(wear['session'] - wear['session'].min() + 1)[['vibration', 'skim_fat']].mean()
    trials, hyp, lead = table('weak_trials'), table('hypothesis'), table('wear_lead')
    speed, storage, weak = table('speed'), table('storage', index_col=0), table('weak_faults', index_col=0)
    sig = table('signature', index_col=0)
    data = {
        'made': f"{pd.Timestamp.fromtimestamp((res / 'windows.parquet').stat().st_mtime):%d.%m.%Y %H:%M}",
        'methods': METHODS,
        'trials': [{'k': r['сценарий'], 'f': r['сила'], 'd': {m: int(r[m]) for m in METHODS}} for _, r in trials.iterrows()],
        'weakfa': {m: float(weak.loc[m, 'ложных в сутки на новых данных']) for m in METHODS},
        'hypothesis': [{'pair': r['пара'], 'single': r['порознь, %'], 'joint': r['вместе, %'],
                        'p': r['p (обнаружение), Холм']} for _, r in hyp.iterrows()],
        'lead': [{'m': r['метод'], 'first': clean(r['устойчивая тревога, смена']), 'margin': clean(r['запас, смен'])}
                 for _, r in lead.iterrows()],
        'wear': [{'s': int(i), 'vib': round(r['vibration'], 3), 'skim': round(r['skim_fat'], 5)} for i, r in by_shift.iterrows()],
        'signature': {'rows': sig.index.tolist(), 'cols': sig.columns.tolist(), 'v': sig.round(2).to_numpy().tolist()},
        'speed': [{'m': r['метод'], 'fit': r['обучение, с'], 'med': r['окно, мс (медиана)'], 'p95': r['окно, мс (95 %)']}
                  for _, r in speed.iterrows()],
        'storage': [{'m': i, 'w': r['запись, с'], 'q': r['запрос, мс (медиана из 5)'], 'mb': r['размер, МБ']}
                    for i, r in storage.iterrows()],
        'norm': {c: [float(base[c].mean()), float(base[c].std())] for c in LIVE_SENSORS},
        'sens': None, 'live': live_shifts(win), 'recalls': [], 'metro': [], 'fails': [], 'tape': None}
    if (res / 'sensitivity.csv').exists():
        spare = table('sensitivity')['запас, смен']
        data['sens'] = [float(spare.min()), float(spare.max())]
    if (res / 'recalls.csv').exists():
        data['recalls'] = [{'y': int(r['report_date']), 'c': r['category'], 'n': int(r['n'])} for _, r in table('recalls').iterrows()]
    if (res / 'metro_quality.csv').exists() and (res / 'metro_tape.csv').exists():
        q, tape = table('metro_quality'), table('metro_tape')
        data['metro'] = [{'m': r['метод'], 'hit': int(r['найдено аварий'].split()[0]), 'of': int(r['найдено аварий'].split()[-1]),
                          'fa': r['ложных тревог в неделю'], 'share': r['доля времени в ложной тревоге, %'],
                          'chance': r['вероятность случайного совпадения']} for _, r in q.iterrows()]
        data['tape'] = {'t': tape['timestamp'].str.replace(' ', 'T').tolist(), 'current': tape['current'].round(2).tolist(),
                        'a': {m: tape[m].round(2).tolist() for m in METHODS}}
        fails = pd.read_parquet(Path(root) / 'parquet' / 'metro_failures.parquet')
        data['fails'] = [[a.isoformat(), b.isoformat()] for a, b in zip(fails['start'], fails['end'])]
    return data


def build(root='data', out='dashboard.html'):
    text = json.dumps(collect(root), ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    Path(out).write_text(TEMPLATE.replace('/*DATA*/', text), encoding='utf-8')
    return str(Path(out).resolve())


TEMPLATE = r'''<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Сепаратор ОСЦП-1: аномалии в потоке датчиков</title>
<style>
:root{color-scheme:light;--page:#f5f5f3;--card:#fff;--ink:#191919;--ink2:#5f5f5f;--grid:#e6e6e3;--axis:#b9b9b4;--ghost:#c9c9c4;
--one:#257de0;--two:#f47230;--bad:#dc3c3d;--ok:#0a7d1b;--mid:#efefef;--band:#e9eef5;--seq:#cce3fd,#9dc8f7,#6aabf1,#338ced,#2370cd,#1757ac,#0e3d7e}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;--ink2:#a5a5a5;--grid:#2c2c2c;--axis:#555;--ghost:#4b4b4b;
--one:#338ced;--two:#e76624;--bad:#eb6263;--ok:#3fc455;--mid:#383838;--band:#20262e}}
:root[data-theme="dark"]{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;--ink2:#a5a5a5;--grid:#2c2c2c;--axis:#555;--ghost:#4b4b4b;--one:#338ced;--two:#e76624;--bad:#eb6263;--ok:#3fc455;--mid:#383838;--band:#20262e}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif}
main{max-width:1240px;margin:0 auto;padding:28px 20px 56px}
h1{font-size:30px;line-height:1.2;margin:0 0 6px;font-weight:650;text-wrap:balance}
h2{font-size:18px;line-height:1.3;margin:0 0 2px;font-weight:650;text-wrap:balance}
p{margin:0}.lead{color:var(--ink2);max-width:78ch}.sub{color:var(--ink2);font-size:14px;margin:0 0 12px;max-width:74ch}
.top{display:flex;justify-content:space-between;gap:20px;align-items:flex-start;margin-bottom:20px}
.tiles{display:grid;grid-template-columns:1.5fr 1fr 1fr 1fr;gap:14px;margin-bottom:18px}
.tile,.card{background:var(--card);border-radius:8px;padding:18px}
.tile .k{color:var(--ink2);font-size:14px}.tile .v{font-size:30px;line-height:1.2;font-weight:650;margin:4px 0}.tile .n{color:var(--ink2);font-size:14px}
.bar{position:sticky;top:0;z-index:5;background:var(--page);padding:10px 0;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin-bottom:8px}
label{font-size:14px;color:var(--ink2);display:inline-flex;gap:8px;align-items:center}
select,button{font:inherit;font-size:14px;color:var(--ink);background:var(--card);border:1px solid var(--axis);border-radius:6px;padding:6px 10px;min-height:34px}
button{cursor:pointer}button:hover,select:hover{border-color:var(--ink2)}:focus-visible{outline:2px solid var(--one);outline-offset:2px}
.key{display:inline-flex;gap:7px;align-items:center;font-size:14px}.key i{width:16px;height:3px;border-radius:2px;display:inline-block}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.wide{grid-column:1/-1}
.card{position:relative;min-width:0}.card>button.t{position:absolute;right:12px;top:12px;padding:3px 9px;min-height:28px;color:var(--ink2);border-color:var(--grid)}
.card h2{padding-right:96px}.plot{width:100%}.plot svg{display:block;width:100%;overflow:visible}
.say{margin-top:10px;font-size:14px}
svg text{fill:var(--ink2);font-size:12px}svg text.s{fill:var(--ink);font-weight:600}
table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid var(--grid)}th{color:var(--ink2);font-weight:500}
.scroll{overflow-x:auto;max-height:420px}
#tip{position:fixed;pointer-events:none;background:var(--card);color:var(--ink);border:1px solid var(--axis);border-radius:6px;padding:8px 10px;font-size:13px;max-width:290px;display:none;z-index:20;box-shadow:0 4px 14px rgb(0 0 0/.16)}
#tip b{font-weight:650}#tip div{display:flex;gap:7px;align-items:center}#tip i{width:12px;height:3px;border-radius:2px;flex:none}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px 18px}.panels h3{font-size:14px;margin:0;font-weight:500;color:var(--ink2);display:flex;justify-content:space-between}.panels h3 b{color:var(--ink);font-variant-numeric:tabular-nums}
.ctl{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:center;margin:4px 0 14px}.ctl input{flex:1;min-width:140px;accent-color:var(--one)}
.state{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px}.state div{flex:1;min-width:220px;border:1px solid var(--grid);border-radius:6px;padding:9px 12px;font-size:14px}.state .on{border-color:var(--bad)}.state .on b{color:var(--bad)}
footer{color:var(--ink2);font-size:14px;margin-top:26px;max-width:90ch}footer p+p{margin-top:8px}
@media (max-width:860px){.tiles{grid-template-columns:1fr 1fr}.grid,.panels{grid-template-columns:minmax(0,1fr)}.bar{position:static}h1{font-size:25px}}
@media (max-width:480px){.tiles{grid-template-columns:1fr}}
@media print{.bar,button{display:none}.card{break-inside:avoid}}
</style>
</head>
<body><main>
<div class="top"><div><h1>Аномалии в потоке датчиков сепаратора ОСЦП-1</h1>
<p class="lead">Проверяем, помогает ли совместный анализ датчиков находить неисправности лучше, чем пороги по каждому датчику отдельно. Поток сепаратора смоделирован, аварии компрессора MetroPT-3 настоящие.</p></div>
<button id="theme" type="button">Тема</button></div>
<div class="tiles" id="tiles"></div>
<div class="bar"><label>Пара методов <select id="pair"></select></label><label>Неисправность <select id="kind"></select></label><span id="keys" style="display:inline-flex;gap:16px;flex-wrap:wrap"></span></div>
<div class="grid">
<section class="card wide"><h2>Поток в реальном времени</h2><p class="sub">Одна смена, каждые 10 секунд процесса приходит новое окно. Серая полоса показывает обычный разброс исправной машины, ±3 сигмы.</p>
<div class="ctl"><label>Смена <select id="shift"></select></label><button id="play" type="button">Пуск</button><input id="pos" type="range" min="1" value="1" aria-label="Момент смены"><span id="clock"></span></div>
<div class="panels" id="live"></div><div class="state" id="state"></div></section>
<section class="card" id="c1"><h2>Кто находит больше слабых неисправностей</h2><p class="sub">Доля найденных событий при одной ложной тревоге в сутки. Оба метода видят одни и те же смены.</p></section>
<section class="card" id="c2"><h2>Насколько слабую неисправность видно</h2><p class="sub">Сила задана в долях максимальной, шкала логарифмическая. Серым показаны остальные методы.</p></section>
<section class="card" id="c3"><h2>Какой метод что замечает</h2><p class="sub">Доля найденных слабых неисправностей, %. Темнее значит больше.</p></section>
<section class="card" id="c4"><h2>Как неисправность отражается на датчиках</h2><p class="sub">Среднее отклонение от нормы в сигмах: красное выше, синее ниже. Цвет ограничен десятью сигмами.</p></section>
<section class="card wide" id="c5"><h2>Износ подшипника: успеваем ли до брака</h2><p class="sub">Средние за смену. Вертикальные линии отмечают первую смену, где тревога держалась больше половины времени.</p></section>
<section class="card wide" id="c6"><h2>Проверка на настоящих авариях компрессора</h2><p class="sub">MetroPT-3, февраль – август 2020 года. Полосы показывают тревоги каждого метода, красным выделены четыре аварии.</p></section>
<section class="card" id="c7"><h2>Аварии и ложные тревоги</h2><p class="sub">Реальный компрессор. Чем левее, тем меньше методу кажется.</p></section>
<section class="card" id="c8"><h2>Успевают ли методы в реальном времени</h2><p class="sub">95-й перцентиль обработки одного окна, мс, логарифмическая шкала. Новое окно приходит раз в 10 000 мс.</p></section>
<section class="card" id="c9"><h2>Где быстрее хранить поток</h2><p class="sub">Медианное время аналитического запроса, мс, логарифмическая шкала.</p></section>
<section class="card" id="c10"><h2>Чем грозит брак: отзывы молочной продукции</h2><p class="sub">Записи openFDA по годам и причинам. Рынок США, причины размечены по ключевым словам.</p></section>
</div>
<footer><p>Источники: MetroPT-3 (UCI), IMS Bearings (NASA), Eurostat apro_mk_colm, openFDA, паспорт ОСЦП-1 (zao-separator.ru), ГОСТ 31827–2012.</p>
<p>Ограничения: связь вибрации с жирностью обрата заложена в модель по литературе и результатом работы не является. Статистические выводы по слабым неисправностям относятся к модели. Реальных аварий всего четыре.</p><p id="made"></p></footer>
</main><div id="tip" role="status"></div>
<script id="data" type="application/json">/*DATA*/</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const KIND={bearing_wear:'износ подшипника',imbalance:'дисбаланс барабана',sludge_overfill:'переполнение шлама',cold_feed:'холодное молоко',flow_surge:'скачок подачи',speed_drop:'падение оборотов',sensor_stuck:'завис датчик жира',normal:'исправная машина'};
const num=(v,d=1)=>v==null||isNaN(v)?'нет':(Number(Number(v).toFixed(d))||0).toLocaleString('ru-RU',{maximumFractionDigits:d,minimumFractionDigits:0});
const PAIRS=[['Пороги','Махаланобис'],['EWMA','MEWMA'],['Пороги','Isolation Forest'],['Пороги','Автоэнкодер'],['Пороги','Half-Space Trees']];
const METHODS=D.methods;let pair=PAIRS[0],kind='все';
function el(t,a={},...k){const e=document.createElement(t);for(const x in a)x==='text'?e.textContent=a[x]:x.startsWith('on')?e.addEventListener(x.slice(2),a[x]):e.setAttribute(x,a[x]);e.append(...k);return e}
function S(t,a={},txt){const e=document.createElementNS(NS,t);for(const x in a)e.setAttribute(x,a[x]);if(txt!=null)e.textContent=txt;return e}
const tip=$('tip');
function showTip(ev,title,rows){tip.replaceChildren(el('b',{text:title}));for(const [v,l,c] of rows){const d=el('div');if(c){const i=el('i');i.style.background=c;d.append(i)}d.append(el('b',{text:v}),el('span',{text:l}));tip.append(d)}
tip.style.display='block';const r=ev.target.getBoundingClientRect(),x=ev.clientX||r.left+r.width/2,y=ev.clientY||r.top;tip.style.left=Math.max(6,Math.min(innerWidth-tip.offsetWidth-8,x+14))+'px';tip.style.top=Math.max(6,Math.min(innerHeight-tip.offsetHeight-8,y+14))+'px'}
const hide=()=>tip.style.display='none';
function hot(n,title,rows){n.setAttribute('tabindex','0');n.setAttribute('role','img');n.setAttribute('aria-label',title+': '+rows.map(r=>r[1]+' '+r[0]).join(', '));for(const e of['pointermove','focus'])n.addEventListener(e,ev=>showTip(ev,title,rows));for(const e of['pointerleave','blur'])n.addEventListener(e,hide)}
const open={};
function card(id,h,draw,table,say){const c=$(id);c.querySelectorAll('.plot,.scroll,.say,.t').forEach(x=>x.remove());
 const b=el('button',{class:'t',type:'button',text:open[id]?'График':'Таблица',onclick(){open[id]=!open[id];render()}});c.append(b);
 if(open[id]){const [head,rows]=table();const t=el('table',{},el('thead',{},el('tr',{},...head.map(x=>el('th',{text:x})))),el('tbody',{},...rows.map(r=>el('tr',{},...r.map(x=>el('td',{text:typeof x==='number'?num(x,3):x??'нет'}))))));c.append(el('div',{class:'scroll'},t))}
 else{const p=el('div',{class:'plot'});c.append(p);const w=p.clientWidth||500,s=S('svg',{viewBox:`0 0 ${w} ${h}`,height:h});p.append(s);draw(s,w,h)}
 if(say){const q=say();if(q)c.append(el('p',{class:'say',text:q}))}}
const line=(s,x1,y1,x2,y2,c,w=1,dash)=>s.append(S('line',{x1,y1,x2,y2,stroke:c,'stroke-width':w,...(dash?{'stroke-dasharray':dash}:{})}));
const text=(s,x,y,t,a={})=>{const e=S('text',{x,y,...a},t);s.append(e);return e};
const path=p=>p.map((q,i)=>(i?'L':'M')+q[0].toFixed(1)+' '+q[1].toFixed(1)).join('');
const col=m=>m===pair[0]?css('--one'):m===pair[1]?css('--two'):css('--ghost');
const bar=(x,y,w,h,f)=>{const r=Math.min(4,w,h/2);return S('path',{d:`M${x} ${y}h${Math.max(0,w-r)}a${r} ${r} 0 0 1 ${r} ${r}v${h-2*r}a${r} ${r} 0 0 1 -${r} ${r}h-${Math.max(0,w-r)}z`,fill:f})};
const T=()=>kind==='все'?D.trials:D.trials.filter(t=>t.k===kind);
const share=(rows,m)=>rows.length?100*rows.filter(t=>t.d[m]).length/rows.length:null;
function mcnemar(rows){let a=0,b=0;for(const t of rows){if(t.d[pair[0]]&&!t.d[pair[1]])a++;if(!t.d[pair[0]]&&t.d[pair[1]])b++}const n=a+b;if(!n)return[a,b,1];let k=Math.min(a,b),p=0,c=Math.pow(.5,n);for(let i=0;i<=k;i++){p+=c;c=c*(n-i)/(i+1)}return[a,b,Math.min(1,2*p)]}
const pv=p=>p<.001?'p < 0,001':'p = '+num(p,3);

function tiles(){const h=D.hypothesis,sig=h.filter(x=>x.p<.05),up=sig.filter(x=>x.joint>x.single),dn=sig.filter(x=>x.joint<x.single);
 const v=up.length===h.length?'Подтверждена':up.length&&!dn.length?'Подтверждена частично':dn.length&&up.length?'Противоречива':'Не подтверждена';
 const n=h.map(x=>`${x.pair.replace(' - ',' и ')}: порознь ${num(x.single)} %, вместе ${num(x.joint)} %`).join('. ')+'.';
 const best=D.lead.filter(x=>x.margin!=null).sort((a,b)=>b.margin-a.margin)[0],gost=D.lead.find(x=>x.m.startsWith('Порог ГОСТ'));
 const mq=D.metro.filter(x=>x.hit===x.of).sort((a,b)=>a.fa-b.fa)[0],slow=D.speed.reduce((a,b)=>a.p95>b.p95?a:b);
 const t=[['Гипотеза о пользе совместного анализа',v,n],
 best?['Запас до брака при износе',best.margin+' смен',D.sens?`Базовый вариант модели. При других допущениях от ${num(D.sens[0],0)} до ${num(D.sens[1],0)} смен`:gost&&gost.first?`По пределу ГОСТ тревога на ${gost.first}-й смене`:'По пределу ГОСТ устойчивой тревоги нет']:['Запас до брака','нет','Продукт не вышел за предел'],
 mq?['Реальные аварии',mq.hit+' из '+mq.of,`${mq.m}, ложных тревог в неделю: ${num(mq.fa)}`]:['Реальные аварии','нет данных',''],
 ['Самый медленный метод',num(slow.p95)+' мс',slow.m+', а окно приходит раз в 10 секунд']];
 $('tiles').replaceChildren(...t.map(x=>el('div',{class:'tile'},el('div',{class:'k',text:x[0]}),el('div',{class:'v',text:x[1]}),el('div',{class:'n',text:x[2]}))))}

function lines(s,w,h,o){const L=o.left??42,R=o.right??14,Tp=o.top??12,B=30,X=o.x,Y=o.y,px=v=>L+(X.log?(Math.log(v)-Math.log(X.min))/(Math.log(X.max)-Math.log(X.min)):(v-X.min)/(X.max-X.min))*(w-L-R),py=v=>h-B-(v-Y.min)/(Y.max-Y.min)*(h-B-Tp);
 for(const t of Y.ticks){line(s,L,py(t),w-R,py(t),css('--grid'));text(s,L-7,py(t)+4,num(t,2),{'text-anchor':'end'})}
 for(const t of X.ticks)text(s,px(t),h-B+17,X.fmt?X.fmt(t):num(t,3),{'text-anchor':'middle'});
 return{px,py,L,R,B,Tp}}
function cross(s,w,h,g,xs,fmt){const v=S('line',{y1:g.Tp,y2:h-g.B,stroke:css('--axis'),visibility:'hidden'}),r=S('rect',{x:g.L,y:g.Tp,width:Math.max(0,w-g.L-g.R),height:h-g.B-g.Tp,fill:'transparent'});s.append(v,r);
 r.addEventListener('pointermove',e=>{const b=s.getBoundingClientRect(),x=(e.clientX-b.left)*w/b.width;let k=0;xs.forEach((q,i)=>{if(Math.abs(g.px(q)-x)<Math.abs(g.px(xs[k])-x))k=i});v.setAttribute('x1',g.px(xs[k]));v.setAttribute('x2',g.px(xs[k]));v.setAttribute('visibility','visible');const [t,rows]=fmt(k);showTip(e,t,rows)});r.addEventListener('pointerleave',()=>{hide();v.setAttribute('visibility','hidden')})}
function hbars(s,w,h,rows,o){const L=o.left,R=56,step=(h-8)/rows.length,f=o.log?v=>Math.max(2,(Math.log10(v)-o.lo)/(o.hi-o.lo)*(w-L-R)):v=>v/o.max*(w-L-R);
 rows.forEach((r,i)=>{const y=4+i*step,bh=Math.min(22,step-6),b=bar(L,y+(step-bh)/2,f(r.v),bh,r.c);s.append(b);text(s,L-8,y+step/2+4,r.l,{'text-anchor':'end'});text(s,L+f(r.v)+7,y+step/2+4,r.t??num(r.v),{class:'s'});
 const q=S('rect',{x:0,y,width:w,height:step,fill:'transparent'});s.append(q);hot(q,r.l,r.tip)});return{f,L}}
function heat(s,w,h,rs,cs,val,o){const L=o.left,Tp=o.top,cw=(w-L-(o.tilt?68:0))/cs.length,ch=(h-Tp)/rs.length;
 cs.forEach((c,j)=>{const x=L+cw*(j+.5);const t=text(s,x,Tp-8,o.cn(c),{});if(o.tilt)t.setAttribute('transform',`rotate(-38 ${x} ${Tp-8})`);else t.setAttribute('text-anchor','middle')});
 rs.forEach((r,i)=>{text(s,L-8,Tp+ch*(i+.5)+4,o.rn(r),{'text-anchor':'end',...(o.strong&&o.strong(r)?{class:'s'}:{})});cs.forEach((c,j)=>{const v=val(r,c),[f,ink]=o.color(v),q=S('rect',{x:L+cw*j+1,y:Tp+ch*i+1,width:Math.max(1,cw-2),height:Math.max(1,ch-2),rx:2,fill:f});s.append(q);if(cw>26)s.append(Object.assign(S('text',{x:L+cw*(j+.5),y:Tp+ch*(i+.5)+4,'text-anchor':'middle',style:`fill:${ink};pointer-events:none`},v==null?'':o.fmt(v))));hot(q,o.rn(r)+', '+o.cn(c),[[v==null?'нет':o.fmt(v),o.unit]])})})}
const SEQ=css('--seq').split(',');const seq=(v,max)=>{if(v==null)return[css('--mid'),css('--ink2')];const k=Math.min(6,Math.floor(v/max*7));return[SEQ[k],k>2?'#fff':'#191919']};
function mix(a,b,t){const p=x=>[1,3,5].map(i=>parseInt(x.slice(i,i+2),16)),m=p(a),n=p(b);return'#'+m.map((v,i)=>Math.round(v+(n[i]-v)*t).toString(16).padStart(2,'0')).join('')}
const div=v=>{const t=Math.min(1,Math.abs(v)/10);return[mix(css('--mid'),v>0?'#c93233':'#1b64be',t),t>.5?'#fff':css('--ink')]};

function render(){hide();tiles();
 $('keys').replaceChildren(...pair.map((m,i)=>{const k=el('span',{class:'key'}),c=el('i');c.style.background=css(i?'--two':'--one');k.append(c,el('span',{text:m+(i?', совместный':', порознь')}));return k}));
 const rows=T(),[a,b,p]=mcnemar(rows),kn=kind==='все'?'все виды':KIND[kind];
 card('c1',250,(s,w,h)=>{const r=METHODS.map(m=>({l:m,v:share(rows,m),c:col(m),tip:[[num(share(rows,m))+' %','найдено'],[String(rows.length),'событий всего'],[num(D.weakfa[m],2),'ложных тревог в сутки на новых данных']]})).sort((x,y)=>y.v-x.v);hbars(s,w,h,r.map(x=>({...x,t:num(x.v)+' %'})),{left:124,max:Math.max(...r.map(x=>x.v),1)})},
  ()=>[['Метод','Найдено, %','Ложных в сутки'],METHODS.map(m=>[m,share(rows,m),D.weakfa[m]])],
  ()=>`${kn[0].toUpperCase()+kn.slice(1)}: только «${pair[0]}» нашёл ${a}, только «${pair[1]}» нашёл ${b} (критерий Мак-Немара, ${pv(p)}${kind==='все'?'':', без поправки на число проверок'}).`);
 const F=[...new Set(D.trials.map(t=>t.f))].sort((x,y)=>x-y),cur=m=>F.map(f=>share(rows.filter(t=>t.f===f),m));
 card('c2',250,(s,w,h)=>{const g=lines(s,w,h,{x:{log:1,min:F[0],max:F.at(-1),ticks:F.filter((_,i)=>w>420||i%2===0),fmt:v=>num(v,3)},y:{min:0,max:100,ticks:[0,25,50,75,100]}});
  for(const m of[...METHODS.filter(m=>!pair.includes(m)),...pair]){const q=cur(m),on=pair.includes(m);s.append(S('path',{d:path(q.map((v,i)=>[g.px(F[i]),g.py(v)])),fill:'none',stroke:col(m),'stroke-width':on?2:1.2}));if(on)q.forEach((v,i)=>s.append(S('circle',{cx:g.px(F[i]),cy:g.py(v),r:4,fill:col(m),stroke:css('--card'),'stroke-width':2})))}
  cross(s,w,h,g,F,k=>['Сила '+num(F[k],3),[...pair,...METHODS.filter(m=>!pair.includes(m))].map(m=>[num(cur(m)[k])+' %',m,col(m)])])},
  ()=>[['Сила',...METHODS],F.map((f,i)=>[f,...METHODS.map(m=>cur(m)[i])])],()=>'По вертикали доля найденных событий, %. '+(kind==='все'?'Все виды неисправностей вместе.':'Только '+kn+', по 12 событий на точку.'));
 const K=[...new Set(D.trials.map(t=>t.k))];
 card('c3',300,(s,w,h)=>heat(s,w,h,METHODS,K,(m,k)=>share(D.trials.filter(t=>t.k===k),m),{left:118,top:84,tilt:1,cn:k=>KIND[k],rn:m=>m,strong:m=>pair.includes(m),color:v=>seq(v,100.01),fmt:v=>num(v,0),unit:'% найдено'}),
  ()=>[['Метод',...K.map(k=>KIND[k])],METHODS.map(m=>[m,...K.map(k=>share(D.trials.filter(t=>t.k===k),m))])]);
 const sg=D.signature;card('c4',300,(s,w,h)=>heat(s,w,h,sg.rows,sg.cols,(r,c)=>sg.v[sg.rows.indexOf(r)][sg.cols.indexOf(c)],{left:142,top:84,tilt:1,cn:c=>c,rn:r=>KIND[r]||r,strong:r=>r===kind,color:div,fmt:v=>num(v,Math.abs(v)>=10?0:1),unit:'сигм'}),
  ()=>[['Неисправность',...sg.cols],sg.rows.map((r,i)=>[KIND[r]||r,...sg.v[i]])]);
 wearCard();metroCards();
 card('c8',250,(s,w,h)=>{const r=[...D.speed].sort((x,y)=>x.p95-y.p95);const lo=-3,hi=4,g=hbars(s,w,h,r.map(x=>({l:x.m,v:x.p95,c:col(x.m),t:num(x.p95,x.p95<1?3:1),tip:[[num(x.p95,3)+' мс','95-й перцентиль'],[num(x.med,3)+' мс','медиана'],[num(x.fit,2)+' с','обучение']]})),{left:124,log:1,lo,hi});const X=g.L+g.f(1e4);line(s,X,2,X,h,css('--bad'),1,'4 3');text(s,X-5,h-4,'10 000 мс',{'text-anchor':'end'})},
  ()=>[['Метод','Обучение, с','Медиана, мс','95 %, мс'],D.speed.map(x=>[x.m,x.fit,x.med,x.p95])],()=>{const x=D.speed.reduce((q,z)=>q.p95>z.p95?q:z);return`Даже самый медленный метод занимает ${num(x.p95/100,2)} % отведённого времени.`});
 card('c9',190,(s,w,h)=>{const m=Math.min(...D.storage.map(x=>x.q));hbars(s,w,h,D.storage.map(x=>({l:x.m,v:x.q,c:x.q===m?css('--one'):css('--ghost'),t:num(x.q,0),tip:[[num(x.q)+' мс','запрос'],[num(x.w,2)+' с','запись'],[num(x.mb,0)+' МБ','размер']]})),{left:168,log:1,lo:0,hi:4})},
  ()=>[['Хранилище','Запрос, мс','Запись, с','Размер, МБ'],D.storage.map(x=>[x.m,x.q,x.w,x.mb])],()=>{const z=[...D.storage].sort((x,y)=>x.q-y.q);return`${z[0].m} отвечает в ${num(z.at(-1).q/z[0].q,0)} раз быстрее, чем ${z.at(-1).m}.`});
 if(D.recalls.length){const y=[...new Set(D.recalls.map(r=>r.y))].sort(),c=[...new Set(D.recalls.map(r=>r.c))],v=(a,b)=>D.recalls.find(r=>r.c===a&&r.y===b)?.n??0,mx=Math.max(...D.recalls.map(r=>r.n))+1;
  card('c10',190,(s,w,h)=>heat(s,w,h,c,y,v,{left:168,top:26,cn:x=>w>560?String(x):"'"+String(x).slice(2),rn:x=>x,color:q=>seq(q,mx),fmt:q=>num(q,0),unit:'записей'}),()=>[['Причина',...y.map(String)],c.map(a=>[a,...y.map(b=>v(a,b))])],()=>'Последний год неполный. Одно событие часто даёт много записей о разных товарах.')}
 else $('c10').hidden=true;
 drawLive()}

function wearCard(){const W=D.wear,x=W.map(r=>r.s);card('c5',330,(s,w,h)=>{const hh=h/2,parts=[['vib','Вибрация, мм/с',7,'предел ГОСТ 7',8,[0,2,4,6,8],0],['skim','Жир обрата, %',.05,'предел паспорта 0,05',Math.max(.08,...W.map(r=>r.skim)),[0,.02,.04,.06,.08],1]];
  for(const [k,n,lim,ln,mx,tk,i] of parts){const G=S('g',{transform:`translate(0 ${i*hh})`});s.append(G);const g=lines(G,w,hh,{top:24,x:{min:1,max:x.at(-1),ticks:i?[1,10,20,30,40].filter(t=>t<=x.at(-1)):[]},y:{min:0,max:mx,ticks:tk}});text(G,g.L,13,n,{class:'s'});
   line(G,g.L,g.py(lim),w-g.R,g.py(lim),css('--bad'),1.2,'5 4');text(G,g.L+6,g.py(lim)-5,ln);
   pair.forEach((m,j)=>{const f=D.lead.find(q=>q.m===m)?.first;if(f)line(G,g.px(f)+(j?1.5:-1.5),g.Tp,g.px(f)+(j?1.5:-1.5),hh-g.B,css(j?'--two':'--one'),2)});
   G.append(S('path',{d:path(W.map(r=>[g.px(r.s),g.py(r[k])])),fill:'none',stroke:css('--ink'),'stroke-width':1.8}));
   cross(G,w,hh,g,x,q=>['Смена '+x[q],[[num(W[q].vib,2)+' мм/с','вибрация'],[num(W[q].skim,3)+' %','жир обрата']]])}},
  ()=>[['Смена','Вибрация, мм/с','Жир обрата, %'],W.map(r=>[r.s,r.vib,r.skim])],
  ()=>pair.map(m=>{const q=D.lead.find(z=>z.m===m);return q?.first?`«${m}» предупреждает на ${q.first}-й смене${q.margin!=null?', запас до брака '+q.margin+' смен':''}`:`«${m}» износ устойчиво не замечает`}).join('. ')+'.')}

function metroCards(){if(!D.tape){$('c6').hidden=$('c7').hidden=true;return}
 const tp=D.tape,n=tp.t.length,ms=tp.t.map(z=>Date.parse(z+'Z')),dt=z=>new Date(z).toLocaleString('ru-RU',{day:'numeric',month:'long',hour:'2-digit',minute:'2-digit',timeZone:'UTC'});
 card('c6',330,(s,w,h)=>{const L=124,R=10,px=z=>L+(z-ms[0])/(ms[n-1]-ms[0])*(w-L-R),ch=96,row=(h-ch-44)/METHODS.length,cw=Math.max(1,(w-L-R)/n);
  text(s,L-8,50,'Ток, А',{'text-anchor':'end'});for(const v of[0,3,6]){const y=8+(6-v)/6*(ch-12);line(s,L,y,w-R,y,css('--grid'));text(s,L-8,y+4,v===3?'':String(v),{'text-anchor':'end'})}
  for(const f of D.fails){const a=px(Date.parse(f[0]+'Z')),b=px(Date.parse(f[1]+'Z'));s.append(S('rect',{x:a-1,y:4,width:Math.max(3,b-a+2),height:h-34,fill:css('--bad'),opacity:.28}))}
  let d='',last=0;ms.forEach((z,i)=>{const y=8+(6-Math.min(6,tp.current[i]))/6*(ch-12);d+=(i&&z-last<2*36e5?'L':'M')+px(z).toFixed(1)+' '+y.toFixed(1);last=z});s.append(S('path',{d,fill:'none',stroke:css('--ink2'),'stroke-width':.7}));
  METHODS.forEach((m,j)=>{const y=ch+10+j*row;text(s,L-8,y+row/2+4,m,{'text-anchor':'end',...(pair.includes(m)?{class:'s'}:{})});line(s,L,y+row/2,w-R,y+row/2,css('--grid'));let q='';tp.a[m].forEach((v,i)=>{if(v>0)q+=`M${px(ms[i]).toFixed(1)} ${(y+3).toFixed(1)}h${cw.toFixed(1)}v${(row-6).toFixed(1)}h-${cw.toFixed(1)}z`});s.append(S('path',{d:q,fill:pair.includes(m)?col(m):css('--axis')}))});
  for(let k=1;k<9;k++){const z=Date.UTC(2020,k,1);if(z>=ms[0]&&z<=ms[n-1])text(s,px(z),h-8,new Date(z).toLocaleString('ru-RU',{month:'short',timeZone:'UTC'}),{'text-anchor':k===1?'start':k===8?'end':'middle'})}
  const v=S('line',{y1:4,y2:h-30,stroke:css('--axis'),visibility:'hidden'}),r=S('rect',{x:L,y:0,width:Math.max(0,w-L-R),height:h-26,fill:'transparent'});s.append(v,r);
  r.addEventListener('pointermove',e=>{const b=s.getBoundingClientRect(),z=ms[0]+((e.clientX-b.left)*w/b.width-L)/(w-L-R)*(ms[n-1]-ms[0]);let lo=0,hi=n-1;while(lo<hi){const c=lo+hi>>1;ms[c]<z?lo=c+1:hi=c}v.setAttribute('x1',px(ms[lo]));v.setAttribute('x2',px(ms[lo]));v.setAttribute('visibility','visible');const on=METHODS.filter(m=>tp.a[m][lo]>0),f=D.fails.some(q=>ms[lo]>=Date.parse(q[0]+'Z')&&ms[lo]<=Date.parse(q[1]+'Z'));showTip(e,dt(ms[lo]),[[num(tp.current[lo],2)+' А','ток'],[f?'авария':'аварии нет',''],[String(on.length),'методов в тревоге'+(on.length?': '+on.join(', '):'')]])});r.addEventListener('pointerleave',()=>{hide();v.setAttribute('visibility','hidden')})},
  ()=>[['Метод','Часов с тревогой','из них во время аварий'],METHODS.map(m=>{let a=0,b=0;tp.a[m].forEach((v,i)=>{if(v>0){a++;if(D.fails.some(f=>ms[i]>=Date.parse(f[0]+'Z')&&ms[i]<=Date.parse(f[1]+'Z')))b++}});return[m,a,b]})],()=>'Методы обучены на первом месяце, поэтому тревоги в феврале почти не встречаются.');
 card('c7',250,(s,w,h)=>{const r=[...D.metro].sort((x,y)=>x.fa-y.fa);hbars(s,w,h,r.map(x=>({l:x.m,v:x.fa,c:col(x.m),t:`${num(x.fa)}  (${x.hit}/${x.of})`,tip:[[x.hit+' из '+x.of,'аварий найдено'],[num(x.fa,2),'ложных тревог в неделю'],[num(x.share)+' %','времени в ложной тревоге'],[num(100*x.chance)+' %','вероятность случайного совпадения']]})),{left:124,max:Math.max(...r.map(x=>x.fa))*1.12})},
  ()=>[['Метод','Найдено','Ложных в неделю','Время в ложной тревоге, %','Случайность, %'],D.metro.map(x=>[x.m,x.hit+' из '+x.of,x.fa,x.share,100*x.chance])],()=>'Ложных тревог в неделю, в скобках найденные аварии.')}

const P=[['vibration','Вибрация','мм/с',2],['skim_fat','Жир обрата','%',3],['motor_current','Ток','А',2],['rpm','Обороты','об/мин',0],['feed_flow','Подача','дм³/ч',0],['feed_temp','Температура молока','°C',1]];
let cur=0,at=1,timer=null;
function setShift(i){cur=i;at=1;const n=D.live[i].n;$('pos').max=n;$('pos').value=1;drawLive()}
function drawLive(){const L=D.live[cur],box=$('live');if(!box.children.length)for(const p of P)box.append(el('div',{},el('h3',{},el('span',{text:p[1]+', '+p[2]}),el('b')),el('div',{class:'plot'})));
 P.forEach((p,i)=>{const c=box.children[i],v=L.x[p[0]],[m,sd]=D.norm[p[0]],d=c.querySelector('.plot'),w=d.clientWidth||300,h=92,lo=Math.min(m-4*sd,...v),hi=Math.max(m+4*sd,...v),px=k=>k/(L.n-1)*w,py=q=>h-6-(q-lo)/(hi-lo||1)*(h-12),s=S('svg',{viewBox:`0 0 ${w} ${h}`,height:h,role:'img','aria-label':p[1]});
  s.append(S('rect',{x:0,y:py(m+3*sd),width:w,height:Math.max(1,py(m-3*sd)-py(m+3*sd)),fill:css('--band')}));s.append(S('path',{d:path(v.slice(0,at).map((q,k)=>[px(k),py(q)])),fill:'none',stroke:css('--ink'),'stroke-width':1.6}));
  s.append(S('circle',{cx:px(at-1),cy:py(v[at-1]),r:4,fill:Math.abs(v[at-1]-m)>3*sd?css('--bad'):css('--ink'),stroke:css('--card'),'stroke-width':2}));d.replaceChildren(s);c.querySelector('h3 b').textContent=num(v[at-1],p[3])});
 const mins=at/6,ev=L.from!=null&&at>L.from&&at<=L.to+1;$('clock').textContent=`${num(mins,0)} мин из ${num(L.n/6,0)}`;$('pos').value=at;
 $('state').replaceChildren(...pair.map(m=>{const a=L.a[m],now=a[at-1],f=a.slice(0,at).indexOf(1);return el('div',{class:now?'on':''},el('b',{text:now?'⚠ Тревога':'✓ Спокойно'}),el('span',{text:' '+m+(f>=0?`, первая тревога на ${num((f+1)/6,1)} мин`:'')}))}),
  el('div',{class:ev?'on':''},el('b',{text:ev?'⚠ Неисправность есть':'✓ Неисправности нет'}),el('span',{text:' на самом деле (разметка модели)'})))}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Пуск'}
$('play').onclick=()=>{if(timer)return stop();if(at>=D.live[cur].n)at=1;$('play').textContent='Пауза';timer=setInterval(()=>{if(++at>=D.live[cur].n){at=D.live[cur].n;stop()}drawLive()},60)};
$('pos').oninput=e=>{at=+e.target.value;drawLive()};
D.live.forEach((l,i)=>$('shift').append(el('option',{value:i,text:l.name})));$('shift').onchange=e=>{stop();setShift(+e.target.value)};
PAIRS.forEach((p,i)=>$('pair').append(el('option',{value:i,text:p.join(' и ')})));$('pair').onchange=e=>{pair=PAIRS[e.target.value];render()};
['все',...new Set(D.trials.map(t=>t.k))].forEach(k=>$('kind').append(el('option',{value:k,text:k==='все'?'все виды':KIND[k]})));$('kind').onchange=e=>{kind=e.target.value;const i=D.live.findIndex(l=>l.kind===kind);if(i>=0){stop();$('shift').value=i;setShift(i)}render()};
$('theme').onclick=()=>{const d=document.documentElement,n=(d.dataset.theme||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light'))==='dark'?'light':'dark';d.dataset.theme=n;render()};
$('made').textContent='Собрано из результатов расчёта '+D.made+'.';
setShift(Math.max(0,D.live.findIndex(l=>l.kind==='sludge_overfill')));$('shift').value=cur;at=D.live[cur].n;render();
let rz,lw=innerWidth;addEventListener('resize',()=>{if(innerWidth===lw)return;lw=innerWidth;clearTimeout(rz);rz=setTimeout(render,150)});
</script></body></html>
'''

if __name__ == '__main__':
    print('Готово:', build())
