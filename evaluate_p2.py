"""Run from /workspace inside the existing Docker container."""
import csv, json, re, subprocess, sys
from pathlib import Path
names=['baseline','max_iters_500','box_target_strong','qpos_strong','no_gripper']
changes=['','','env_cfg.reward_config.scales.box_target = 40.0','env_cfg.reward_config.scales.robot_target_qpos = 30.0','env_cfg.reward_config.scales.gripper_box = 0.0']
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def run(name):
    folder=Path('logs')/name
    if not (folder/'summary.json').exists():
        raise SystemExit(f'Проверьте архив и наличие {folder}/summary.json')
    summary=read(folder/'summary.json')
    model=max((p for p in folder.glob('model_*.pt') if p.stem[6:].isdigit()),key=lambda p:int(p.stem[6:]))
    if model.name!=summary['checkpoint'] or int(model.stem[6:])!=summary['iteration']:
        raise SystemExit('Номер чекпоинта расходится с журналом. Проверьте папку.')
    dest=Path('practice2_results')/name
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'metrics.json').exists():
        print('Уже измерено',name)
        return
    args=[sys.executable,'-u','inference.py','--checkpoint',str(model),'--episodes','10','--seed','42','--record',str(dest/'video.mp4')]
    lines=[]
    with (dest/'inference.txt').open('w',encoding='utf8') as f:
        proc=subprocess.Popen(args,stdout=subprocess.PIPE,encoding='utf8',errors='replace')
        for line in proc.stdout:
            print(line,end='',flush=True)
            f.write(line)
            lines.append(line)
        if proc.wait(): raise SystemExit('Ошибка inference.py. Проверьте вывод.')
    sr=re.findall(r'success rate\s*=\s*(\d+)\s*/\s*10\b',''.join(lines),re.I)
    if not sr: raise SystemExit('Проверьте итоговую строку в inference.txt')
    summary['successes']=int(sr[-1])
    summary.update(read(folder/'settings.json'))
    (dest/'metrics.json').write_text(json.dumps(summary,indent=2))
def table():
    out=Path('practice2_results')
    out.mkdir(exist_ok=True)
    data={n:read(out/n/'metrics.json') for n in names if (out/n/'metrics.json').exists()}
    def num(x): return f'{x:.2f}'.replace('.',',')
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';')
        w.writerow(['Эксперимент','Изменения в коде','Команда запуска','mean_reward','SR из 10','Время, с','Δ mean_reward','Δ SR из 10','Поведение'])
        for n,change in zip(names,changes):
            if n not in data: continue
            m=data[n]
            settings=f'EXP_NAME = "{n}", NUM_ENVS = {m["num_envs"]}, MAX_ITERS = {m["max_iters"]}'
            delta=['—','—']
            if n!='baseline' and 'baseline' in data:
                b=data['baseline']
                delta=[num(m['mean_reward']-b['mean_reward']),m['successes']-b['successes']]
            note=out/n/'behavior.txt'
            w.writerow([n,settings+(' | '+change if change else ''),'',num(m['mean_reward']),m['successes'],num(m['seconds']),*delta,note.read_text(encoding='utf-8-sig').strip() if note.exists() else ''])
    print(out/'results.csv')
if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'baseline'
    if name not in names+['table']: raise SystemExit(str(names))
    if name!='table': run(name)
    table()
