"""Run from project root with .venv/bin/python report/build.py."""
from pathlib import Path
import nbformat as nb, json
from nbclient import NotebookClient
n=nb.read('01_EDA.ipynb',4)
n.cells.append(nb.v4.new_code_cell('''
import json
source={}
def dictionary(t,meaning):
    rows=profiles[t].copy()
    rows.insert(1,'含义',rows['字段'].map(meaning))
    source[t]=[int(next(x[1] for x in tables if x[0]==t)),json.loads(rows.to_json(orient='values',force_ascii=False))]
'''+ '\n'.join(c.source for c in n.cells if c.source.startswith(('dictionary(', 'tracking_fields=')))+'''
track=sql("""select strftime(time,'%H:%M:%S.%g') as ts,x,y,s,event from game_tracking_2023 where game_id=2023090700 and play_id=1563 and nfl_id=55920 order by time""")
test=sql("""select event_id,s from athlete where nfl_id=55920 and drill_type='FORTY_YARD_DASH' order by event_id,time""")
data=dict(source=source,track=track.values.tolist(),dash=test.values.tolist(),sample=sample.values.tolist(),
    points=paired[['nfl_id','nfl_position','forty','dash_speed','field_speed','plays']].merge(people[['nfl_id','display_name']],on='nfl_id').round(5).values.tolist(),
    people=people[['nfl_position','forty','reg_plays','three_cone','short_shuttle','vertical','bench_reps']].values.tolist())
print(json.dumps(data,ensure_ascii=False,default=str))
'''))
NotebookClient(n,timeout=300,kernel_name='python3').execute()
raw=''.join(o.text for o in n.cells[-1].outputs if o.output_type=='stream' and o.name=='stdout')
data=json.loads(raw,parse_constant=lambda x:None)
assert len(data['points'])==289 and len(data['source'])==9
Path('views').mkdir(exist_ok=True)
Path('views/01_EDA.html').write_text(Path('report/guide.html').read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')))
