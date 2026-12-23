"""Build a self-contained viewer from the local 10 Hz tracking records."""
from pathlib import Path
import base64, json, duckdb
import numpy as np

root=Path(__file__).resolve().parents[1]
data=duckdb.read_csv(str(root/'data/combine_tracking.csv')).order('drill_type,drill_name,event_id,entity_type desc,time').df()
events=[]
for eid,g in data.groupby('event_id',sort=False):
    r=g.iloc[0]
    ms=(g.time-g.time.iloc[0]).dt.total_seconds().mul(1000).round().astype(int).to_numpy()
    n=int((g.entity_type=='PLAYER').sum())
    assert n and np.array_equal(ms[:n],np.arange(n)*100)
    b=int(ms[n]//100) if len(g)>n else -1
    if b>=0:
        assert np.array_equal(ms[n:],np.arange(b,b+len(g)-n)*100) and ms[-1]<=ms[n-1]
    raw=g[['x','y','s','a','dir']].to_numpy()
    raw=raw*[100,100,100,100,10]
    assert np.abs(raw).max()<32767
    payload=base64.b64encode(np.rint(raw).astype('<i2').tobytes()).decode()
    events.append([r.drill_type,r.drill_name,int(r.draft_year),int(r.nfl_id),int(r.attempt),eid,r.time.isoformat(timespec='milliseconds'),n,b,payload])
assert len(events)==6310 and sum(e[7] for e in events)==431094
(root/'views').mkdir(exist_ok=True)
html=(root/'report/drills.html').read_text().replace('__EVENTS__',json.dumps(events,separators=(',',':')))
(root/'views/02_Combine.html').write_text(html)
print(len(events),len(html))
