"""Build the local game viewer. Use --page to update only the HTML."""
from pathlib import Path
import sys,json,base64
import duckdb,numpy as np
root=Path(__file__).resolve().parents[1]
data=root/'data'
dest=data/'game_view'
dest.mkdir(exist_ok=True)
def js(a):
    return json.dumps(a,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def build():
    db=duckdb.connect()
    db.execute("SET threads=4; SET memory_limit='2GB'; SET preserve_insertion_order=false")
    db.execute("create table pp as from read_csv(?,nullstr=['NA',''],types={'game_clock':'VARCHAR'})",[str(data/'player_play.csv')])
    names={i:[n,pos] for i,n,pos in db.execute("select nfl_id,display_name,nfl_position from read_csv(?)",[str(data/'players.csv')]).fetchall()}
    games=db.execute("select game_id,season,season_type,week,home_team_abbr,visitor_team_abbr from read_csv(?) order by game_id desc",[str(data/'games.csv')]).fetchall()
    index=[]; totals=[0]*5
    common='quarter game_clock down yards_to_go possession_team yardline_side yardline_number pre_snap_home_score pre_snap_visitor_score play_direction pass_result pass_length yards_gained yards_after_catch play_nullified_by_penalty penalty_yards pre_penalty_yards_gained team_coverage_man_zone team_coverage_type offense_formation play_description expected_points_added'.split()
    indiv='team_abbr lined_up_position target route_ran rec_yards rush_yards separation_at_pass_forward tackle assist sack pressure_allowed quick_pressure blitzing fumble fumble_lost tackle_for_loss coverage_assignment'.split()
    for year in [2025,2024,2023]:
        db.execute("""create or replace table tr as select game_id,play_id,nfl_id,epoch_ms(time)//100 t,
        round(x*100)::smallint x,round(y*100)::smallint y,round(s*100)::smallint s,round(a*100)::smallint a,event
        from read_csv(?,nullstr='NA') order by game_id,play_id,nfl_id,t""",[str(data/f'game_tracking_{year}.csv')])
        for game in games:
            if game[1]!=year:continue
            gid=game[0]
            plays={}
            def play(pid):
                return plays.setdefault(int(pid),dict(meta={},people={},events=[],start=None,end=None))
            sql='select play_id,nfl_id,'+','.join(common+indiv)+' from pp where game_id=? order by play_id,nfl_id'
            for pid,nid,*row in db.execute(sql,[gid]).fetchall():
                pl=play(pid)
                for key,val in zip(common,row):
                    if val is not None:pl['meta'][key]=val
                pl['people'][nid]={'info':{k:v for k,v in zip(indiv,row[len(common):]) if v is not None}}
                totals[0]+=1
            for pid,t,event in db.execute('select distinct play_id,t,event from tr where game_id=? and event is not null order by 1,2,3',[gid]).fetchall():
                play(pid)['events'].append([t,event])
            d=db.execute('select play_id,nfl_id,t,x,y,s,a from tr where game_id=? order by 1,2,3',[gid]).fetchnumpy()
            M=len(d['t'])
            if M:
                v=np.stack([d[k] for k in ['x','y','s','a']],axis=1).astype('<i2')
                edges=np.r_[0,np.flatnonzero((np.diff(d['play_id'])!=0)|(np.diff(d['nfl_id'])!=0))+1,M]
                for l,h in zip(edges,edges[1:]):
                    pl=play(d['play_id'][l]);nid=int(d['nfl_id'][l])
                    a=pl['people'].setdefault(nid,{})
                    ticks=d['t'][l:h];first=int(ticks[0]);last=int(ticks[-1])
                    a['t']=first
                    if last-first+1!=h-l:
                        a['times']=ticks.tolist()
                    a['xy']=base64.b64encode(v[l:h]).decode()
                    pl['start']=min(pl['start'] or first,first)
                    pl['end']=max(pl['end'] or last,last)
                    totals[1]+=h-l;totals[2]+=1;totals[3]+=int('info' in a)
            n=sum(x['start'] is not None for x in plays.values())
            totals[4]+=n
            if n:
                index.append([*game,n,len(plays)])
                (dest/f'{gid}.js').write_text('window.receiveGame('+str(gid)+','+js(plays)+');')
        print(year,totals,flush=True)
    assert totals[:4]==[314197,22654290,314944,312447],totals
    (dest/'index.json').write_text(js([index,names]))
    print('Games',len(index),'plays',totals)
if '--page' not in sys.argv:build()
if (root/'report/games.html').exists():
    (root/'views').mkdir(exist_ok=True)
    html=(root/'report/games.html').read_text().replace('__INDEX__',(dest/'index.json').read_text())
    (root/'views/03_Game.html').write_text(html)
