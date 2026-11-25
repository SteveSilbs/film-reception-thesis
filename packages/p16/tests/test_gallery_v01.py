import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

SCRIPT=Path(__file__).resolve().parents[1]/'plot_actor_gallery_v01.py'

def create_synthetic_repo(root):
    (root/'data/processed').mkdir(parents=True,exist_ok=True)
    (root/'reports/phase5l').mkdir(parents=True,exist_ok=True)
    records=[]
    for i in range(18):
        year=1975+i
        records.append({'film_id':f'f{i}', 'imdb_id':f'tt{i:07d}', 'release_year':year,
                        'release_date_theaters':f'{year}-04-12',
                        'title':f'Example Film {i}', 'critic_score':int(35+(i*9)%60),
                        'audience_score':int(38+(i*7)%59)})
    pd.DataFrame(records).to_csv(root/'data/processed/synthetic_master.csv', index=False)
    links=[]
    for a in range(7):
        for i in range(a,18,2):
            links.append({'person_id':f'nm{a:07d}','person_name':f'Actor {a}',
                          'film_key':f'tt{i:07d}', 'role':'actor'})
    pd.DataFrame(links).to_csv(root/'reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz',index=False,compression='gzip')

def test_end_to_end(tmp_path):
    create_synthetic_repo(tmp_path)
    output=tmp_path/'plots'
    run=subprocess.run([sys.executable,str(SCRIPT),'--repo-root',str(tmp_path),
                        '--output-dir',str(output),'--master',str(tmp_path/'data/processed/synthetic_master.csv'),'--top-actors','5','--min-support','2'],
                       capture_output=True,text=True)
    assert run.returncode==0,(run.stdout,run.stderr)
    assert len(list(output.glob('*.png')))==15
    assert (output/'top15_actor_slope_details.csv').exists()
    summary=json.loads((output/'analysis_summary.json').read_text())
    assert summary['run_mode']=='complete'
    assert summary['linked_actors']==7
    assert summary['slope_eligible_actors_strict_three_distinct_years']>0
    assert len(pd.read_csv(output/'top15_actor_selection.csv'))==5
    assert len(pd.read_csv(output/'top15_actor_film_points.csv'))>10

if __name__ == '__main__':
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_end_to_end(Path(td))
    print('PASS: synthetic complete gallery produced 15 PNG files')
