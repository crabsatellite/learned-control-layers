"""Finite-panel audit, with no solver, models, checkpoints or training. Python 3.11+."""
from pathlib import Path
import hashlib, json, math, itertools, time, urllib.request
from fractions import Fraction
from collections import Counter
from statistics import mean, median
PIN={
  "csolver_500k_multiseed": "b24e2fc95e96e95675472e7619ba6c6f6a1789e1bf137b8996963285230a7739",
  "scale_experiment": "9d6404f4168bf4bb0839859503304fd20cac1e7ffb4274fe1d7de90f3fa8702e",
  "mse_transfer": "2a2d83ed9c48da8111c5b7400a630ba67193e7c8bdd6863ae7e1d6be0472a97e",
  "cross_solver_transfer": "cc2433424b3b31f16395dfe0b9644bfd08efde1c058251e8973f18d0dfdb7d39",
  "experiment_bo_ablation_conditioning": "d94f51ec41d960e05ff66132632fd47b4db615fa11ec16f1a8d234926dc95e2f",
  "experiment_train_test_split": "cc5cf1b2ab2da7c43430260995ab19af702cbd8d1ca46c6e4439ce89270cbd0a",
  "difficulty_analysis": "664524d42e4654188862be7fc3272f017df01f516b3a31ea519e229a1a5c8b54",
  "policy_trajectories": "7f11c412ff776be833d8adf5bc61d62ea1d40cdbbb3a6afd01923bef9e347d9e"
}
BASE="https://raw.githubusercontent.com/crabsatellite/learned-control-layers/ae299a4692d5b0fef16a56a3ff693387b6e5a300/data/results/"
def get(k):
    path=Path(k+'.json')
    if not path.exists():
        for trial in range(4):
            try:
                with urllib.request.urlopen(BASE+path.name,timeout=45) as res:b=res.read()
                break
            except Exception:
                if trial==3:raise
                time.sleep(2)
    else:b=path.read_bytes()
    if hashlib.sha256(b).hexdigest()!=PIN[k]:raise ValueError(k)
    return json.loads(b)

def signed_rank(d):
    # Two-sided conditional sign distribution with exact integer half-ranks.
    a=[x for x in d if x]; mags=list(map(abs,a))
    ranks=[1+sum(j<k for j in mags)+sum(j<=k for j in mags)for k in mags]
    observed=abs(sum(v if x>0 else -v for x,v in zip(a,ranks)))
    c=Counter({0:1})
    for v in ranks:
        h=Counter()
        for s,n in c.items():h[s+v]+=n;h[s-v]+=n
        c=h
    return sum(n for k,n in c.items()if abs(k)>=observed)/2**len(a)

def bounds(n,w):
    a,b,c=sorted(w,reverse=True)
    return max(0,a+b-n,(a+b+c-n+1)//2),min(n,b+c,(a+b+c)//2)

def brute(n,w):
    # Fix the first two column margins and enumerate their overlap. Allocate
    # third-column wins to cells with 0, 1, 2 prior wins. Each table is attainable.
    a,b,c=w
    candidates=set()
    for x in range(max(0,a+b-n),min(a,b)+1):
        single=a+b-2*x
        for y in range(0,single+1):
            if y<=c and c-y<=n-single:candidates.add(x+y)
    return min(candidates),max(candidates)

def trimmed_bound(rows,d,side):
    # Each block is (gain, baseline). Return the extremum of a pooled ratio.
    # The finite candidate ratios are rational. Never divide on a zero denominator.
    q=Fraction(0)
    for t in range(2048):
        kept=[]
        for block in rows:
            kept+=sorted(block,key=lambda z:z[0]*q.denominator-z[1]*q.numerator,reverse=(side=='upper'))[:len(block)-d]
        q1=Fraction(sum(z[0]for z in kept),sum(z[1]for z in kept))
        if q1==q:return q
        q=q1
    raise ArithmeticError("no verified fixed point")

def trim(rows,alignment):
    n=len(rows[0]);out=[]
    blocks=rows
    if alignment=='by_column':
        blocks=[[(sum(a for a,b in col),sum(b for a,b in col))for col in zip(*rows)]]
    for d in range(n):
        pair=[trimmed_bound(blocks,d,x)for x in ('lower','upper')]
        out.append(dict(d=d,interval=[float(z) for z in pair],rational=[str(z)for z in pair]))
    return out

def sign_counts(d):return [sum(x>0 for x in d),sum(x==0 for x in d),sum(x<0 for x in d)]

def main():
    data={k:get(k)for k in PIN};j=data['csolver_500k_multiseed']
    seeds=[str(k) for k in j['metadata']['seeds']];assert seeds==['42','123','999']
    def mat(col):
        a=[j['per_seed'][k][col+'_costs']for k in seeds]
        assert all(len(row)==18 and all(x==int(x) and x>0 for x in row)for row in a)
        assert list(itertools.chain.from_iterable(a))==j['aggregate'][col]['costs']
        return [list(map(int,row))for row in a]
    def fields(x):return [k[:-6]for k in j['per_seed'][seeds[0]] if k.endswith('_costs')]
    methods=fields(j);print('COLS',methods,list(j['aggregate']))
    A=mat('ppo');B=mat('random')
    rows=[[(b-a,b)for a,b in zip(x,y)]for x,y in zip(A,B)]
    gs=[list(v[0]for v in row)for row in rows]
    blocks=list(map(sum,zip(*gs)))
    wins=list(map(lambda row:sum(v>0 for v in row),gs))
    details=data['difficulty_analysis']['instance_details']
    named=data['policy_trajectories']['instance_summaries']
    ids=data['experiment_train_test_split']['instances']['test']
    assert len(ids)==len(set(ids))==18
    anchors=dict(check_ordinal_pairs=len(details),names_match=[a['instance']for a in named]==ids,seed42_costs_match=[a['best_cost']for a in named]==A[0])
    anchors['matched_ordinal_pairs']=sum(v['ppo_costs']==[z[i]for z in A]and v['random_costs']==[z[i]for z in B]for i in range(18) for v in [details['instance_'+str(i)]])
    print('anchors',anchors)
    assert len(data['experiment_bo_ablation_conditioning']['state_conditioning']['conditioning_by_plateau'])==0
    # Recheck the integer formulas for all triples of margins up to n=18.
    for n in range(1,19):
        for w in itertools.product(range(n+1),repeat=3):assert bounds(n,w)==brute(n,w)
    gl=[t for row in gs for t in row]
    total=sum(gl)
    frequencies=Counter(sum(v>0 for v in x) for x in zip(*gs))
    by_inst=[Fraction(sum(x),sum(b))for x,b in zip(zip(*gs),zip(*B))]
    out=dict(anchors=anchors,base=sum(map(sum,B)),observed=sum(map(sum,A)),gain=total,
             pooled_ratio=total/sum(map(sum,B)),cell_wtl=sign_counts(gl),
             seed_wtl=[sign_counts(a)for a in gs],block_wtl=sign_counts(blocks),
             majority_histogram=dict(frequencies),wins_by_seed=wins,majority_bounds=bounds(18,wins),
             instance_avg_rel=mean(map(float,by_inst)),instance_median_rel=median(map(float,by_inst)),
             sorted_block_gains=sorted(blocks,reverse=True),
             seed_rel=[sum(g)/sum(b) for g,b in zip(gs,B)],
             deletion={a:trim(rows,a)for a in ['by_column','unlinked']})
    print('MAIN',json.dumps({k:v for k,v in out.items() if k not in ['deletion','anchors']}))
    for key,z in out['deletion'].items():
        print(key,[(t['d'],[round(x,5) for x in t['interval']]) for t in z if t['d'] in [1,2,3,4,5,6,7,8,9]],next((t['d']for t in z if t['interval'][0]<=0),None))
    out['seed_worst_deletion']=[next((t['d']for t in trim([r],'by_column')if t['interval'][0]<=0),None)for r in rows]
    out['tests']={}
    for col in methods:
        if col=='ppo':continue
        m=mat(col)
        g=[[b-a for a,b in zip(row1,row2)]for row1,row2 in zip(A,m)]
        by=list(map(sum,zip(*g)))
        out['tests'][col]=dict(wtl=sign_counts(by),paired_signed=signed_rank(by),
                               seed_signed=signed_rank(list(map(sum,g))),gap=sum(by)/54)
    so=sorted(out['tests'],key=lambda k:out['tests'][k]['paired_signed'])
    for j1,k in enumerate(so):
        out['tests'][k]['holm']=max(min(1,(len(so)-h)*out['tests'][u]['paired_signed'])for h,u in enumerate(so[:j1+1]))
    print('tests',out['tests'])
    scale=data['scale_experiment']['per_size']
    out['scale']={k:dict(transfer_vs_random=signed_rank([u-v for u,v in zip(a['random_costs'],a['transfer_costs'])]),transfer_vs_ppo=signed_rank([u-v for u,v in zip(a['ppo_costs'],a['transfer_costs'])]))for k,a in scale.items()}
    transfer=data['mse_transfer']['instances']
    ok=[];eligible=[]
    for rr in transfer:
        a=rr['ppo'];b=rr['random']
        valid=(not a['error'] and not b['error'] and a['initial_cost']==b['initial_cost'] and
               a['initial_cost']>0 and all(0<=x['best_cost']<=x['initial_cost']for x in (a,b)))
        if valid:
            ok.append(100*(b['best_cost']-a['best_cost'])/a['initial_cost'])
            if rr['category']=='INTERESTING':eligible.append(ok[-1])
    out['transfer']=dict(n=len(transfer),categories=dict(Counter(rr['category']for rr in transfer)),
                         valid=len(ok),wtl=sign_counts(ok),mean=mean(ok),selected=len(eligible),
                         selected_mean=mean(eligible),selected_wtl=sign_counts(eligible))
    print('scale',out['scale'],'transfer',out['transfer'])
    Path('panel_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
