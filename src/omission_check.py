"""Exhaustive check of finite omission envelopes. Run from a writable folder."""
from pathlib import Path
import json,itertools,math,hashlib
from panel_audit import get, main as locked_panel

def check():
    src=Path('panel_results.json')
    if not src.is_file():locked_panel()
    a=json.loads(src.read_bytes());p=get('csolver_500k_multiseed')['per_seed']
    base=[[int(x)for x in r['random_costs']]for r in p.values()]
    gain=[[b-int(x)for b,x in zip(v,r['ppo_costs'])]for v,r in zip(base,p.values())]
    def frac(s):
        q=s.split('/');return int(q[0]),int(q[1])if len(q)>1 else 1
    N=18; ids=list(range(N))
    # Independently check the sign at each of the 36 claimed endpoint
    # fractions for matched blocks and for unknown cross-seed matching.
    B=list(map(sum,zip(*base)));G=list(map(sum,zip(*gain)))
    drops=[];first={};least=[]
    for d in range(N):
        n=N-d
        matched=a['deletion']['by_column'][d]
        linked,high=map(frac,matched['rational'])
        gl,bl=linked;gh,bh=high
        lo=hi=None;total=bad=below10=0
        # Sums for the three separate columns give independent sharp bounds.
        un=a['deletion']['unlinked'][d]
        (l,L),(h,H)=map(frac,un['rational'])
        left=[None]*3;right=[None]*3
        for cols in itertools.combinations(ids,n):
            g=sum(G[j] for j in cols);b=sum(B[j] for j in cols)
            assert b>0 and g*bl-b*gl>=0 and g*bh-b*gh<=0
            if g*bl==b*gl:lo=cols
            if g*bh==b*gh:hi=cols
            bad+=int(g<=0);below10+=int(10*g<=b);total+=1
            for s in range(3):
                u=sum(gain[s][i]for i in cols);v=sum(base[s][i]for i in cols)
                x=u*L-v*l;z=u*H-v*h
                if left[s] is None or x<left[s]:left[s]=x
                if right[s] is None or z>right[s]:right[s]=z
        assert lo is not None and hi is not None and sum(left)==0 and sum(right)==0
        assert total==math.comb(N,d)
        drops.append(dict(omitted=d,sets=total,nonpositive=bad,at_most_10pct=below10,
                          low_witness_kept=list(lo),high_witness_kept=list(hi)))
    # Side-by-side aggregation; equal budgets do not imply equal exposure.
    C=sum(G);o=sorted(G,reverse=True)
    x={'omissions':drops,'top_k':[(k,sum(o[:k]),sum(o[:k])/C)for k in [1,2,4]],
      'positive_count':sum(v>0 for v in G),'seed_totals':list(map(sum,gain)),
      'tested':sum(t['sets'] for t in drops)}
    assert x['tested']==262143
    print(x['top_k'],x['seed_totals'])
    print([(d['omitted'],d['sets'],d['nonpositive'],d['at_most_10pct'])for d in drops])
    print("critical witnesses:",[(d['omitted'],d['low_witness_kept'])for d in drops if d['omitted']in(9,10)])
    Path('omissions.json').write_text(json.dumps(x,indent=2)+'\n')
if __name__=='__main__':check()
