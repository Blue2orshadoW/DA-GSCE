"""Native-score metrics from saved predictions; standard library only."""
import argparse,csv,json,math,statistics
from pathlib import Path
def metrics(y,p,dataset):
    n=len(y)
    if not n:raise ValueError('Empty CSV')
    if not all(math.isfinite(x)for x in y+p):raise ValueError('Nonfinite score')
    my=statistics.mean(y);mp=statistics.mean(p)
    yy=math.fsum((x-my)**2 for x in y);pp=math.fsum((x-mp)**2 for x in p)
    corr=math.fsum((a-my)*(b-mp)for a,b in zip(y,p))/math.sqrt(yy*pp)if yy and pp else None
    def acc(fn):return sum(fn(a)==fn(b)for a,b in zip(y,p))/n
    out=dict(N=n,MAE=math.fsum(abs(a-b)for a,b in zip(y,p))/n,Corr=corr)
    pairs=[(a>0,b>0)for a,b in zip(y,p)if dataset!='MOSI'or a!=0]
    if not pairs:raise ValueError('No binary labels')
    out['Acc2']=sum(a==b for a,b in pairs)/len(pairs)
    f1=0.
    for cls in (False,True):
        support=sum(a==cls for a,b in pairs);tp=sum(a==cls and b==cls for a,b in pairs);fp=sum(a!=cls and b==cls for a,b in pairs);fn=sum(a==cls and b!=cls for a,b in pairs)
        f1+=support/len(pairs)*(2*tp/(2*tp+fp+fn)if 2*tp+fp+fn else 0.)
    out['F1']=f1
    if dataset=='MOSI':out['Non0_N']=len(pairs);out['Acc7']=acc(lambda x:round(min(3.,max(-3.,x))))
    else:
        def bins(x,cuts):return sum(x>c for c in cuts)
        out['Acc3']=acc(lambda x:bins(min(1.,max(-1.,x)),[-.1,.1]));out['Acc5']=acc(lambda x:bins(min(1.,max(-1.,x)),[-.7,-.1,.1,.7]))
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--dataset',required=True,choices=['CH_SIMS','CH_SIMSV2','MOSI']);a.add_argument('--csv',required=True);a.add_argument('--output');a=a.parse_args()
    with Path(a.csv).open(encoding='utf-8-sig',newline='')as f:r=list(csv.DictReader(f))
    if len({x['id']for x in r})!=len(r):raise ValueError('Duplicate IDs')
    result=metrics([float(x['y'])for x in r],[float(x['prediction'])for x in r],a.dataset)
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if a.output:
        p=Path(a.output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
    print(text,end='')
if __name__=='__main__':main()
