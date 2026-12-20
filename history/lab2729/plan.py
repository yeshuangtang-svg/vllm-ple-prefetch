from pathlib import Path
import itertools,json,collections
L=Path(__file__).resolve().parent
def case(lab,length,batch,budget,share=0.,gap=0,new=1,source='doc',seed=931,equal=False,**kw):
    arms=dict(P27=['pr','stripe','auto'],P28=['pr','bg','ordered','partial'],P29=['pr','auto','ordered'])[lab]
    return dict(lab=lab,length=length,batch=batch,budget=budget,chunk=min(512,budget//2),share=share,
        gap=gap,new=new,source=source,seed=seed,equal=equal,arms=arms,pairs=12,**kw)
def main():
    work={k:[] for k in ['P27','P28','P29']}
    def enqueue(row):
        k=row['lab'];arr=work[k]
        row['tag']=k+'_%03d'%len(arr)
        arr.append(row)
    for lab in ['P27','P28']:
        for l,b,u,g,h,n in [(1536,4,512,0,0,1),(2048,4,1024,0,0,8),(1536,4,2048,0,0,1),(2048,8,1024,0,0,1),(2048,4,1024,1,.5,16),(2048,2,1024,0,.25,1),(2048,4,4096,0,0,1),(1024,1,512,0,0,32)]:
            enqueue(case(lab,l,b,u,h,g,n))
        for seed,(l,b) in enumerate([(1536,4),(2048,8),(1024,2),(1024,16),(2048,4),(512,8),(2048,1),(1280,4),(3072,4),(4096,2),(1792,8),(2048,12)]):
            for i,(u,share,gap,n) in enumerate([(1024,0,0,1),(512,.25,0,1),(2048,.5,0,1),(4096,0,0,1),(512,.75,1,16),(1024,.5,0,16),(2048,0,1,8),(1024,0,2,32)]):
                source='doc' if seed%3==1 and b<=8 and l<=2048 else 'random'
                enqueue(case(lab,l,b,u,share,gap,n,source,1103+seed,equal=seed%3==2))
        for b,u,seed in itertools.product([2,4,8],[512,1024,2048],[4121,6293,8177]):
            enqueue(case(lab,1536,b,u,.125,0,1,'random',seed))
    for l,b,u,n,a in [(1024,4,512,16,'burst'),(1536,4,1024,8,'burst'),(1024,8,1024,16,'waves'),(512,8,512,32,'poisson'),(1024,4,2048,8,'burst'),(1024,4,4096,8,'burst')]:
        enqueue(case('P29',l,b,u,new=n,arrival=a))
    for j,(l,b) in enumerate([(512,4),(1024,8),(1536,4),(512,16),(2048,4),(1024,2),(1536,8),(2048,8)]):
        for i,(a,u) in enumerate(itertools.product(['burst','waves','poisson','paced'],[512,1024,2048,4096])):
            enqueue(case('P29',l,b,u,[0,.25,.5,.75][j%4],0,[8,16,32,64][(j+i//4)%4],'doc' if b<=8 and j%2==0 else 'random',1781+j,arrival=a))
    jobs=[j for group in itertools.zip_longest(*work.values()) for j in group if j]
    out=L/'plan.json'
    if out.exists():assert json.loads(out.read_text())==jobs
    else:out.write_text(json.dumps(jobs,indent=1))
    print(collections.Counter(j['lab'] for j in jobs),sum(len(j['arms'])*j['pairs'] for j in jobs))
if __name__=='__main__':main()
