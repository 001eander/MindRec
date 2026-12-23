"""End-to-end baseline. Only train ZIP + development manifest are opened.
Run: python train.py --train TRAIN.zip --aux AUX.zip --out runs/full384
Problem 2: --history-k 5 --pca-dim 64; Problem 3: --fraction .15 --subset-seed 11.
No negative sampling. PCA/scaler/categories/popularity refit per invocation subset.
"""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = os.environ.get('MIND_THREADS', '4')
import argparse
import csv
import ctypes
import hashlib
import io
import json
import platform
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from shared import build_history, feature_batch, impression_metrics, paired_bootstrap, nested_impression_subsets


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def peak_memory():
    if os.name != 'nt': return None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in
          ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
           'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
    c=Counters();c.cb=ctypes.sizeof(c)
    ctypes.windll.kernel32.GetCurrentProcess.restype=wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    ctypes.windll.psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
    ok=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(c),c.cb)
    return {'peak_working_set_bytes':c.PeakWorkingSetSize,'peak_pagefile_bytes':c.PeakPagefileUsage} if ok else None


def load_data(train_path, aux_path, fraction, subset_seed):
    with zipfile.ZipFile(aux_path) as z:
        splits=pd.read_csv(z.open('data/sample_split.csv'),dtype={'impression_id':str})
        ids=set(splits.loc[(splits.source=='train')&(splits.split=='development'),'impression_id'])
        index=pd.read_csv(z.open('data/news_embedding_index.tsv'),sep='\t').sort_values('row')
        assert np.array_equal(index.row,np.arange(len(index))) and index.news_id.is_unique
        vectors=np.load(io.BytesIO(z.read('data/news_embedding.npy')),allow_pickle=False)
        metadata=json.loads(z.read('data/embedding_metadata.json'))
    lookup=dict(zip(index.news_id,range(len(index))))
    impressions=[]
    with zipfile.ZipFile(train_path) as z:
        news_raw=z.read('news.tsv')
        assert hashlib.sha256(news_raw).hexdigest()==metadata['source_news_sha256']['train']
        news={x[0]:dict(category=x[1],subcategory=x[2],title=x[3],title_length=len(x[3].split()))
              for x in csv.reader(io.StringIO(news_raw.decode('utf-8')),delimiter='\t')}
        for line in io.TextIOWrapper(z.open('behaviors.tsv'),encoding='utf-8'):
            iid,uid,t,h,c=line.rstrip('\r\n').split('\t')
            if iid not in ids: continue
            timestamp=datetime.strptime(t,'%m/%d/%Y %I:%M:%S %p')
            # Discard late holdout BEFORE parsing its candidate labels.
            if timestamp>=datetime(2019,11,14): continue
            phase='train' if timestamp<datetime(2019,11,13) else 'validation'
            candidates=[v.rsplit('-',1) for v in c.split()]
            impressions.append(dict(source='train',impression_id=iid,user_id=uid,time=timestamp.isoformat(),phase=phase,
                 history=h.split(),news_ids=[n for n,_ in candidates],labels=[int(y) for _,y in candidates]))
    impressions.sort(key=lambda x:(x['time'],int(x['impression_id'])))
    tr=[r for r in impressions if r['phase']=='train']
    va=[r for r in impressions if r['phase']=='validation']
    chosen=nested_impression_subsets([r['impression_id'] for r in tr],(fraction,),subset_seed)[fraction]
    tr=[r for r in tr if r['impression_id'] in chosen]
    seen={r['user_id'] for r in tr}
    for r in tr+va:
        r['seen_user_train']=r['user_id'] in seen
        r['history_length']=len(r['history'])
        r['history_bucket']='empty' if not r['history'] else 'short_1_5' if len(r['history'])<=5 else 'long_6_plus'
    assert len(va)==6327 and len(tr)==max(1,int(19321*fraction))
    return tr,va,news,lookup,vectors,index.news_id.to_numpy()


def fit_representation(tr,vectors,lookup,dim,out):
    if dim is None: return vectors
    if not 1<=dim<=vectors.shape[1]: raise ValueError('Invalid PCA dimension')
    fit_ids=sorted({i for r in tr for i in r['history']+r['news_ids']})
    rows=np.array([lookup[i] for i in fit_ids])
    x=vectors[rows].astype(np.float64)
    center=x.mean(axis=0);x-=center
    covariance=x.T@x/max(1,len(x)-1)
    eigenvalues,basis=np.linalg.eigh(covariance)
    order=np.argsort(eigenvalues)[::-1];eigenvalues=eigenvalues[order];basis=basis[:,order]
    # Canonical signs for consistent representations across runs.
    signs=np.sign(basis[np.argmax(np.abs(basis),axis=0),np.arange(basis.shape[1])]);basis*=signs
    np.savez(out/'pca.npz',mean=center,components=basis[:,:dim],eigenvalues=eigenvalues,fit_news_ids=np.array(fit_ids))
    projected=((vectors-center)@basis[:,:dim]).astype(np.float32)
    norms=np.linalg.norm(projected,axis=1,keepdims=True)
    return projected/np.maximum(norms,1e-12)


def flatten(records,news,lookup,vectors,history_k):
    offsets=np.r_[0,np.cumsum([len(r['labels']) for r in records])]
    candidate_ids=np.array([i for r in records for i in r['news_ids']])
    rows=np.array([lookup[i] for i in candidate_ids],dtype=np.int32)
    group=np.repeat(np.arange(len(records),dtype=np.int32),np.diff(offsets))
    labels=np.array([y for r in records for y in r['labels']],dtype=np.float64)
    histories=np.stack([build_history(r['history'],lookup,vectors,history_k)[0] for r in records])
    cosine=np.einsum('ij,ij->i',vectors[rows],histories[group])
    df=pd.DataFrame({'source':'train','impression_id':[records[g]['impression_id'] for g in group],
          'user_id':[records[g]['user_id'] for g in group],'news_id':candidate_ids,'label':labels.astype(int),
          'category':[news[i]['category'] for i in candidate_ids],
          'subcategory':[news[i]['subcategory'] for i in candidate_ids],
          'title_length':[news[i]['title_length'] for i in candidate_ids],
          'history_length':[records[g]['history_length'] for g in group],
          'seen_user_train':[records[g]['seen_user_train'] for g in group],
          'history_bucket':[records[g]['history_bucket'] for g in group], 'cosine':cosine})
    return dict(records=records,offsets=offsets,ids=candidate_ids,rows=rows,group=group,y=labels,h=histories,df=df)


def make_matrix(data,vectors,categories,interaction,path,batch_size):
    d=vectors.shape[1];p=d*(2 if interaction else 1)+len(categories)+2
    x=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(data['y']),p))
    category_map={c:i for i,c in enumerate(categories)}
    cat=np.array([category_map.get(c,len(categories)) for c in data['df'].category])
    lengths=np.log1p(data['df'].title_length.to_numpy()).astype(np.float32)
    sums=np.zeros(p);squares=np.zeros(p)
    for a in range(0,len(x),batch_size):
        b=min(a+batch_size,len(x));z=np.zeros((b-a,len(categories)+2),np.float32)
        z[np.arange(b-a),cat[a:b]]=1;z[:,-1]=lengths[a:b]
        block=feature_batch(vectors[data['rows'][a:b]],data['h'][data['group'][a:b]],z,interaction)
        x[a:b]=block
        sums+=block.sum(axis=0,dtype=np.float64)
        squares+=np.einsum('ij,ij->j',block,block,dtype=np.float64)
    x.flush()
    mean=sums/len(x);variance=np.maximum(squares/len(x)-mean**2,0)
    scale=np.sqrt(variance);scale[scale<1e-8]=1
    return x,mean,scale


def standardize_inplace(x,mean,scale,batch_size):
    for a in range(0,len(x),batch_size):
        x[a:a+batch_size]=(x[a:a+batch_size]-mean)/scale
    x.flush()


def objective(theta,x,y,lam,batch_size):
    # Float32 matrix products; float64 reductions/objective and optimizer state.
    w=theta[:-1].astype(np.float32);bias=float(theta[-1])
    loss=0.;grad=np.zeros(len(theta))
    for a in range(0,len(y),batch_size):
        b=min(a+batch_size,len(y));block=x[a:b]
        logits=(block@w).astype(np.float64)+bias
        loss+=np.sum(np.logaddexp(0,logits)-y[a:b]*logits)
        residual=expit(logits)-y[a:b]
        grad[:-1]+=(block.T@residual.astype(np.float32)).astype(np.float64)
        grad[-1]+=residual.sum()
    loss=loss/len(y)+lam/2*np.dot(theta[:-1],theta[:-1])
    grad/=len(y);grad[:-1]+=lam*theta[:-1]
    return loss,grad


def predict(theta,x,batch_size):
    scores=np.empty(len(x),np.float64)
    for a in range(0,len(x),batch_size):
        scores[a:a+batch_size]=(x[a:a+batch_size]@theta[:-1].astype(np.float32)).astype(float)+theta[-1]
    return scores


def evaluate(data,scores,model):
    result=[]
    for j,r in enumerate(data['records']):
        a,b=data['offsets'][j:j+2]
        m=impression_metrics(data['y'][a:b],scores[a:b],r['news_ids'],'train:'+r['impression_id'])
        result.append(dict(model=model,source='train',impression_id=r['impression_id'],user_id=r['user_id'],
            seen_user_train=r['seen_user_train'],history_length=r['history_length'],history_bucket=r['history_bucket'],
            candidate_count=int(b-a),click_count=int(data['y'][a:b].sum()),**m))
    df=pd.DataFrame(result)
    means={m:float(df[m].mean()) for m in ('auc','mrr','ndcg5','ndcg10')}
    return df,means


def fit_ridge(train_data,val_data,vectors,categories,interaction,args,out):
    name='ridge_interaction' if interaction else 'ridge_content'
    cache=out/'cache';cache.mkdir(exist_ok=True)
    tx,mean,scale=make_matrix(train_data,vectors,categories,interaction,cache/(name+'_train.npy'),args.batch_size)
    vx,_,_=make_matrix(val_data,vectors,categories,interaction,cache/(name+'_validation.npy'),args.batch_size)
    standardize_inplace(tx,mean,scale,args.batch_size);standardize_inplace(vx,mean,scale,args.batch_size)
    d=vectors.shape[1]
    names=[f'e_{i}' for i in range(d)]+([f'hxe_{i}' for i in range(d)] if interaction else [])
    names += ['category_'+c for c in categories]+['category_UNKNOWN','log1p_title_length']
    save_json(out/(name+'_feature_names.json'),names)
    initial=np.zeros(tx.shape[1]+1);p=train_data['y'].mean();initial[-1]=np.log(p/(1-p))
    trials=[];best=None;best_value=-np.inf
    for lam in sorted(args.lambdas,reverse=True):
        started=time.perf_counter();calls=[0]
        def fun(theta):
            value,grad=objective(theta,tx,train_data['y'],lam,args.batch_size)
            calls[0]+=1
            if calls[0]%40==0: print(name,'lambda',lam,'calls',calls[0],'loss',round(value,7),'grad',round(float(abs(grad).max()),7),flush=True)
            return value,grad
        opt=minimize(fun,initial,method='L-BFGS-B',jac=True,
                     options={'maxiter':args.maxiter,'gtol':1e-5,'ftol':1e-11,'maxls':40,'maxcor':20})
        loss,grad=fun(opt.x);gnorm=float(abs(grad).max())
        if gnorm>3e-5:
            retry=minimize(fun,opt.x,method='L-BFGS-B',jac=True,
                      options={'maxiter':args.maxiter*2,'gtol':1e-5,'ftol':1e-12,'maxls':60,'maxcor':30})
            if retry.fun<=loss: opt=retry
            loss,grad=fun(opt.x);gnorm=float(abs(grad).max())
        converged=gnorm<=3e-5
        scores=predict(opt.x,vx,args.batch_size);metrics,means=evaluate(val_data,scores,name)
        trial=dict(model=name,lambda_=lam,objective=float(loss),gradient_inf=gnorm,
                   convergence_accepted=converged,optimizer_success=bool(opt.success),message=str(opt.message),
                   iterations=int(opt.nit),objective_calls=calls[0],seconds=time.perf_counter()-started,**means)
        trials.append(trial);pd.DataFrame(trials).to_csv(out/(name+'_tuning.csv'),index=False)
        print('TRIAL',json.dumps(trial),flush=True)
        if converged and means['ndcg10']>best_value:
            best_value=means['ndcg10'];best=(scores.copy(),metrics.copy(),trial)
            np.savez(out/(name+'.npz'),coef=opt.x[:-1],intercept=opt.x[-1],mean=mean,scale=scale,
                     lambda_=lam,categories=np.array(categories),feature_names=np.array(names),dimension=d,
                     history_k=-1 if args.history_k is None else args.history_k)
        initial=opt.x.copy()
    if best is None: raise RuntimeError('No sufficiently converged fit; inspect tuning.csv')
    np.save(out/(name+'_validation_scores.npy'),best[0])
    del tx,vx
    return best,trials


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'run_info.json').exists(): raise RuntimeError('Output already has a completed run; choose a new --out')
    start=time.perf_counter()
    protocol=json.loads((Path(__file__).parent/'protocol.json').read_text(encoding='utf-8'))
    args.lambdas=protocol['lambda_grid'] if args.lambdas is None else args.lambdas
    stamp={'recorded_utc':datetime.now(timezone.utc).isoformat(), 'local_project_date':'2026-12-08',
      'protocol_sha256':sha(Path(__file__).parent/'protocol.json'),
      'expectations':protocol['expectations_before_model_fitting'],
      'note':'Recorded before any model fitting in this run; local timestamp is not an external timestamp authority.',
      'history_order':'Official MIND documentation says history is ordered by time. We take stored rightmost k IDs (history[-k:]), per assignment last-k. No per-click timestamps exist to independently validate chronology.'}
    prereg=out/'preregistered_expectations.json'
    if not prereg.exists(): save_json(prereg,stamp)
    save_json(out/'arguments.json',vars(args))
    tr,va,news,lookup,raw,news_ids=load_data(args.train,args.aux,args.fraction,args.subset_seed)
    print('DATA',len(tr),len(va),'PCA',args.pca_dim,'history',args.history_k,flush=True)
    for label,records in [('train',tr),('validation',va)]:
        pd.DataFrame([{k:v for k,v in r.items() if k not in ('history','news_ids','labels')} for r in records]).to_csv(out/(label+'_manifest.csv'),index=False)
    vectors=fit_representation(tr,raw,lookup,args.pca_dim,out)
    td=flatten(tr,news,lookup,vectors,args.history_k);vd=flatten(va,news,lookup,vectors,args.history_k)
    categories=sorted(td['df'].category.unique())
    counts=np.bincount(td['rows'],minlength=len(vectors));clicks=np.bincount(td['rows'],weights=td['y'],minlength=len(vectors))
    prior=td['y'].mean();tau=protocol['popularity_baseline']['tau'];heat=(clicks+tau*prior)/(counts+tau)
    np.savez(out/'popularity.npz',news_ids=news_ids,exposures=counts,clicks=clicks,global_ctr=prior,tau=tau)
    np.savez(out/'cosine_config.npz',history_k=-1 if args.history_k is None else args.history_k,dimension=vectors.shape[1])
    scores={'popularity':heat[vd['rows']],'cosine':vd['df'].cosine.to_numpy()}
    per=[];summary=[]
    for name,s in scores.items():
        m,v=evaluate(vd,s,name);per.append(m);summary.append(dict(model=name,lambda_=None,**v))
    for interaction in (False,True):
        (s,m,trial),trials=fit_ridge(td,vd,vectors,categories,interaction,args,out)
        name=trial['model'];scores[name]=s;per.append(m);summary.append(dict(model=name,lambda_=trial['lambda_'],**{k:trial[k] for k in ('auc','mrr','ndcg5','ndcg10')}))
    result=pd.DataFrame(summary);result.to_csv(out/'validation_results.csv',index=False)
    im=pd.concat(per,ignore_index=True);im.to_csv(out/'impression_metrics.csv',index=False)
    pred=vd['df'].copy()
    for name,s in scores.items():pred[name+'_score']=s
    pred['history_k']='all' if args.history_k is None else str(args.history_k)
    pred['representation']='raw384' if args.pca_dim is None else 'pca'+str(args.pca_dim)
    pred['news_seen_train']=counts[vd['rows']]>0
    pred.to_csv(out/'validation_predictions.csv.gz',index=False,compression='gzip')
    group_tables=[]
    for keys in [['model'],['model','seen_user_train'],['model','history_bucket'],['model','seen_user_train','history_bucket']]:
        g=im.groupby(keys,dropna=False)
        table=g[['auc','mrr','ndcg5','ndcg10']].mean().reset_index()
        table['impressions']=g.size().to_numpy();table['users']=g.user_id.nunique().to_numpy()
        table['grouping']='+'.join(keys);group_tables.append(table)
    pd.concat(group_tables,ignore_index=True).to_csv(out/'stratified_metrics.csv',index=False)
    intervals=[]
    a=im[im.model=='ridge_interaction'].set_index('impression_id')
    for comparison in ['ridge_content','cosine','popularity']:
        b=im[im.model==comparison].set_index('impression_id').loc[a.index]
        for metric in ['auc','mrr','ndcg5','ndcg10']:
            for unit in ['impression','user']:
                ci=paired_bootstrap(a[metric].to_numpy(),b[metric].to_numpy(),
                   users=a.user_id.to_numpy() if unit=='user' else None,repeats=args.bootstrap)
                intervals.append(dict(comparison='ridge_interaction - '+comparison,metric=metric,unit=unit,**ci))
    pd.DataFrame(intervals).to_csv(out/'paired_intervals.csv',index=False)
    from analyze import analyze
    analyze(td,vd,scores,im,news,out)
    save_json(out/'run_info.json',dict(started_utc=stamp['recorded_utc'],completed_utc=datetime.now(timezone.utc).isoformat(),
       seconds=time.perf_counter()-start,memory=peak_memory(),python=sys.version,executable=sys.executable,
       platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,threads=os.environ['OPENBLAS_NUM_THREADS'],
       train_zip_sha256=sha(args.train),aux_zip_sha256=sha(args.aux),
       train_impressions=len(tr),validation_impressions=len(va),train_candidates=len(td['y']),validation_candidates=len(vd['y']),
       E1_E2_labels_used=False,late_holdout_evaluated=False,
       optimization='L-BFGS-B exact full-data mean loss, batched matrix products; no stochastic subsampling',
       memory_note='Peak process working set on Windows, includes memory-mapped pages; not machine-wide peak'))
    print('FINAL RESULTS\n'+result.to_string(index=False),flush=True)


def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--train',required=True);p.add_argument('--aux',required=True);p.add_argument('--out',required=True)
    p.add_argument('--fraction',type=float,default=1.);p.add_argument('--subset-seed',type=int,default=20261208)
    p.add_argument('--history-k',type=int,default=None);p.add_argument('--pca-dim',type=int,default=None)
    p.add_argument('--batch-size',type=int,default=32768);p.add_argument('--maxiter',type=int,default=300)
    p.add_argument('--lambdas',nargs='+',type=float,default=None);p.add_argument('--bootstrap',type=int,default=2000)
    return p


if __name__=='__main__':
    run(parser().parse_args())
