"""Reload fitted models, verify saved scores, add subgroup CIs and handoff artifacts.
Run after train.py, or use run_baseline.py to run both with one command.
"""
import argparse
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
from shared import feature_batch,nested_impression_subsets,paired_bootstrap
from train import load_data,flatten,evaluate,save_json,sha


def verify_and_finalize(out_path,train_path=None,aux_path=None):
    started=time.perf_counter();out=Path(out_path)
    args=json.loads((out/'arguments.json').read_text(encoding='utf-8'))
    train_path=train_path or args['train'];aux_path=aux_path or args['aux']
    tr,va,news,lookup,vectors,news_ids=load_data(train_path,aux_path,args['fraction'],args['subset_seed'])
    if args['pca_dim'] is not None:
        with np.load(out/'pca.npz') as p:
            vectors=((vectors-p['mean'])@p['components']).astype(np.float32)
        vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
    data=flatten(va,news,lookup,vectors,args['history_k'])
    saved=pd.read_csv(out/'validation_predictions.csv.gz',dtype={'impression_id':str})
    assert saved[['impression_id','news_id']].equals(data['df'][['impression_id','news_id']])
    checks={}
    for name in ['ridge_content','ridge_interaction']:
        with np.load(out/(name+'.npz')) as model:
            categories=model['categories'].tolist();mapping={c:i for i,c in enumerate(categories)}
            cat=np.array([mapping.get(c,len(categories)) for c in data['df'].category])
            scores=np.empty(len(saved));batch=args['batch_size']
            for a in range(0,len(saved),batch):
                b=min(a+batch,len(saved));z=np.zeros((b-a,len(categories)+2),np.float32)
                z[np.arange(b-a),cat[a:b]]=1
                z[:,-1]=np.log1p(data['df'].title_length.to_numpy()[a:b])
                raw=feature_batch(vectors[data['rows'][a:b]],data['h'][data['group'][a:b]],z,name=='ridge_interaction')
                x=((raw-model['mean'])/model['scale']).astype(np.float32)
                scores[a:b]=(x@model['coef'].astype(np.float32)).astype(float)+model['intercept']
        error=float(np.max(abs(scores-saved[name+'_score'].to_numpy())))
        assert error<2e-5,(name,error)
        _,metric=evaluate(data,scores,name)
        checks[name]={'reload_max_score_error':error,'recomputed_metrics':metric}
    with np.load(out/'popularity.npz') as p:
        pop=(p['clicks']+float(p['tau'])*float(p['global_ctr']))/(p['exposures']+float(p['tau']))
        np.testing.assert_allclose(pop[data['rows']],saved.popularity_score,atol=1e-12)
    np.testing.assert_allclose(data['df'].cosine,saved.cosine_score,atol=1e-7)
    # Recompute all exported metrics from persisted score files, not in-memory training results.
    reevaluated=[]
    for name in ['popularity','cosine','ridge_content','ridge_interaction']:
        m,means=evaluate(data,saved[name+'_score'].to_numpy(),name)
        reevaluated.append(m)
        expected=pd.read_csv(out/'validation_results.csv').set_index('model').loc[name]
        np.testing.assert_allclose([means[k] for k in ['auc','mrr','ndcg5','ndcg10']],expected[['auc','mrr','ndcg5','ndcg10']].astype(float),atol=1e-12)
    im=pd.concat(reevaluated,ignore_index=True)
    # Main comparison, aligned by impression ID. Include both coarse and joint strata.
    a=im[im.model=='ridge_interaction'].set_index('impression_id')
    b=im[im.model=='ridge_content'].set_index('impression_id').loc[a.index]
    intervals=[]
    groups=[('all',np.ones(len(a),bool))]
    for seen in (True,False): groups.append(('seen='+str(seen),a.seen_user_train.to_numpy()==seen))
    for bucket in ['empty','short_1_5','long_6_plus']:
        groups.append(('history='+bucket,a.history_bucket.to_numpy()==bucket))
        for seen in (True,False):
            groups.append(('seen='+str(seen)+';history='+bucket,(a.history_bucket.to_numpy()==bucket)&(a.seen_user_train.to_numpy()==seen)))
    for label,mask in groups:
        aa,bb=a.loc[mask],b.loc[mask]
        for metric in ['auc','mrr','ndcg5','ndcg10']:
            for unit in ['impression','user']:
                result=paired_bootstrap(aa[metric],bb[metric],users=aa.user_id if unit=='user' else None,repeats=args['bootstrap'])
                intervals.append(dict(group=label,metric=metric,unit=unit,users=aa.user_id.nunique(),**result))
    pd.DataFrame(intervals).to_csv(out/'stratified_paired_intervals.csv',index=False)
    # Same candidate scores and labels, alternate order-independent tie seeds for reference robustness.
    from shared import impression_metrics
    tie_rows=[]
    for name in ['popularity','cosine']:
        for seed in [20261208,20261209,20261210]:
            values=[]
            for j,r in enumerate(data['records']):
                start,end=data['offsets'][j:j+2]
                values.append(impression_metrics(data['y'][start:end],saved[name+'_score'].to_numpy()[start:end],r['news_ids'],'train:'+r['impression_id'],seed=seed))
            tie_rows.append(dict(model=name,tie_seed=seed,**pd.DataFrame(values).mean().to_dict()))
    pd.DataFrame(tie_rows).to_csv(out/'tie_seed_sensitivity.csv',index=False)
    # Export all nested subset IDs, but do not execute Problem 3 experiments.
    selected=[]
    for seed in [20261208,20261209,20261210]:
        subsets=nested_impression_subsets([r['impression_id'] for r in tr],seed=seed)
        for fraction,ids in subsets.items():
            for iid in sorted(ids):selected.append(dict(source='train',impression_id=iid,fraction=fraction,subset_seed=seed))
    pd.DataFrame(selected).to_csv(out/'problem3_nested_subsets.csv.gz',index=False,compression='gzip')
    # All run records originate in the train package; explicitly materialize source key.
    for phase in ['train','validation']:
        path=out/(phase+'_manifest.csv');df=pd.read_csv(path,dtype={'impression_id':str})
        if 'source' not in df:df.insert(0,'source','train');df.to_csv(path,index=False)
    diagnostics={'validation_new_news_candidate_fraction':float((~saved.news_seen_train).mean()),
        'validation_new_news_unique_fraction':float((~saved.drop_duplicates('news_id').news_seen_train).mean()),
        'selected_lambdas':pd.read_csv(out/'validation_results.csv').set_index('model')['lambda_'].dropna().to_dict(),
        'validation_singleton_history_warning':'Unseen+empty group has only 26 users / 48 impressions in full-data run.',
        'selection_bias':'Hyperparameters selected on this validation set. Bootstrap CIs are exploratory/conditional, not selection-adjusted.',
        'late_holdout':'11/14 was not evaluated. It supports an independent temporal check after freezing the pipeline, not a guarantee of unbiasedness under time shift.',
        'E1_E2_labels_used':False}
    save_json(out/'diagnostics.json',diagnostics)
    save_json(out/'verification_results.json',{'status':'passed','models':checks,
        'saved_score_metric_recalculation':'passed','reference_score_reload':'passed',
        'candidate_rows':len(saved),'impressions':len(va),'seconds':time.perf_counter()-started})
    print('VERIFIED',json.dumps(checks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--train');p.add_argument('--aux')
    a=p.parse_args();verify_and_finalize(a.out,a.train,a.aux)
