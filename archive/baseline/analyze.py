"""Training-only descriptive analysis; validation-only illustrative error cases."""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shared import paired_bootstrap


def rate_table(df,keys):
    table=df.groupby(keys,observed=True).agg(exposures=('label','size'),clicks=('label','sum')).reset_index()
    table['ctr']=table.clicks/table.exposures
    return table


def analyze(td,vd,scores,metrics,news,out):
    folder=out/'analysis';folder.mkdir(exist_ok=True)
    train=td['df'].copy()
    category=rate_table(train,['category']).sort_values('exposures',ascending=False)
    subcategory=rate_table(train,['category','subcategory']).sort_values('exposures',ascending=False)
    category.to_csv(folder/'category_ctr.csv',index=False)
    subcategory.to_csv(folder/'subcategory_ctr.csv',index=False)
    edges=np.unique(np.quantile(train.title_length,[0,.2,.4,.6,.8,1.]))
    edges[0]=-np.inf;edges[-1]=np.inf
    train['length_bin']=pd.cut(train.title_length,edges,include_lowest=True).astype(str)
    overall=rate_table(train,['length_bin'])
    within=rate_table(train,['category','length_bin'])
    overall.to_csv(folder/'title_length_ctr.csv',index=False)
    within.to_csv(folder/'title_length_within_category.csv',index=False)
    # Direct standardization on categories with >=100 exposures in every length bin.
    n_bins=train.length_bin.nunique()
    sufficient=within.groupby('category').filter(lambda g:len(g)==n_bins and g.exposures.min()>=100)
    eligible=sorted(sufficient.category.unique())
    weights=train[train.category.isin(eligible)].category.value_counts(normalize=True)
    common_raw=rate_table(train[train.category.isin(eligible)],['length_bin'])
    common_raw.to_csv(folder/'title_length_common_support_raw.csv',index=False)
    adjusted=[]
    for bin_name,g in sufficient.groupby('length_bin'):
        adjusted.append(dict(length_bin=bin_name,category_standardized_ctr=float(sum(weights[r.category]*r.ctr for r in g.itertuples())),
                             categories=len(eligible)))
    adjusted=pd.DataFrame(adjusted);adjusted.to_csv(folder/'title_length_category_standardized.csv',index=False)
    # Fixed bin ordering in figures; retain actual numeric interval labels.
    bin_order=[str(x) for x in pd.cut(train.title_length,edges,include_lowest=True).cat.categories]
    nonempty=train[train.history_length>0].copy()
    nonempty['similarity_bin']=pd.cut(nonempty.cosine,[-1,-.1,0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.00001])
    rate_table(nonempty,['similarity_bin']).to_csv(folder/'similarity_ctr.csv',index=False)
    similarity_by_label=nonempty.groupby('label').cosine.describe(percentiles=[.1,.25,.5,.75,.9])
    similarity_by_label.to_csv(folder/'similarity_by_label.csv')
    deltas=[]
    for j,r in enumerate(td['records']):
        if not r['history']:continue
        a,b=td['offsets'][j:j+2];y=td['y'][a:b].astype(bool);s=td['df'].cosine.to_numpy()[a:b]
        if y.any() and (~y).any():
            deltas.append(dict(impression_id=r['impression_id'],user_id=r['user_id'],delta=float(s[y].mean()-s[~y].mean())))
    delta=pd.DataFrame(deltas);delta.to_csv(folder/'within_impression_similarity_difference.csv',index=False)
    ci=paired_bootstrap(delta.delta.to_numpy(),np.zeros(len(delta)),users=delta.user_id.to_numpy())
    summary={'training_impressions':len(td['records']),'training_candidates':len(train),
       'similarity_clicked_mean':float(nonempty.loc[nonempty.label==1,'cosine'].mean()),
       'similarity_unclicked_mean':float(nonempty.loc[nonempty.label==0,'cosine'].mean()),
       'within_impression_similarity_difference_user_bootstrap':ci,
       'title_length_bin_edges':['-inf']+edges[1:-1].tolist()+['inf'],
       'title_standardization_categories':eligible,
       'title_standardization_exposure_fraction':float(train.category.isin(eligible).mean()),
       'causal_claim':False,'analysis_population':'training only; empty history excluded from semantic comparisons'}
    (folder/'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.size':10,'figure.dpi':130,'savefig.dpi':160})
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    cat=category.sort_values('ctr')
    axs[0].barh(cat.category,cat.ctr*100,color='#287f8e');axs[0].set_xlabel('Click rate (%)');axs[0].set_title('Training: category click rates')
    axs[1].barh(cat.category,cat.exposures,color='#77899b');axs[1].set_xlabel('Candidate exposures');axs[1].set_title('Training: supporting sample sizes')
    axs[1].ticklabel_format(axis='x',style='sci',scilimits=(3,3))
    for i,row in enumerate(cat.itertuples()):
        if row.exposures<100:
            axs[0].patches[i].set_color('#cccccc');axs[0].patches[i].set_hatch('//')
    fig.savefig(folder/'01_category.png');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for label,color in [(0,'#77899b'),(1,'#d48632')]:
        axs[0].hist(nonempty.loc[nonempty.label==label,'cosine'],bins=np.linspace(-.1,.9,51),density=True,
              histtype='step',linewidth=1.8,label='Clicked' if label else 'Not clicked',color=color)
    axs[0].set(xlabel='History-candidate cosine similarity',ylabel='Density',title='Nonempty histories: candidate distributions');axs[0].legend()
    axs[1].hist(delta.delta,bins=50,color='#287f8e');axs[1].axvline(0,color='black',linewidth=1)
    axs[1].set(xlabel='Mean clicked similarity - mean unclicked similarity',ylabel='Impressions',title='Paired within each training impression')
    fig.savefig(folder/'02_similarity.png');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    x=np.arange(len(bin_order));raw_rates=overall.set_index('length_bin').reindex(bin_order).ctr
    axs[0].plot(x,raw_rates*100,'o--',alpha=.6,label='All categories (descriptive)')
    axs[0].plot(x,common_raw.set_index('length_bin').reindex(bin_order).ctr*100,'^-',label='Raw CTR (common support)')
    if not adjusted.empty:axs[0].plot(x,adjusted.set_index('length_bin').reindex(bin_order).category_standardized_ctr*100,'s-',label='Fixed category mix (common support)')
    axs[0].legend(fontsize=8);axs[0].set_title('Title length association and category mix')
    for c in category.head(5).category:
        rates=within[within.category==c].set_index('length_bin').reindex(bin_order).ctr
        axs[1].plot(x,rates*100,'o-',label=c)
    axs[1].legend(fontsize=8);axs[1].set_title('Within the five most exposed categories')
    for ax in axs:
        ax.set_xticks(x,bin_order,rotation=25,ha='right');ax.set_ylabel('Click rate (%)');ax.set_xlabel('Title word-count bin')
    fig.savefig(folder/'03_title_length.png');plt.close(fig)
    # Transparent selection rule: worst/best changes vs content model, not typicality claims.
    m=metrics.pivot(index='impression_id',columns='model',values='ndcg10')
    m['delta']=m.ridge_interaction-m.ridge_content
    selected=[('worst_vs_content',i) for i in m.sort_values(['delta']).head(5).index]
    selected += [('best_vs_content',i) for i in m.sort_values(['delta']).tail(5).index]
    case_rows=[];records={r['impression_id']:r for r in vd['records']}
    for case_type,iid in selected:
        mask=vd['df'].impression_id==iid;frame=vd['df'].loc[mask].copy()
        for name,s in scores.items():frame[name+'_score']=s[mask.to_numpy()]
        frame['title']=[news[n]['title'] for n in frame.news_id]
        frame['case_type']=case_type;frame['ndcg10_delta']=float(m.loc[iid,'delta'])
        frame['history_categories']=json.dumps(pd.Series([news[n]['category'] for n in records[iid]['history'] if n in news],dtype=str).value_counts().head(5).to_dict(),default=int)
        case_rows.append(frame)
    pd.concat(case_rows,ignore_index=True).to_csv(folder/'validation_cases.csv',index=False,encoding='utf-8-sig')
