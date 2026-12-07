"""Figures displayed in the report and saved as PNG/SVG."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .analysis import OUT,GROUPS

COLORS=['#2463a0','#53a5cf','#dc8b37','#9e3b2e']
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':160,'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'bold','figure.constrained_layout.use':True})


def save(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.png',bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight')
    # Explicit PNG display also embeds figures when a noninteractive backend is used.
    from IPython.display import Image
    return Image(filename=str(OUT/'figures'/f'{name}.png'))


def projection_figure(table):
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,field,title,names,colors in [
        (axes[0],'label_corrected','Bird class',['landbird','waterbird'],['#377eb8','#e08032']),
        (axes[1],'place','Background',['land','water'],['#a77b45','#398fb5']),
        (axes[2],'correct','Prediction',['wrong','correct'],['#bd4141','#599b67'])]:
        for val in [0,1]:
            part=table[table[field]==val]
            ax.scatter(part.PC1,part.PC2,s=24,alpha=.8,color=colors[val],label=names[val],edgecolors='white',linewidths=.3)
        ax.set(title=title,xlabel='PC1',ylabel='PC2');ax.legend(fontsize=9)
    fig.suptitle('Same image embeddings and PCA coordinates, three views of the metadata',fontsize=13)
    return save(fig,'fig1_representation_map')


def distance_figure(sample,embed):
    from .analysis import cosine_distances
    subset=pd.concat([g.sort_values('idx').head(12) for _,g in sample.groupby('group_id')])
    d=cosine_distances(embed[subset.idx])
    fig,ax=plt.subplots(figsize=(8,6)); artist=ax.imshow(d,cmap='magma',vmin=0,vmax=float(np.quantile(d,.98)))
    for boundary in [11.5,23.5,35.5]:ax.axhline(boundary,color='white',lw=1);ax.axvline(boundary,color='white',lw=1)
    ticks=[5.5,17.5,29.5,41.5];labels=['L / land','L / water','W / land','W / water']
    ax.set_xticks(ticks,labels);ax.set_yticks(ticks,labels)
    ax.set(title='Original 512-D cosine distances (12 fixed images per subgroup)',xlabel='Image, ordered by subgroup then original ID')
    fig.colorbar(artist,ax=ax,label='Cosine distance (color clipped at 98th percentile)')
    subset[['image_id','species','group']].to_csv(OUT/'tables/heatmap_image_order.csv',index=False)
    return save(fig,'fig2_cosine_distance_heatmap')


def examples_figure(sample,images):
    subset=sample.groupby('group_id',sort=True).head(2)
    fig,axes=plt.subplots(len(subset),2,figsize=(7,len(subset)*2.1),squeeze=False)
    for axrow,row in zip(axes,subset.itertuples()):
        for ax,condition in zip(axrow,['original','misleading_text']):
            ax.imshow(images[(row.image_id,condition)]);ax.axis('off')
            ax.set_title(f'{row.image_id} | {condition}\n{row.group}',fontsize=9)
    return save(fig,'fig3_paired_examples')


def text_figure(edits):
    conditions=['original','blank_band','neutral_text','correct_text','misleading_text']
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    data=[edits.loc[edits.condition==c,'delta_margin'] for c in conditions]
    axes[0].boxplot(data,tick_labels=['original','blank','neutral','correct','misleading'],showfliers=False)
    axes[0].axhline(0,color='grey',lw=.8);axes[0].set(ylabel='True-class logit margin change',title='Paired score changes (same 32 parents)')
    for g,part in edits.groupby('group_id'):
        means=part.groupby('condition').cosine_displacement.mean().reindex(conditions)
        axes[1].plot(range(5),means,'o-',label=GROUPS[g],color=COLORS[g])
    axes[1].set_xticks(range(5),['original','blank','neutral','correct','misleading'])
    axes[1].set(ylabel='1 - cosine(original, edited)',title='Representation displacement before projection')
    axes[1].legend(fontsize=8)
    return save(fig,'fig4_text_effects')


def attribution_figure(sample,images,maps,edits):
    # Fixed first two IDs per subgroup: selection does not use attribution strength.
    subset=sample.groupby('group_id',sort=True).head(2)
    fig,axes=plt.subplots(len(subset),3,figsize=(10,len(subset)*2.3),squeeze=False)
    scores=edits.set_index(['image_id','condition'])
    for axrow,row in zip(axes,subset.itertuples()):
        conditions=['original','misleading_text']
        limit=max(np.quantile(np.abs(maps[(row.image_id,c)]),.99) for c in conditions)
        for ax,c in zip(axrow[:2],conditions):
            ax.imshow(images[(row.image_id,c)])
            a=maps[(row.image_id,c)];alpha=np.minimum(np.abs(a)/max(limit,1e-10),1)*.8
            ax.imshow(a,cmap='RdBu_r',vmin=-limit,vmax=limit,alpha=alpha)
            result=scores.loc[(row.image_id,c)]
            ax.set_title(f'{row.image_id}: {c}\nmargin {result.margin:.2f}, pred {int(result.predicted_label)}',fontsize=9);ax.axis('off')
        ax=axrow[2]
        a=maps[(row.image_id,'misleading_text')]-maps[(row.image_id,'original')]
        lim=max(np.quantile(np.abs(a),.99),1e-10)
        im=ax.imshow(a,cmap='RdBu_r',vmin=-lim,vmax=lim)
        ax.axhline(193.5,color='black',lw=.7);ax.set_title('Attribution difference\nmisleading minus original',fontsize=9);ax.axis('off')
    fig.suptitle('Signed integrated gradients: red supports true-class margin; blue opposes it\nShared scale within each original/edited pair; 99th-percentile clipping',fontsize=12)
    return save(fig,'fig5_attribution_examples')


def attribution_summary_figure(diagnostics):
    conditions=['original','blank_band','neutral_text','misleading_text']
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    data=[diagnostics.loc[diagnostics.condition==c,'overlay_band_enrichment'] for c in conditions]
    axes[0].boxplot(data,tick_labels=['original','blank','neutral','misleading'],showfliers=False)
    axes[0].axhline(1,color='grey',ls='--');axes[0].set(title='Attribution in the fixed bottom band',ylabel='Absolute mass / region area fraction')
    for c,col in zip(conditions,['#777777','#c8ae77','#5d9c8b','#b54a50']):
        sub=diagnostics[diagnostics.condition==c]
        axes[1].scatter(sub.margin,sub.completeness_residual,s=18,alpha=.65,label=c,color=col)
    axes[1].axhline(0,color='grey',lw=.8);axes[1].set(title='Numerical completeness diagnostic',xlabel='True-class logit margin',ylabel='Sum(attribution) - (margin - reference margin)')
    axes[1].legend(fontsize=8)
    return save(fig,'fig6_attribution_summary')


def mask_sheet_figure(sample,images,mask_table,masks):
    # Contact sheet for the human mask check: every parent, mask outline in yellow.
    status=mask_table.set_index('image_id')
    fig,axes=plt.subplots(4,8,figsize=(16,8.6))
    for ax,row in zip(axes.flat,sample.itertuples()):
        ax.imshow(images[(row.image_id,'original')]);ax.contour(masks[row.image_id],levels=[.5],colors='yellow',linewidths=1)
        s=status.loc[row.image_id]
        ax.set_title(f'{row.image_id} | {row.group}\narea {s.mask_area:.0%}, {"clean" if s.mask_clean else "NOT clean"}',
                     fontsize=7,color='black' if s.mask_used else '#bd4141');ax.axis('off')
    fig.suptitle('Bird masks (rembg U2-Net) on the model canvas; red titles are excluded',fontsize=12)
    return save(fig,'fig8_bird_mask_sheet')


def bird_attribution_figure(bird_attr,interventions):
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    original=bird_attr[(bird_attr.condition=='original')&bird_attr.completeness_pass]
    for g in range(4):
        part=original[original.group_id==g]
        for correct,marker in [(True,'o'),(False,'x')]:
            sub=part[part.correct==correct]
            axes[0].scatter(g+np.linspace(-.15,.15,len(sub)),sub.bird_enrichment,
                            marker=marker,color=COLORS[g],s=30)
    axes[0].axhline(1,color='grey',ls='--');axes[0].set_xticks(range(4),['L / land','L / water','W / land','W / water'])
    axes[0].set(title='Attribution on the bird (originals)',ylabel='Bird share of |attribution| / bird area share')
    axes[0].scatter([],[],marker='o',color='grey',label='correct');axes[0].scatter([],[],marker='x',color='grey',label='wrong');axes[0].legend(fontsize=8)
    pivot=bird_attr[bird_attr.completeness_pass].pivot(index='image_id',columns='condition',values='bird_mass_share')
    groups=bird_attr.drop_duplicates('image_id').set_index('image_id').group_id
    for image_id,r in pivot.dropna().iterrows():
        axes[1].plot([0,1],[r.original,r.misleading_text],'-o',color=COLORS[groups[image_id]],alpha=.6,ms=3)
    axes[1].set_xticks([0,1],['original','misleading text']);axes[1].set_xlim(-.3,1.3)
    axes[1].set(title='Share of |attribution| on the bird',ylabel='Bird share of |attribution|')
    per_parent=interventions[interventions.replacement=='blur'].groupby(['image_id','condition','region']).margin_drop.mean().unstack('region').reset_index()
    for condition,col in [('original','#377eb8'),('misleading_text','#c05a40')]:
        part=per_parent[per_parent.condition==condition]
        axes[2].scatter(part.background,part.bird,color=col,s=20,alpha=.75,label=condition)
    values=per_parent[['bird','background']].to_numpy();lo,hi=np.nanmin(values),np.nanmax(values)
    axes[2].plot([lo,hi],[lo,hi],'--',color='grey')
    axes[2].set(xlabel='Shape-matched background blurred: margin drop',ylabel='Bird blurred: margin drop',title='Blurring the bird vs. the same area of background')
    axes[2].legend(fontsize=8)
    return save(fig,'fig9_bird_attribution')


def intervention_figure(patches):
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    correlations=[]
    for (image_id,condition,replacement),part in patches.groupby(['image_id','condition','replacement']):
        correlation=part.attribution_signed.rank().corr(part.margin_drop.rank())
        correlations.append(dict(image_id=image_id,condition=condition,replacement=replacement,spearman=correlation))
    corr=pd.DataFrame(correlations);corr.to_csv(OUT/'tables/attribution_occlusion_correlations.csv',index=False)
    labels=[];data=[]
    for replacement in ['grey','blur']:
        for condition in ['original','misleading_text']:
            data.append(corr.loc[(corr.condition==condition)&(corr.replacement==replacement),'spearman'])
            labels.append(f'{replacement}\n{condition.replace("_text","")}')
    axes[0].boxplot(data,tick_labels=labels,showfliers=False);axes[0].axhline(0,color='grey',lw=.8)
    axes[0].set(title='Signed attribution vs. margin drop',ylabel='Per-parent Spearman correlation, 49 patches')
    for ax,replacement in zip(axes[1:],['grey','blur']):
        parent=[]
        for (image_id,condition),part in patches[patches.replacement==replacement].groupby(['image_id','condition']):
            parent.append(dict(image_id=image_id,condition=condition,
                top=part.loc[part.top5,'margin_drop'].abs().mean(),random=part.loc[part.random5,'margin_drop'].abs().mean()))
        frame=pd.DataFrame(parent)
        for condition,col in [('original','#377eb8'),('misleading_text','#c05a40')]:
            part=frame[frame.condition==condition]
            ax.scatter(part.random,part.top,label=condition,color=col,s=20,alpha=.7)
        limit=max(frame.top.max(),frame.random.max())*1.05
        ax.plot([0,limit],[0,limit],'--',color='grey');ax.set(xlabel='Random 5 patches: mean |margin change|',ylabel='Top 5 attribution patches: mean |change|',title=f'Equal-area interventions: {replacement}')
        ax.legend(fontsize=8)
    return save(fig,'fig7_attribution_vs_occlusion'),corr
