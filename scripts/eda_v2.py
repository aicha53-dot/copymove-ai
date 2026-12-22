"""Descriptive only. Never include reserve imagery in the plots."""
from audit_v2 import CO,CV,OUT,AUD,EDA,save,cv2,np,pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG=EDA/'figures'
colors=['#0A8378','#3564B8','#D47828']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','figure.facecolor':'white'})


def emit(fig,name,title):
    fig.suptitle(title,fontsize=14,fontweight='bold',color='#17344c')
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(FIG/(name+'.png'),dpi=145,bbox_inches='tight')
    plt.close(fig)


def panel(data,name,title):
    fig,axes=plt.subplots(len(data),3,figsize=(10,3*len(data)),squeeze=False)
    for ax,(tag,r) in zip(axes,data):
        rgb=cv2.cvtColor(cv2.imread(r.image_path),cv2.COLOR_BGR2RGB)
        m=cv2.imread(r.mask_union_path,0)>0
        overlay=rgb.copy()
        overlay[m]=.5*rgb[m]+np.array([127,22,15])
        for a,x,l in zip(ax,[rgb,m,overlay],[f'{r.dataset} · {r.group_id}',f'Union · {100*m.mean():.2f} %',tag]):
            a.imshow(x,cmap='gray',interpolation='nearest')
            a.set_title(l,fontsize=9)
            a.axis('off')
    emit(fig,name,title)


def diagnostics():
    fig,axes=plt.subplots(1,4,figsize=(11,3.4))
    for ax,t in zip(axes,'OFMB'):
        x=cv2.imread(str(CO/f'099_{t}.png'))
        ax.imshow(x[:,:,::-1])
        ax.set_title(f'099_{t} · {len(np.unique(x.reshape(-1,3),axis=0))} couleurs')
        ax.axis('off')
    emit(fig,'local_C099','CoMoFoD · C099 exclu · grille native 512 × 512 px')
    bad=pd.read_csv(AUD/'coverage_pairs.csv').dropna(subset=['reason'])
    fig,axes=plt.subplots(len(bad),5,figsize=(12,15))
    for ax,g in zip(axes,bad.group):
        i=int(g[1:])
        for a,t in zip(ax,[f'image/{i}',f'image/{i}t',f'mask/{i}copy',f'mask/{i}forged',f'mask/{i}paste']):
            x=cv2.imread(str(CV/(t+'.tif')))
            a.imshow(x[:,:,::-1])
            a.axis('off')
            a.set_title(f"{t.split('/')[-1]} · {x.shape[1]} × {x.shape[0]}",fontsize=8)
    emit(fig,'local_coverage_mismatch','COVERAGE · neuf paires exclues · grilles natives (px), sans recalage')


def main():
    df=pd.read_csv(OUT/'unified_v2.csv')
    # NA1/2/3 mean noise addition, while a bare NA also marks missing metadata.
    df.loc[df.variant.str.startswith('NA',na=False),'degradation']='Noise (NA)'
    valid=df[~df.split.isin(['excluded','reserve'])]
    base=valid[valid.variant=='BASE']
    pos=base[base.label==1]
    datasets=list(base.dataset.unique())
    save(valid.groupby(['dataset','label','image_format','channels','depth']).size().reset_index(name='n'),EDA/'formats.csv')
    save(valid.groupby(['dataset','width','height']).size().reset_index(name='n'),EDA/'dimensions.csv')
    save(valid.groupby(['dataset','transformation','degradation','degradation_level'],dropna=False).size().reset_index(name='n'),EDA/'transformations.csv')
    save(valid.drop(columns='dataset').isna().groupby(valid.dataset).sum().reset_index(),EDA/'missing.csv')
    cols=['brightness','contrast','entropy','laplacian_var','noise_proxy','texture','edge_density','bytes','width','height']
    maskcols=['mask_pixels','mask_area_ratio','components','smallest_component','region_texture','source_pixels','destination_pixels']
    for label,frame,fields in [('base',base,cols),('all',valid,cols),('regions',pos,maskcols)]:
        save(frame.groupby('dataset')[fields].mean().reset_index(),EDA/(label+'_mean.csv'))
        save(frame.melt(id_vars=['dataset','label'],value_vars=fields).groupby(['dataset','label','variable']).value.describe().reset_index(),EDA/(label+'_stats.csv'))
    hist=np.concatenate([np.load(OUT/(n+'_hist.npy'),mmap_mode='r') for n in ('comofod','coverage','casia')])
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
    series=[]
    for ax,ds in zip(axes,datasets):
        part=base[base.dataset==ds]
        counts=hist[part.index].sum(0)
        for c,l,color in zip(counts,['R','V','B','Gris'],['#c84040','#178358','#4168c5','#343743']):
            ax.plot(range(256),100*c/c.sum(),label=l,color=color,linewidth=1)
            series.extend((ds,l,i,int(n)) for i,n in enumerate(c))
        ax.set(title=f'{ds} · n={len(part)}',xlabel='Intensité (0–255)',ylabel='Pixels (%)')
        ax.legend()
    save(pd.DataFrame(series,columns=['dataset','channel','level','pixels']),EDA/'histograms.csv')
    emit(fig,'histograms','Images BASE hors réserve · distributions pondérées par pixel')
    for key,frame,variables in [
        ('quality',base,[('brightness','Luminosité (0–255)'),('contrast','Contraste (écart type)'),('laplacian_var','Variance Laplacien (intensité²)'),('entropy','Entropie (bits)'),('noise_proxy','Bruit estimé (intensité)'),('edge_density','Fraction de contours')]),
        ('masks',pos,[('mask_area_ratio','Fraction de surface'),('components','Composantes (nombre)'),('region_texture','Texture locale (écart type)'),('mask_pixels','Surface (px)')])]:
        fig,axes=plt.subplots(2,len(variables)//2,figsize=(13,7))
        for ax,(field,title) in zip(axes.flat,variables):
            bp=ax.boxplot([frame.loc[frame.dataset==ds,field] for ds in datasets],patch_artist=True,showfliers=False)
            for patch,color in zip(bp['boxes'],colors):
                patch.set_facecolor(color)
            for line in bp['medians']:
                line.set_color('white')
            ax.set_xticks([1,2,3],datasets)
            ax.set_title(title)
        emit(fig,key,('Images BASE' if key=='quality' else 'Falsifications BASE')+' hors réserve · boîtes interquartiles, extrêmes masqués')
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for k,(title,data) in enumerate([
        ('Classes · images actives hors réserve',pd.crosstab(valid.dataset,valid.label).rename(columns={0:'Authentique',1:'Falsifiée'})),
        ('Scènes par partition · réserve incluse',pd.crosstab(df[df.split!='excluded'].scene_id,df[df.split!='excluded'].split).gt(0).sum().to_frame('Scènes')),
        ('Géométrie documentée · positifs BASE',pd.crosstab(pos.transformation,pos.dataset)),
        ('Exclusions · lignes ou identifiants rejetés',pd.read_csv(AUD/'exclusions.csv').groupby('exclusion_reason').size().to_frame('Rejets'))]):
        ax=axes.flat[k]
        data.plot.barh(ax=ax,color=colors)
        for bars in ax.containers:
            ax.bar_label(bars,padding=2,fontsize=8)
        ax.margins(x=.2)
        ax.set(title=title,xlabel='Effectif',ylabel='')
    emit(fig,'composition','CoMoFoD · COVERAGE · CASIA CMFD | inventaire V2')
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,ds,color in zip(axes,datasets,colors):
        part=base[base.dataset==ds]
        a=part.groupby(['width','height']).size().reset_index(name='n')
        ax.scatter(a.width,a.height,s=10+12*np.sqrt(a.n),alpha=.62,color=color)
        ax.set(xlim=(0,1200),ylim=(0,1200),xlabel='Largeur (px)',ylabel='Hauteur (px)',title=f'{ds} · n={len(part)}')
        ax.set_xlim(0,max(1200,a.width.max()+40))
        ax.set_ylim(0,max(1200,a.height.max()+40))
    emit(fig,'dimensions','Images BASE hors réserve · taille des points croissante avec l’effectif')
    panel([('Superposition',pos[pos.dataset==ds].iloc[0]) for ds in datasets],'local_examples','Trois falsifications BASE · grille image, union, superposition')
    small=pos.nsmallest(1,'mask_area_ratio').iloc[0]
    low=pos.nsmallest(1,'region_texture').iloc[0]
    ambiguous=pos[pos.dataset=='COVERAGE'].iloc[0]
    panel([('Petite union',small),('Faible texture',low),('Objets similaires',ambiguous)],'local_hard','Cas difficiles · trois falsifications BASE hors réserve')
    save(pd.concat([pos.nsmallest(10,'mask_area_ratio'),pos.nsmallest(10,'region_texture')]),EDA/'hard_cases.csv')
    versions=valid[(valid.dataset=='CoMoFoD') & (valid.variant!='BASE')].copy()
    versions['degradation']=versions.variant.str[:2]
    fig,ax=plt.subplots(figsize=(10,5))
    counts=pd.crosstab(versions.degradation,versions.degradation_level.astype(int))
    counts.index=counts.index.map(dict(BC='Luminosité',CA='Contraste',CR='Couleurs',IB='Flou',JC='JPEG',NA='Bruit'))
    counts.plot.barh(stacked=True,ax=ax,colormap='viridis')
    ax.set(xlabel='Nombre de vues dégradées',ylabel='')
    ax.legend(title='Niveau',ncol=3)
    emit(fig,'degradations','CoMoFoD · posttraitements des deux classes, hors C099 et BASE')
    diagnostics()


if __name__=='__main__':
    main()
