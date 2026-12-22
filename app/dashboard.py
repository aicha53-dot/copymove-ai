"""Streamlit presentation client. All predictions come from FastAPI."""
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT/'results/training_v5'
API = 'http://127.0.0.1:8014/api/demo'
NAMES = {'SIFT':'SIFT + RANSAC', 'M2':'U-Net', 'M4':'Similarity U-Net'}
CASES = {'Authentique':'002_O', 'Copie simple · translation':'002_F',
         'Rotation':'058_F', 'Cas difficile · changement d’échelle':'094_F',
         'Limite · fausse alerte':'025_O'}
PAGES = ['Accueil','Analyse forensic','Comparaison des méthodes','Laboratoire Computer Vision',
         'Résultats expérimentaux','Architecture et méthodologie']
st.set_page_config(page_title='CopyMove Forensic AI', layout='wide')
st.markdown("""<style>
.block-container{max-width:1380px;padding-top:3.4rem}
h1,h2,h3{letter-spacing:-.035em}
[data-testid="stSidebar"]{border-right:1px solid #204059}
[data-testid="stMetric"]{border-top:2px solid #43d9ee;padding:14px;background:#10263b;border-radius:8px}
.kicker{color:#67e4ef;letter-spacing:.18em;font:600 12px monospace;margin-bottom:12px}
</style>""", unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<h2 style="color:#67e4ef">CopyMove</h2>Forensic AI',unsafe_allow_html=True)
    st.divider()
    page = st.radio('Navigation', PAGES, label_visibility='collapsed')
    st.divider()
    st.caption('EMSI   /   PROJET 13   /   V5')
    st.write('Aicha EL BEKALI  \nMalak ACHARI')
st.markdown(f'<div class="kicker">LABORATOIRE D’INVESTIGATION NUMÉRIQUE   /   0{PAGES.index(page)+1}</div>', unsafe_allow_html=True)
st.title(page if page != PAGES[0] else 'CopyMove Forensic AI')


def examples():
    return pd.read_csv(ROOT/'data/processed/v5/fold1_outer.csv').set_index('sample_id')


def home():
    st.subheader('Comment repérer une copie à l’intérieur d’une image ?')
    st.write('Pour cacher un objet ou le multiplier, on peut copier une région et la coller ailleurs dans la même photo. Notre objectif est de détecter cette manipulation et de localiser les deux régions sans disposer de l’original.')
    rows = examples()
    for col, key, title in zip(st.columns(3), ['002_O','002_F','002_F'],
                               ['01   Original','02   Copie déplacée','03   Annotation de référence']):
        row = rows.loc['CoMoFoD_'+key]
        if title.startswith('03'):
            col.image(np.asarray(Image.open(ROOT/row.mask_union_path))*255, caption=title, width='stretch')
        else:
            col.image(str(ROOT/row.image_path), caption=title, width='stretch')
    st.caption('CoMoFoD · paire 002 · La zone blanche indique les régions annotées.')
    st.info('Dans Analyse forensic, importez une photo ou choisissez un exemple. Lancez SIFT + RANSAC, puis confrontez sa localisation à celles de U-Net et Similarity U-Net dans Comparaison des méthodes.')
    st.write('EMSI · Computer Vision et Déploiement d’applications intelligentes · Aicha EL BEKALI et Malak ACHARI')


def results():
    st.write('CoMoFoD · 153 paires équilibrées · 306 images · 19 scènes regroupées · 3 plis externes. Apprentissage, calibration et évaluation sont séparés par composante. Les variantes servent uniquement à l’apprentissage.')
    def table(name):
        return pd.read_csv(V5/'summary'/f'{name}.csv').replace({'model':NAMES})
    macro = table('macro').set_index('model')
    for col, (name, row) in zip(st.columns(3), macro.iterrows()):
        col.metric(name+' · exactitude équilibrée', f'{row.balanced:.2%}')
    st.warning('Aucune méthode ne remplit tous les critères. SIFT dépasse le plafond de 25 % de fausses alertes. Les six réseaux ont échoué en calibration et restent diagnostiques.')
    st.caption('Moyennes par scène à poids égal. Précision, rappel et FPR concernent les décisions image. Dice et IoU mesurent la localisation sur les falsifications, même en cas de décision négative.')
    for tab, name in zip(st.tabs(['Global','Par pli','Par scène','Apprentissage']), ['macro','fold_macro','scenes','history']):
        with tab:
            if name == 'history':
                run = st.selectbox('Réseau et pli', [f'{m}_fold{k}' for m in ('M2','M4') for k in range(1,4)])
                hist = pd.read_csv(V5/run/'history.csv').set_index('epoch')
                st.line_chart(hist[['loss','val_loss']].rename(columns={'loss':'Apprentissage','val_loss':'Validation'}),x_label='Époque',y_label='Perte')
            else:
                df = table(name)
                fields = ['model','fold','scene','n','balanced','precision','recall','f1','fpr','dice','iou']
                st.dataframe(df[[k for k in fields if k in df]].rename(columns=dict(model='Méthode',fold='Pli',scene='Scène',balanced='Exact. équilibrée',precision='Précision',recall='Rappel',fpr='FPR',dice='Dice',iou='IoU')),hide_index=True)
    st.write('**Observation.** SIFT obtient le meilleur Dice. M4 gagne en exactitude équilibrée sur M2, sans gain de Dice macro. Parmi les 306 images, 32 ont déjà servi à la validation historique de SIFT. La comparaison ne démontre donc pas une généralisation à un corpus indépendant.')
    st.write('**Hypothèse.** La cohérence géométrique peut favoriser SIFT sur les copies texturées. Les motifs naturellement répétés peuvent aussi provoquer de fausses alertes.')


def architecture():
    st.info('Image → Prétraitement → Détection → Post-traitement → Résultat forensic → Streamlit')
    for title, body in [
        ('01   FastAPI · acquisition','Streamlit transmet les octets au serveur local. FastAPI vérifie le format et les dimensions. OpenCV décode en BGR puis convertit en RGB. La démonstration calcule systématiquement la référence SIFT.'),
        ('02   SIFT + RANSAC','Gris → côté maximal 512 px → descripteurs SIFT → appariement interne → estimation affine robuste → supports locaux et fermeture morphologique. Huit correspondances cohérentes déclenchent une alerte.'),
        ('03   U-Net · M2','Filtre médian 3 × 3 → entrée 256 × 256 normalisée → encodeur convolutif → décodeur avec connexions directes. Une tête décide pour l’image, une autre segmente les pixels. Sigmoïde puis interpolation bilinéaire de la carte à la taille originale.'),
        ('04   Similarity U-Net · M4','M4 enrichit les caractéristiques avec les quatre meilleures similarités cosinus hors voisinage immédiat. Une convolution 1 × 1 fusionne les canaux.'),
        ('05   Déploiement local','Les poids V5 du pli 1 sont vérifiés par empreinte et conservés en mémoire sur CUDA si disponible, sinon sur CPU. Les seuils de repli image et pixel valent 0,50. Aucun apprentissage en ligne. Streamlit reçoit décisions, masques, superpositions et durées. Les annotations restent côté interface.')]:
        with st.container(border=True):
            st.subheader(title)
            st.write(body)


def decode(encoded):
    return base64.b64decode(encoded)


def laboratory(out):
    exp = out['explanation']
    st.write('**Pipeline SIFT** · Le tableau RGB contient trois intensités sur 8 bits par pixel. La conversion en gris précède la réduction par interpolation d’aire si le côté dépasse 512 px.')
    cols = st.columns(3)
    previews = out['preprocessing']['images']
    cols[0].image(decode(previews['gray']),caption='Gris · taille native')
    if exp['available']:
        cols[1].image(decode(exp['points_png']),caption=f"{exp['keypoints']} points d’intérêt")
        cols[2].image(decode(exp['matches_png']),caption=f"{exp['accepted']} paires retenues sur {exp['candidates']}")
    else:
        st.warning(exp['note'])
    st.write('Les descripteurs résument les gradients locaux. Le matching compare des points éloignés dans la même image. RANSAC recherche une transformation affine cohérente, compatible notamment avec translation, rotation ou changement d’échelle. Les tracés sont recalculés et contrôlés par comptage.')
    st.image(decode(out['entries']['SIFT']['mask_png']),caption='Segmentation binaire après fermeture morphologique et retour au format natif par voisin le plus proche',width=320)
    st.subheader('Atelier pédagogique')
    st.caption('Ces trois filtres illustrent le prétraitement. Ils ne sont pas appliqués à SIFT. Les réseaux utilisent un médian 3 × 3 puis apprennent des filtres par convolution pour segmenter les régions.')
    for col, key, label in zip(st.columns(3), ['clahe','gaussian','median'], ['Contraste local','Gaussien 5 × 5','Médian 5 × 5']):
        col.image(decode(previews[key]),caption=label)


def pixel_scores(mask, truth):
    a = np.asarray(Image.open(io.BytesIO(mask))) > 0
    b = np.asarray(Image.open(truth)) > 0
    if a.shape != b.shape:
        st.warning('Dimensions incompatibles avec la référence.')
        return
    tp = (a & b).sum()
    def ratio(n,d):
        return f'{n/d:.3f}' if d else '—'
    st.caption('Pixels · — si dénominateur nul')
    st.write(f'Dice {ratio(2*tp,a.sum()+b.sum())} · IoU {ratio(tp,(a|b).sum())}  \nPrécision {ratio(tp,a.sum())} · Rappel {ratio(tp,b.sum())}')


def work():
    lab, compare = page == PAGES[3], page == PAGES[2]
    source = st.selectbox('Source', [*CASES,'Importer une image'],index=1,key='source')
    truth = None
    if source in CASES:
        row = examples().loc['CoMoFoD_'+CASES[source]]
        data = (ROOT/row.image_path).read_bytes()
        truth = ROOT/row.mask_union_path
        st.caption('CoMoFoD · '+CASES[source]+' · pli externe 1')
    else:
        upload = st.file_uploader('PNG, JPEG, TIFF ou BMP · 10 Mio maximum',type=['png','jpg','jpeg','tif','tiff','bmp'])
        if not upload:
            return
        data = upload.getvalue()
    with Image.open(io.BytesIO(data)) as im:
        if im.width*im.height > 16000000 or im.n_frames != 1:
            st.warning('Choisissez une image unique de 16 mégapixels maximum.')
            return
        original = ImageOps.exif_transpose(im).convert('RGB')
        fmt = im.format
    status = requests.get(API,timeout=30)
    status.raise_for_status()
    available = status.json()
    if not available['SIFT']:
        st.error('Configuration SIFT indisponible. Vérifiez les artefacts V5.')
        return
    left, right = st.columns([1,2])
    left.image(original, caption=f'{fmt} · {original.width} × {original.height} px',width='stretch')
    with right:
        for key, ok in available.items():
            if not ok:
                st.warning(NAMES[key]+' indisponible')
        model = 'all' if compare else 'SIFT'
        if not (lab or compare):
            model = st.selectbox('Méthode',[k for k in NAMES if available[k]],format_func=NAMES.get)
        st.caption('SIFT sur CPU · Réseaux V5 du pli 1 à titre diagnostique. La décision image et le masque sont indépendants.')
        st.write('Une absence de détection ne prouve pas l’authenticité.')
        token = (hashlib.sha256(data).hexdigest(),model,lab)
        if st.button('Lancer l’analyse', type='primary'):
            st.session_state.pop('last',None)
            with st.spinner('Analyse locale en cours…'):
                r = requests.post(API,params=dict(model=model,details=lab),data=data,
                                  headers={'Content-Type':'application/octet-stream'},timeout=120)
                if not r.ok:
                    st.error('Résultat non concluant. '+str(r.json().get('detail','Erreur du serveur.')))
                    return
                st.session_state.last = (token,r.json())
    saved, out = st.session_state.get('last',(None,None))
    if token != saved:
        return
    st.divider()
    if lab:
        laboratory(out)
        return
    cols = st.columns(4 if compare else 1)
    if compare:
        cols[0].subheader('Original')
        cols[0].image(decode(out['original_png']))
        if truth:
            cols[0].image(np.asarray(Image.open(truth))*255,caption='Référence annotée')
    for col, tag in zip(cols[1:] if compare else cols, NAMES if compare else [model]):
        with col:
            st.subheader(NAMES[tag])
            if tag in out['errors']:
                st.error(out['errors'][tag])
                continue
            item = out['entries'][tag]
            report = item['report']
            if report['prediction']:
                st.warning('Indices de duplication détectés.')
            else:
                st.info('Aucun indice de duplication détecté.')
            st.caption(f"{report['latence_detecteur_ms']:.1f} ms · {report.get('device','cpu').upper()} · détecteur seul")
            panels = [col,col] if compare else st.columns(2)
            for panel,key,label in zip(panels,['overlay_png','mask_png'],['Superposition','Masque']):
                blob = decode(item[key])
                panel.image(blob,caption=label,width='stretch')
                panel.download_button(label+' PNG',blob,f'{tag}_{key}.png','image/png',key=tag+key)
            if truth:
                pixel_scores(blob,truth)
            st.download_button('Rapport JSON',json.dumps(report,ensure_ascii=False,indent=2),tag+'.json','application/json',key=tag)


try:
    {PAGES[0]:home,PAGES[4]:results,PAGES[5]:architecture}.get(page,work)()
except requests.RequestException:
    st.error('Résultat non concluant. Vérifiez FastAPI sur le port 8014.')
except (OSError, ValueError, Image.DecompressionBombError, KeyError, SyntaxError):
    st.error('Image illisible ou fichier local absent ou incompatible. Vérifiez la source sélectionnée.')
