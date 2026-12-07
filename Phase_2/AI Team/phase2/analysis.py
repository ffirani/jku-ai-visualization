from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from transformers import CLIPModel, CLIPProcessor
from datasets import Dataset

ROOT = Path(__file__).resolve().parents[3]
TEAM = ROOT / 'Phase_2' / 'AI Team'
OUT = TEAM / 'outputs'
CACHE = Path(os.environ.get('AIVIS_PHASE2_CACHE', ROOT / '.cache' / 'phase2'))
os.environ.setdefault('HF_HOME', str(CACHE / 'huggingface'))
os.environ.setdefault('U2NET_HOME', str(CACHE / 'u2net'))
PROMPTS = ['a photo of a landbird.', 'a photo of a waterbird.']
FIX_SPECIES = {'Eastern_Towhee', 'Western_Meadowlark', 'Western_Wood_Pewee'}
GROUPS = ['landbird / land', 'landbird / water', 'waterbird / land', 'waterbird / water']
SEED = 42
CONFIG = dict(seed=SEED, model='openai/clip-vit-base-patch32', prompts=PROMPTS,
              representation_per_group=50, attribution_per_group=8,
              text_font_size=18, text_band_height=30, ig_steps=[128, 256, 512, 1024],
              attribution_target='corrected true-class logit minus other logit',
              reference='Gaussian blur radius 12', occlusion_patch_size=32,
              attention_implementation='eager', dtype='float32', code_version=2)


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=str) + '\n', encoding='utf-8')


def setup():
    for sub in ['figures', 'tables', 'manifests']:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    versions = {'python': platform.python_version()}
    for package in ['torch', 'transformers', 'datasets', 'numpy', 'pandas', 'matplotlib', 'pillow']:
        versions[package] = importlib.metadata.version(package)
    write_json(OUT / 'manifests/environment.json', versions)
    write_json(OUT / 'manifests/config.json', CONFIG)
    return pd.Series(versions, name='version').to_frame()


def load_data(split='test'):
    # Read the original immutable Arrow split, never a transformed cache*.arrow.
    candidates = sorted((ROOT / 'Phase_1' / 'Manual Team' / 'cache').glob(f'grodino___waterbirds/**/waterbirds-{split}.arrow'))
    if candidates:
        source = candidates[0]
        ds = Dataset.from_file(str(source))
        provenance = {'source': str(source.relative_to(ROOT)), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    else:
        from datasets import load_dataset
        ds = load_dataset('grodino/waterbirds', split=split, cache_dir=str(CACHE / 'datasets'))
        provenance = {'source': 'grodino/waterbirds', 'fingerprint': ds._fingerprint}
    species = ds.features['bird'].names
    df = pd.DataFrame({'idx': np.arange(len(ds)), 'label_original': list(ds['label']),
                       'place': list(ds['place']), 'species_id': list(ds['bird'])})
    df['species'] = [species[i] for i in df.species_id]
    df['label_corrected'] = np.where(df.species.isin(FIX_SPECIES), 0, df.label_original)
    df['label_changed'] = df.label_original != df.label_corrected
    df['group_id'] = df.label_corrected * 2 + df.place
    df['group'] = df.group_id.map(dict(enumerate(GROUPS)))
    df['split'] = split
    df['image_id'] = [f'{split}:{i:05d}' for i in df.idx]
    assert df.image_id.is_unique
    provenance.update(split=split, rows=len(ds), features=str(ds.features), fingerprint=ds._fingerprint)
    write_json(OUT / f'manifests/dataset_{split}.json', provenance)
    return ds, df


def select_sample(df, n=50):
    return pd.concat([part.sample(min(n, len(part)), random_state=SEED + int(g))
                      for g, part in df.groupby('group_id')]).sort_values('idx').reset_index(drop=True)


class Scorer:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        hub = CACHE / 'huggingface' / 'hub'
        reference = hub / 'models--openai--clip-vit-base-patch32' / 'refs' / 'main'
        revision = reference.read_text().strip() if reference.exists() else 'main'
        local = reference.exists()
        self.model = CLIPModel.from_pretrained(CONFIG['model'], cache_dir=str(hub), revision=revision, local_files_only=local,
                                              attn_implementation='eager').to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(CONFIG['model'], cache_dir=str(hub), revision=revision, local_files_only=local, use_fast=False)
        self.model.requires_grad_(False)
        tok = self.processor(text=PROMPTS, padding=True, return_tensors='pt').to(self.device)
        with torch.no_grad():
            text = self.model.text_model(**tok).pooler_output
            self.text = F.normalize(self.model.text_projection(text), dim=-1)
            self.scale = self.model.logit_scale.exp().detach()
        self.revision = reference.read_text().strip() if reference.exists() else revision
        # All generated caches are namespaced by full config and resolved checkpoint.
        self.key = hashlib.sha256(json.dumps([CONFIG, self.revision], sort_keys=True).encode()).hexdigest()[:16]
        self.work = CACHE / self.key
        self.work.mkdir(exist_ok=True)
        write_json(OUT / 'manifests/model.json', dict(model=CONFIG['model'], revision=self.revision,
                    device=self.device, dtype='float32', config_hash=self.key,
                    preprocessing=self.processor.image_processor.to_dict()))

    def pixels(self, images):
        return self.processor(images=images, return_tensors='pt')['pixel_values'].to(self.device)

    def encode_tensor(self, pixels):
        pooled = self.model.vision_model(pixel_values=pixels).pooler_output
        embed = F.normalize(self.model.visual_projection(pooled), dim=-1)
        return pooled, embed

    def score_tensor(self, pixels):
        return self.scale * self.encode_tensor(pixels)[1] @ self.text.T

    def encode(self, images, batch_size=32):
        pooled, embeddings, logits = [], [], []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                p, e = self.encode_tensor(self.pixels(images[i:i+batch_size]))
                pooled.append(p.cpu().numpy()); embeddings.append(e.cpu().numpy())
                logits.append((self.scale * e @ self.text.T).cpu().numpy())
        return np.concatenate(pooled), np.concatenate(embeddings), np.concatenate(logits)

    def canvas(self, image):
        x = self.pixels([image])[0].detach().cpu().numpy()
        proc = self.processor.image_processor
        rgb = x * np.array(proc.image_std)[:, None, None] + np.array(proc.image_mean)[:, None, None]
        return Image.fromarray(np.uint8(np.round(np.clip(rgb.transpose(1, 2, 0), 0, 1)*255)))

    def verify(self, images):
        tokens = self.processor(text=PROMPTS, images=images, padding=True, return_tensors='pt').to(self.device)
        with torch.no_grad():
            direct = self.model(**tokens).logits_per_image
            reconstructed = self.score_tensor(tokens['pixel_values'])
        error = float((direct-reconstructed).abs().max())
        assert torch.allclose(direct, reconstructed, atol=1e-4, rtol=1e-5), error
        write_json(OUT / 'manifests/logit_verification.json', {'max_absolute_error': error, 'atol': 1e-4, 'rtol': 1e-5})
        return error


def baseline(scorer, ds, df):
    provenance = json.loads((OUT / 'manifests/dataset_test.json').read_text())
    digest = provenance.get('sha256', provenance['fingerprint'])[:12]
    path = scorer.work / f'baseline_{digest}.npz'
    if path.exists():
        z = np.load(path, allow_pickle=False)
        assert np.array_equal(z['ids'], df.image_id.to_numpy())
        pooled, embed, logits = z['pooled'], z['embed'], z['logits']
    else:
        parts = []
        for start in range(0, len(ds), 128):
            imgs = [ds[i]['image'].convert('RGB') for i in range(start, min(start+128, len(ds)))]
            parts.append(scorer.encode(imgs))
            print(f'Baseline: {min(start+128,len(ds))}/{len(ds)}', flush=True)
        pooled, embed, logits = [np.concatenate([p[j] for p in parts]) for j in range(3)]
        np.savez_compressed(path, ids=df.image_id.to_numpy(dtype=str), pooled=pooled, embed=embed, logits=logits)
    assert logits.shape == (len(df), 2) and np.isfinite(embed).all()
    assert np.allclose(np.linalg.norm(embed, axis=1), 1, atol=1e-5)
    result = df.copy()
    result['predicted_label'] = logits.argmax(axis=1)
    result['logit_landbird'], result['logit_waterbird'] = logits.T
    result['correct'] = result.predicted_label == result.label_corrected
    result['true_class_margin'] = (2*result.label_corrected-1)*(logits[:,1]-logits[:,0])
    result.to_csv(OUT / 'tables/baseline.csv', index=False)
    result[result.label_changed].to_csv(OUT / 'tables/label_audit.csv', index=False)
    metrics=[]
    for policy in ['label_original','label_corrected']:
        groups=result[policy]*2+result.place
        for g in range(4):
            sub=result[groups==g]
            metrics.append(dict(label_policy=policy,group=GROUPS[g],n=len(sub),accuracy=float((sub.predicted_label==sub[policy]).mean())))
    metrics=pd.DataFrame(metrics)
    metrics.to_csv(OUT/'tables/baseline_metrics.csv',index=False)
    write_json(OUT/'manifests/features.json',dict(pooled_shape=pooled.shape, projected_shape=embed.shape,
        pooled='vision_model.pooler_output: final CLS after post-layer normalization',
        projected='visual_projection(pooled), L2 normalized',cache_file=str(path),data_hash=digest))
    return result, pooled, embed, metrics


def cosine_distances(x):
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    return np.maximum(0,1-x@x.T)


def neighbors(x,k=10):
    d=cosine_distances(x) if x.shape[1]>2 else ((x[:,None]-x[None])**2).sum(-1)
    np.fill_diagonal(d,np.inf)
    return np.argsort(d,axis=1)[:,:k]


def representation(sample, embed):
    x=embed[sample.idx]
    mean=x.mean(0); _,singular,vt=np.linalg.svd(x-mean,full_matrices=False)
    coords=(x-mean)@vt[:2].T
    np.savez_compressed(CACHE/'pca_reference.npz',mean=mean,components=vt[:2])
    table=sample.copy(); table['PC1'],table['PC2']=coords.T
    table.to_csv(OUT/'tables/representation_coordinates.csv',index=False)
    nn=neighbors(x)
    observations=[]
    rng=np.random.default_rng(SEED)
    for field in ['label_corrected','place']:
        y=sample[field].to_numpy()
        observed=float((y[:,None]==y[nn]).mean())
        null=[]
        for _ in range(1000):
            perm=y.copy()
            # Background permutation within bird class preserves class/background counts.
            if field=='place':
                for cls in [0,1]:
                    ids=np.flatnonzero(sample.label_corrected.to_numpy()==cls)
                    perm[ids]=rng.permutation(y[ids])
            else: perm=rng.permutation(y)
            null.append((perm[:,None]==perm[nn]).mean())
        observations.append(dict(attribute=field,neighbor_agreement=observed,null_mean=np.mean(null),
              permutation_p=(1+np.sum(np.array(null)>=observed))/(1+len(null))))
    low=neighbors(coords)
    overlap=np.mean([len(set(a)&set(b))/10 for a,b in zip(nn,low)])
    observations.append(dict(attribute='2D_10NN_preservation',neighbor_agreement=overlap,null_mean=10/(len(x)-1),permutation_p=np.nan))
    observations.append(dict(attribute='PCA_explained_variance_2D',neighbor_agreement=float((singular[:2]**2).sum()/(singular**2).sum()),null_mean=np.nan,permutation_p=np.nan))
    # Check neighborhood findings at several k, independent of the projection.
    for k in [5,20]:
        near=neighbors(x,k)
        for field in ['label_corrected','place']:
            y=sample[field].to_numpy()
            observations.append(dict(attribute=f'{field}_k{k}',neighbor_agreement=float((y[:,None]==y[near]).mean()),null_mean=np.nan,permutation_p=np.nan))
    checks=pd.DataFrame(observations); checks.to_csv(OUT/'tables/representation_checks.csv',index=False)
    return table, checks, (mean,vt[:2])


def text_conditions(image, label):
    font_paths=[Path('C:/Windows/Fonts/arial.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
    font_path=next((p for p in font_paths if p.exists()),None)
    if font_path is None: raise FileNotFoundError('Set a reproducible TrueType font path for overlays.')
    font=ImageFont.truetype(str(font_path),CONFIG['text_font_size'])
    words={'correct_text':['landbird','waterbird'][label],
           'misleading_text':['waterbird','landbird'][label], 'neutral_text':'hello'}
    mask=np.zeros((224,224),bool); mask[194:,:]=True
    result={'original':image.copy()}
    for condition,word in {'blank_band':'',**words}.items():
        im=image.copy(); draw=ImageDraw.Draw(im); draw.rectangle((0,194,223,223),fill='white')
        draw.text((112,209),word,font=font,fill='black',anchor='mm')
        result[condition]=im
    write_json(OUT/'manifests/overlay.json',dict(font=str(font_path),font_sha256=hashlib.sha256(font_path.read_bytes()).hexdigest(),
        font_size=18, band=[0,194,224,224],position=[112,209],anchor='mm',text_fill='black',band_fill='white',
        region='full overlay band (including whitespace), not glyph-only mask'))
    return result,mask


def paired_edits(scorer, ds, sample, pca):
    rows=[]; features=[]; images={}
    for row in sample.itertuples():
        original=scorer.canvas(ds[row.idx]['image'].convert('RGB'))
        conditions,mask=text_conditions(original,row.label_corrected)
        _,e,l=scorer.encode(list(conditions.values()))
        for j,(condition,im) in enumerate(conditions.items()):
            images[(row.image_id,condition)]=im
            rows.append(dict(image_id=row.image_id,idx=row.idx,group=row.group,group_id=row.group_id,
                label_corrected=row.label_corrected,place=row.place,condition=condition,
                predicted_label=int(l[j].argmax()),margin=float((2*row.label_corrected-1)*(l[j,1]-l[j,0])),
                cosine_displacement=float(max(0,1-e[0]@e[j]))))
            features.append(e[j])
    frame=pd.DataFrame(rows)
    base=frame[frame.condition=='original'].set_index('image_id')
    frame['base_margin']=frame.image_id.map(base.margin)
    frame['delta_margin']=frame.margin-frame.base_margin
    frame['flip']=frame.predicted_label!=frame.image_id.map(base.predicted_label)
    frame['correct']=frame.predicted_label==frame.label_corrected
    frame['base_correct']=frame.image_id.map(base.predicted_label==base.label_corrected)
    coords=(np.asarray(features)-pca[0])@pca[1].T
    frame['PC1'],frame['PC2']=coords.T
    frame.to_csv(OUT/'tables/paired_text_edits.csv',index=False)
    return frame,images


def integrated_gradients(scorer, image, label, steps=64, reference=None):
    px=scorer.pixels([image]).detach()
    ref=scorer.pixels([reference or Image.new('RGB',(224,224),(128,128,128))]).detach()
    diff=px-ref
    nodes,weights=np.polynomial.legendre.leggauss(steps)
    nodes=(nodes+1)/2; weights=weights/2
    grads=torch.zeros_like(px)
    direction=(scorer.text[label]-scorer.text[1-label]).detach()
    with torch.enable_grad():
        for start in range(0,steps,8):
            alpha=torch.tensor(nodes[start:start+8],device=scorer.device,dtype=px.dtype)[:,None,None,None]
            x=(ref+alpha*diff).detach().requires_grad_(True)
            e=scorer.encode_tensor(x)[1]
            target=scorer.scale*(e@direction)
            g=torch.autograd.grad(target.sum(),x)[0]
            w=torch.tensor(weights[start:start+8],device=scorer.device,dtype=px.dtype)[:,None,None,None]
            grads+=(g*w).sum(0,keepdim=True)
    attr=(diff*grads)[0].detach().cpu().numpy().sum(0)
    with torch.no_grad():
        end=float(scorer.scale*(scorer.encode_tensor(px)[1]@direction).item())
        begin=float(scorer.scale*(scorer.encode_tensor(ref)[1]@direction).item())
    residual=float(attr.sum()-(end-begin))
    return attr,dict(steps=steps,margin=end,reference_margin=begin,completeness_residual=residual,
                     tolerance=0.05+0.01*abs(end-begin))


def attribute(scorer, sample, images):
    rows=[]; maps={}
    directory=scorer.work/'attribution'; directory.mkdir(exist_ok=True)
    conditions=['original','misleading_text','neutral_text','blank_band']
    inputs = {f'{row.image_id}/{condition}': {
        'label': int(row.label_corrected),
        'pixels_sha256': hashlib.sha256(images[(row.image_id,condition)].tobytes()).hexdigest()
    } for row in sample.itertuples() for condition in conditions}
    provenance = directory/'inputs.json'
    if provenance.exists() and json.loads(provenance.read_text()) != inputs:
        raise ValueError('Attribution inputs changed. Use a fresh AIVIS_PHASE2_CACHE directory.')
    write_json(provenance, inputs)
    for ri,row in enumerate(sample.itertuples()):
        for condition in conditions:
            key=(row.image_id,condition)
            path=directory/f'{row.image_id.replace(":","-")}_{condition}.npz'
            if path.exists():
                z=np.load(path); attr=z['attr']; diagnostic=json.loads(str(z['diagnostic']))
            else:
                previous=None; stability=np.nan
                for steps in CONFIG['ig_steps']:
                    reference = images[key].filter(ImageFilter.GaussianBlur(radius=12))
                    attr,diagnostic=integrated_gradients(scorer,images[key],row.label_corrected,steps,reference)
                    if previous is not None:
                        stability=float(np.corrcoef(previous.ravel(),attr.ravel())[0,1])
                    # Validation pilot fixed a minimum of 256 nodes before test evaluation.
                    if steps>=256 and abs(diagnostic['completeness_residual'])<=diagnostic['tolerance']: break
                    previous=attr
                diagnostic['map_correlation_previous_steps']=stability
                np.savez_compressed(path,attr=attr,diagnostic=json.dumps(diagnostic))
            maps[key]=attr
            mass=np.abs(attr); total=mass.sum()
            band=float(mass[194:,:].sum()/total) if total>0 else np.nan
            rows.append(dict(image_id=row.image_id,group=row.group,group_id=row.group_id,condition=condition,
                completeness_pass=abs(diagnostic['completeness_residual'])<=diagnostic['tolerance'],
                overlay_band_mass=band,overlay_band_enrichment=band/(30/224),
                total_absolute_attribution=float(total),band_signed_sum=float(attr[194:,:].sum()),**diagnostic))
        print(f'Integrated gradients: {ri+1}/{len(sample)} parent images',flush=True)
    frame=pd.DataFrame(rows); frame.to_csv(OUT/'tables/attribution_diagnostics.csv',index=False)
    return frame,maps


def patch_validation(scorer,sample,images,maps):
    cache_path = scorer.work/'patch_interventions.csv'
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if set(cached.image_id) == set(sample.image_id):
            cached.to_csv(OUT/'tables/patch_interventions.csv',index=False)
            return cached
    rows=[]; rng=np.random.default_rng(SEED)
    for row in sample.itertuples():
        for condition in ['original','misleading_text']:
            im=images[(row.image_id,condition)]; arr=np.asarray(im).copy()
            attr=maps[(row.image_id,condition)]
            # Equal 32x32 patches cover CLIP ViT-B/32's full 7x7 pixel grid.
            abs_mass=[]; signed=[]; grey=[]; blurred=[]
            blur=np.asarray(im.filter(ImageFilter.GaussianBlur(radius=12)))
            for y in range(0,224,32):
                for x in range(0,224,32):
                    signed.append(attr[y:y+32,x:x+32].sum()); abs_mass.append(np.abs(attr[y:y+32,x:x+32]).sum())
                    a=arr.copy(); a[y:y+32,x:x+32]=128; grey.append(Image.fromarray(a))
                    a=arr.copy(); a[y:y+32,x:x+32]=blur[y:y+32,x:x+32]; blurred.append(Image.fromarray(a))
            logits=scorer.encode([im]+grey+blurred)[2]
            margins=(2*row.label_corrected-1)*(logits[:,1]-logits[:,0])
            rank=np.argsort(np.asarray(abs_mass))[::-1]
            random_idx=rng.choice(49,5,replace=False)
            for replacement,start in [('grey',1),('blur',50)]:
                for j in range(49):
                    rows.append(dict(image_id=row.image_id,group=row.group,condition=condition,replacement=replacement,
                        patch=j,patch_row=j//7,patch_col=j%7,attribution_signed=float(signed[j]),attribution_absolute=float(abs_mass[j]),
                        margin_drop=float(margins[0]-margins[start+j]),top5=bool(j in rank[:5]),random5=bool(j in random_idx)))
        print(f'Patch interventions: {row.image_id}',flush=True)
    frame=pd.DataFrame(rows); frame.to_csv(OUT/'tables/patch_interventions.csv',index=False)
    frame.to_csv(cache_path,index=False)
    return frame


BAND_TOP = 194
# Clean-mask rule from the Phase I AI pair (aivis/cue.py). Kept outside CONFIG so existing caches stay valid.
MASK_RULE = dict(segmenter='rembg u2net on the 224x224 model canvas', threshold=0.5, min_area=0.02, max_area=0.6,
                 min_largest_component=0.9, max_components=2, max_border=0.15, max_soft=0.35,
                 background_controls=4, control_grid_step=16, control_max_overlap=0.1, control_min_area=0.9)


def mask_quality(soft):
    from scipy import ndimage
    binary = soft > MASK_RULE['threshold']
    labels, n = ndimage.label(binary, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    largest = float(sizes.max()/sizes.sum()) if n else 0.
    components = int((sizes >= .01*sizes.sum()).sum()) if n else 0
    border = float(np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]]).mean())
    soft_share = float(((soft > .1) & (soft < .9)).sum()/max((soft > .1).sum(), 1))
    r = MASK_RULE
    stats = dict(mask_area=float(binary.mean()), mask_largest_component=largest, mask_components=components,
                 mask_border=border, mask_soft=soft_share)
    stats['mask_clean'] = bool(r['min_area'] <= stats['mask_area'] <= r['max_area'] and largest >= r['min_largest_component']
                               and components <= r['max_components'] and border <= r['max_border'] and soft_share <= r['max_soft'])
    # Keep only the largest component so small specks do not count as bird.
    bird = labels == (1+int(np.argmax(sizes))) if n else binary
    return stats, bird


def bird_masks(sample, images, work):
    directory = Path(work)/'masks'; directory.mkdir(exist_ok=True)
    session = None; rows = []; masks = {}
    for row in sample.itertuples():
        path = directory/f'{row.image_id.replace(":","-")}.npy'
        if path.exists():
            soft = np.load(path)
        else:
            from rembg import new_session, remove
            session = session or new_session('u2net', providers=['CPUExecutionProvider'])
            soft = np.asarray(remove(images[(row.image_id, 'original')], session=session, only_mask=True), dtype=np.float32)/255
            np.save(path, soft)
        stats, masks[row.image_id] = mask_quality(soft)
        rows.append(dict(image_id=row.image_id, group=row.group, group_id=row.group_id, correct=row.correct, **stats))
    frame = pd.DataFrame(rows)
    # Human check of the contact sheet: human_ok = 0 excludes a mask, 1 accepts it, empty = not yet reviewed.
    review_path = OUT/'tables/bird_mask_review.csv'
    if review_path.exists():
        review = pd.read_csv(review_path)
        frame = frame.merge(review[['image_id', 'human_ok', 'human_note']], on='image_id', how='left')
    else:
        frame['human_ok'] = np.nan; frame['human_note'] = ''
        frame[['image_id', 'group', 'mask_clean', 'human_ok', 'human_note']].to_csv(review_path, index=False)
    frame['mask_used'] = frame.mask_clean & (frame.human_ok != 0)
    frame.to_csv(OUT/'tables/bird_masks.csv', index=False)
    write_json(OUT/'manifests/bird_masks.json', dict(MASK_RULE, cache=str(directory),
        review_file='outputs/tables/bird_mask_review.csv', reviewed=int(frame.human_ok.notna().sum()), images=len(frame)))
    return frame, masks


def regions(bird):
    free = np.ones_like(bird); free[BAND_TOP:] = False
    # The overlay band is its own region, so bird and background are compared on the same pixels in every condition.
    return dict(bird=bird & free, background=~bird & free, band=~free)


def shifted(mask, dy, dx):
    out = np.zeros_like(mask)
    h, w = mask.shape
    out[max(dy, 0):h+min(dy, 0), max(dx, 0):w+min(dx, 0)] = mask[max(-dy, 0):h-max(dy, 0), max(-dx, 0):w-max(dx, 0)]
    return out


def background_controls(bird, rng):
    # Same shape and area as the bird, moved into the background without wrapping around the edges.
    target = regions(bird)['bird']; area = target.sum(); free = ~regions(bird)['band']
    step = MASK_RULE['control_grid_step']; valid = []
    for dy in range(-224+step, 224, step):
        for dx in range(-224+step, 224, step):
            region = shifted(target, dy, dx) & free
            if region.sum() >= MASK_RULE['control_min_area']*area and (region & target).sum() <= MASK_RULE['control_max_overlap']*area:
                valid.append(region)
    if not valid: return []
    chosen = rng.choice(len(valid), min(MASK_RULE['background_controls'], len(valid)), replace=False)
    return [valid[i] for i in sorted(chosen)]


def mask_attribution(diagnostics, maps, mask_table, masks):
    rows = []
    used = mask_table[mask_table.mask_used].set_index('image_id')
    for d in diagnostics[diagnostics.image_id.isin(used.index)].itertuples():
        attr = maps[(d.image_id, d.condition)]; mass = np.abs(attr); total = mass.sum()
        row = dict(image_id=d.image_id, group=d.group, group_id=d.group_id, condition=d.condition,
                   correct=bool(used.loc[d.image_id, 'correct']), completeness_pass=d.completeness_pass)
        for name, region in regions(masks[d.image_id]).items():
            share = float(mass[region].sum()/total) if total > 0 else np.nan
            row[f'{name}_area'] = float(region.mean())
            row[f'{name}_mass_share'] = share
            row[f'{name}_enrichment'] = share/region.mean() if region.any() else np.nan
            row[f'{name}_signed_sum'] = float(attr[region].sum())
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'tables/bird_attribution.csv', index=False)
    return frame


def region_interventions(scorer, sample, images, mask_table, masks):
    used = mask_table[mask_table.mask_used]
    cache_path = scorer.work/'region_interventions.csv'
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if set(cached.image_id) == set(used.image_id):
            cached.to_csv(OUT/'tables/region_interventions.csv', index=False)
            return cached
    rows = []; rng = np.random.default_rng(SEED)
    labels = sample.set_index('image_id')
    for image_id in used.image_id:
        row = labels.loc[image_id]; bird = regions(masks[image_id])['bird']
        controls = background_controls(masks[image_id], rng)
        for condition in ['original', 'misleading_text']:
            im = images[(image_id, condition)]; arr = np.asarray(im)
            blur = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=12)))
            edited = []; keys = []
            for replacement in ['grey', 'blur']:
                for name, region in [('bird', bird)]+[(f'background_{k}', c) for k, c in enumerate(controls)]:
                    a = arr.copy(); a[region] = 128 if replacement == 'grey' else blur[region]
                    edited.append(Image.fromarray(a)); keys.append((replacement, name, int(region.sum())))
            logits = scorer.encode([im]+edited)[2]
            margins = (2*row.label_corrected-1)*(logits[:, 1]-logits[:, 0])
            for (replacement, name, area), margin in zip(keys, margins[1:]):
                rows.append(dict(image_id=image_id, group=row.group, condition=condition, replacement=replacement,
                                 region='bird' if name == 'bird' else 'background', control=name, area=area,
                                 margin=float(margin), margin_drop=float(margins[0]-margin)))
        print(f'Region interventions: {image_id} ({len(controls)} background controls)', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'tables/region_interventions.csv', index=False); frame.to_csv(cache_path, index=False)
    return frame


def mask_summaries(bird_attr, interventions):
    rows = []
    verified = bird_attr[bird_attr.completeness_pass]
    for condition, part in verified.groupby('condition'):
        rows.append(dict(analysis='bird_enrichment', condition=condition, subset='all', **bootstrap_mean(part.bird_enrichment)))
    original = verified[verified.condition == 'original']
    for group, part in original.groupby('group'):
        rows.append(dict(analysis='bird_enrichment', condition='original', subset=group, **bootstrap_mean(part.bird_enrichment)))
    for correct, part in original.groupby('correct'):
        rows.append(dict(analysis='bird_enrichment', condition='original', subset='correct' if correct else 'wrong',
                         **bootstrap_mean(part.bird_enrichment)))
    pivot = verified.pivot(index='image_id', columns='condition', values='bird_mass_share').dropna()
    for condition in ['blank_band', 'neutral_text', 'misleading_text']:
        rows.append(dict(analysis='bird_share_vs_original', condition=condition, subset='all',
                         **bootstrap_mean(pivot[condition]-pivot.original)))
    # Paired per parent: bird removal minus the mean of its shape-matched background removals.
    per_parent = interventions.groupby(['image_id', 'condition', 'replacement', 'region']).margin_drop.mean().unstack('region').dropna()
    for (condition, replacement), part in per_parent.groupby(level=['condition', 'replacement']):
        rows.append(dict(analysis=f'bird_minus_background_drop_{replacement}', condition=condition, subset='all',
                         **bootstrap_mean(part.bird-part.background)))
    table = pd.DataFrame(rows); table['ci_method'] = 'percentile bootstrap (parents)'
    table.to_csv(OUT/'tables/bird_mask_summary.csv', index=False)
    return table


def bootstrap_mean(values,seed=SEED):
    values=np.asarray(values,dtype=float); values=values[np.isfinite(values)]
    rng=np.random.default_rng(seed)
    means=rng.choice(values,(2000,len(values)),replace=True).mean(1)
    return dict(mean=float(values.mean()),ci_low=float(np.quantile(means,.025)),ci_high=float(np.quantile(means,.975)),n=len(values))


def summaries(edits,diagnostics,patches):
    rows=[]
    for condition,part in edits.groupby('condition'):
        rows.append(dict(analysis='text_margin_change',condition=condition,**bootstrap_mean(part.delta_margin)))
        rate = float(part.flip.mean()); n = len(part); z = 1.959963984540054
        center = (rate+z*z/(2*n))/(1+z*z/n)
        radius = z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
        rows.append(dict(analysis='text_flip_rate',condition=condition,mean=rate,
                         ci_low=max(0., center-radius),ci_high=min(1.,center+radius),n=n))
        rows.append(dict(analysis='text_cosine_displacement',condition=condition,**bootstrap_mean(part.cosine_displacement)))
    # Paired parent-image contrasts against the blank band control.
    pivot=edits.pivot(index='image_id',columns='condition',values='margin')
    for condition in ['correct_text','misleading_text','neutral_text']:
        rows.append(dict(analysis='margin_vs_blank',condition=condition,**bootstrap_mean(pivot[condition]-pivot.blank_band)))
    for condition,part in diagnostics.groupby('condition'):
        rows.append(dict(analysis='band_attribution_enrichment',condition=condition,**bootstrap_mean(part.overlay_band_enrichment)))
    # Paired top-5 minus random-5 absolute sensitivity, one observation per parent image.
    for (condition,replacement),part in patches.groupby(['condition','replacement']):
        diffs=[]
        for _,parent in part.groupby('image_id'):
            diffs.append(parent.loc[parent.top5,'margin_drop'].abs().mean()-parent.loc[parent.random5,'margin_drop'].abs().mean())
        rows.append(dict(analysis=f'top_vs_random_abs_sensitivity_{replacement}',condition=condition,**bootstrap_mean(diffs)))
    table=pd.DataFrame(rows)
    table['ci_method'] = np.where(table.analysis=='text_flip_rate','Wilson binomial (parents)',
                                 'percentile bootstrap (parents)')
    table.to_csv(OUT/'tables/summary.csv',index=False)
    return table
