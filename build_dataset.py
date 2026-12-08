#!/usr/bin/env python3
"""Build a standalone UI grounding dataset. Python 3.10+; pip install lxml pyarrow."""
import argparse, json, hashlib, math, re
from pathlib import Path
from collections import Counter
from contextlib import ExitStack
from lxml import html
import pyarrow.parquet as pq


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def bucket(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) % 100


def box(values, xywh=False):
    try:
        x,y,a,b = map(float, values)
        if xywh: a,b=x+a,y+b
        if not all(map(math.isfinite,(x,y,a,b))) or a<=x or b<=y: return None
        return [x,y,a,b]
    except (ValueError,TypeError): return None


def norm(b,w,h):
    return [b[0]/w,b[1]/h,b[2]/w,b[3]/h] if b and w>0 and h>0 else None


def role(tag, attrs):
    if attrs.get('role'): return attrs['role']
    if tag=='input': return {'checkbox':'checkbox','radio':'radio','button':'button','submit':'button','range':'slider'}.get(attrs.get('type'),'textbox')
    return {'a':'link','button':'button','select':'combobox','textarea':'textbox','img':'image','text':'text','label':'text','option':'option'}.get(tag,'generic')


def android_role(n):
    ancestors=n.get('ancestors')
    names=[n.get('class')]+(ancestors if isinstance(ancestors,list) else [])
    names=[x for x in names if isinstance(x,str)]
    for suffix,r in [('CheckBox','checkbox'),('RadioButton','radio'),('Switch','switch'),('EditText','textbox'),('ImageButton','button'),('Button','button'),('Spinner','combobox'),('SeekBar','slider'),('ImageView','image'),('TextView','text')]:
        if any(x.endswith(suffix) for x in names): return r
    return 'generic'


def clean(s): return ' '.join(str(s or '').split())


def web_context(raw):
    root=html.fromstring(raw)
    rb=box(root.get('bounding_box_rect','').split(','),True)
    w,h=(rb[2]-rb[0],rb[3]-rb[1]) if rb else (0,0)
    elements=[]
    for n in root.iter():
        if not isinstance(n.tag,str): continue
        eid=n.get('backend_node_id')
        if not eid or n.tag in ('script','style'): continue
        b=box(n.get('bounding_box_rect','').split(','),True)
        parent=next((p.get('backend_node_id') for p in n.iterancestors() if p.get('backend_node_id')),None)
        r=role(n.tag,n.attrib)
        # Avoid duplicating all descendant text on generic layout containers.
        text=clean(n.text_content() if r!='generic' else n.text)
        elements.append(dict(id=eid,text=text,label=clean(n.get('aria_label') or n.get('aria-label') or n.get('title') or n.get('alt')),role=r,bbox=norm(b,w,h),bbox_px=b,clickable=True if n.get('is_clickable')=='true' else None,enabled=False if 'disabled' in n.attrib else None,parent_id=parent,attributes={k:v for k,v in n.attrib.items() if k in ('id','name','type','placeholder','value','aria_label','aria-label','title','alt')}))
    return elements,dict(kind='document_root',width=w or None,height=h or None)


def mobile_context(raw):
    data=json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get('activity'), dict):
        raise ValueError('Invalid activity')
    root=data['activity'].get('root')
    if not isinstance(root, dict):
        raise ValueError('Invalid root node')
    rb=box(root.get('bounds')); w,h=(rb[2],rb[3]) if rb else (0,0)
    elements=[]; stack=[(root,'0',None)]
    while stack:
        n,eid,parent=stack.pop()
        if not isinstance(n, dict):
            continue
        b=box(n.get('bounds')); desc=n.get('content-desc') or []
        if isinstance(desc,list): desc=' '.join(str(x) for x in desc if x)
        elements.append(dict(id=eid,text=clean(n.get('text')),label=clean(desc),role=android_role(n),bbox=norm(b,w,h),bbox_px=b,clickable=n.get('clickable'),enabled=n.get('enabled'),parent_id=parent,attributes={k:n[k] for k in ('class','resource-id','visibility','visible-to-user','selected','focused') if k in n}))
        children=n.get('children')
        if isinstance(children, list):
            stack.extend((c,f'{eid}.{i}',eid) for i,c in reversed(list(enumerate(children))) if isinstance(c, dict))
    return elements,dict(kind='screen_root',width=w or None,height=h or None)


def match_mobile(elements,target):
    # Only accept unambiguous exact geometry (within rounding tolerance).
    matches=[e for e in elements if e['bbox'] and max(abs(a-b) for a,b in zip(e['bbox'],target))<=1e-5 and e['attributes'].get('visibility') not in ('gone','invisible') and e['attributes'].get('visible-to-user') is not False]
    if len(matches)==1: return matches[0]['id']
    return None


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('datasets')); p.add_argument('--output',type=Path); args=p.parse_args()
    root=args.root; out=args.output or root/'unified'; web=root/'Mind2Web'; mobile=root/'RICO-SCA'
    train=sorted((web/'data/train').glob('*.json')); shards=sorted((mobile/'data').glob('*.parquet'))
    tests=[(s,f) for s in ('test_website','test_domain','test_task') for f in sorted((web/s).glob('*.json'))]
    if not train or not shards or not tests: raise SystemExit('Missing input files; check --root')
    if out.exists(): raise SystemExit(f'Output already exists: {out}; choose a new --output')
    out.mkdir(parents=True); stats=Counter(); seen=set(); groups={}
    with ExitStack() as es:
        files={s:es.enter_context((out/f'{s}.jsonl').open('w',encoding='utf8')) for s in ('train','validation','test_web','test_mobile')}
        def emit(split,source,sid,group,query,elements,target,frame,provenance):
            ids=[e['id'] for e in elements]
            if not query or not group or not target or target not in ids or len(ids)!=len(set(ids)) or sid in seen:
                stats[f'{source}:invalid_sample']+=1; return
            seen.add(sid); groups.setdefault(split,set()).add(f'{source}:{group}')
            files[split].write(dump(dict(sample_id=sid,source=source,group_id=group,query=query,language='en',context=elements,target_id=target,coordinate_frame=frame,provenance=provenance))+'\n'); stats[f'{source}:{split}:written']+=1
        for original,f in [('train',f) for f in train]+tests:
            print('Mind2Web:',f,flush=True)
            for task in json.loads(f.read_text()):
                group=task.get('website',''); split=('validation' if bucket(group)<10 else 'train') if original=='train' else 'test_web'
                for i,a in enumerate(task.get('actions',[])):
                    stats['mind2web:actions']+=1
                    try:
                        elements,frame=web_context(a['raw_html']); pos=a.get('pos_candidates') or []; targets={str(x['backend_node_id']) for x in pos if x.get('is_original_target')}; targets=targets or {str(x['backend_node_id']) for x in pos if x.get('is_top_level_target')}; targets=targets or {str(x['backend_node_id']) for x in pos}
                        if len(targets)!=1: stats['mind2web:ambiguous_or_missing_target']+=1; continue
                        reps=task.get('action_reprs') or []; query=clean(reps[i]) if i<len(reps) else ''
                        emit(split,'mind2web',f"web:{task['annotation_id']}:{a['action_uid']}",group,query,elements,next(iter(targets)),frame,dict(original_split=original,task=task.get('confirmed_task'),operation=a.get('operation'),positive_ids=[str(x['backend_node_id']) for x in pos],file=f.name))
                    except (ValueError,KeyError,TypeError) as e: stats['mind2web:parse_error']+=1
        for f in shards:
            print('RICO-SCA:',f,flush=True); row=0
            for batch in pq.ParquetFile(f).iter_batches(batch_size=32,columns=['screenId','bbox','captions','view_hierarchy','app_package_name']):
                for r in batch.to_pylist():
                    row+=1; stats['rico_sca:records']+=1
                    try:
                        elements,frame=mobile_context(r['view_hierarchy']); target=box(r['bbox']); eid=match_mobile(elements,target) if target else None
                        if eid is None: stats['rico_sca:ambiguous_or_missing_target']+=1; continue
                        group=r['app_package_name']
                        if not isinstance(group,str) or not group.strip():
                            stats['rico_sca:missing_app']+=1; continue
                        b=bucket(group); split='test_mobile' if b<10 else 'validation' if b<20 else 'train'
                        for i,q in enumerate(r['captions'] or []):
                            emit(split,'rico_sca',f'rico:{f.stem}:{row}:{i}',group,clean(q),elements,eid,frame,dict(screen_id=r['screenId'],target_bbox=r['bbox'],file=f.name,row=row))
                    except (ValueError,KeyError,TypeError): stats['rico_sca:parse_error']+=1
    (out/'statistics.json').write_text(json.dumps(dict(stats),indent=2)); (out/'metadata.json').write_text(json.dumps(dict(schema_version=1,language='en',bbox_format='xyxy normalized to root; document and screen frames differ; may be outside [0,1]',web_query='original action_reprs, not rewritten natural instructions',web_split='official tests retained; validation grouped by website from train; official test_task may overlap websites',mobile_split='hash of app package 80/10/10',mobile_target='unique exact normalized bbox match',group_counts={k:len(v) for k,v in groups.items()}),indent=2))
    print(json.dumps(dict(stats),indent=2)); print('Output:',out)
    if any(not stats[f'{s}:{t}:written'] for s,t in [('mind2web','train'),('rico_sca','train'),('mind2web','test_web'),('rico_sca','test_mobile')]): raise SystemExit('WARNING: required source/split empty; do not delete originals')

if __name__=='__main__': main()
