#!/usr/bin/env python3
"""Display-label fragmentation on an explicitly supplied complete parent graph.
Not a terrain classifier; area is associated parent area, not exact subtype area.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

UNKNOWN = {'', 'mixed', 'unknown', 'unresolved', 'null', 'none', 'nan', 'na', 'n/a'}


def quantile(values, q):
    s = sorted(values)
    if not s:
        return None
    t = (len(s)-1)*q
    lo = int(t)
    return s[lo]+(t-lo)*(s[min(lo+1,len(s)-1)]-s[lo])


def audit(nodes, edges, complete_graph=False):
    if not complete_graph:
        raise ValueError('Adapter must attest complete graph including wrap edges')
    data = {}; root = {}; size = {}
    groups = defaultdict(lambda: {'nodes':0,'known_nodes':0,'parent_area_km2':0.,'known_area_km2':0.,'mixed_area_km2':0.,'unknown_area_km2':0.,'edges':0,'edge_km':0.,'known_edges':0,'known_edge_km':0.,'different_edges':0,'different_edge_km':0.})
    def get(row, key):
        if key not in row or row[key] is None:
            raise ValueError('missing '+key)
        return str(row[key]).strip()
    def positive(row, key):
        x = float(get(row,key))
        if not math.isfinite(x) or x<=0:
            raise ValueError('nonpositive/nonfinite '+key)
        return x
    def find(a):
        while root[a]!=a:
            root[a]=root[root[a]]; a=root[a]
        return a
    def union(a,b):
        a,b=find(a),find(b)
        if a==b:return
        if size[a]<size[b] or (size[a]==size[b] and a>b):a,b=b,a
        root[b]=a;size[a]+=size[b]
    for r in nodes:
        i=get(r,'hex_id'); p=get(r,'parent_id'); scope=get(r,'scope_id')
        if not i or i in data or not p or not scope:raise ValueError('duplicate/empty node ID, parent or scope')
        a=positive(r,'area_km2'); label=get(r,'subbiome'); known=label.lower() not in UNKNOWN
        g=(scope,p);data[i]=(g,a,label,known)
        v=groups[g];v['nodes']+=1;v['parent_area_km2']+=a
        if known:
            root[i]=i;size[i]=1;v['known_nodes']+=1;v['known_area_km2']+=a
        else:v['mixed_area_km2' if label.lower()=='mixed' else 'unknown_area_km2']+=a
    if not data:raise ValueError('empty graph')
    seen=set()
    for r in edges:
        a,b=get(r,'a'),get(r,'b'); l=positive(r,'edge_km')
        k=tuple(sorted((a,b)))
        if a==b or k in seen or a not in data or b not in data:raise ValueError('self, duplicate or unknown endpoint edge')
        seen.add(k)
        ga,_,la,ka=data[a];gb,_,lb,kb=data[b]
        if ga!=gb:raise ValueError('cross-parent/scope edge in internal graph')
        v=groups[ga];v['edges']+=1;v['edge_km']+=l
        if ka and kb:
            v['known_edges']+=1;v['known_edge_km']+=l
            if la==lb:union(a,b)
            else:v['different_edges']+=1;v['different_edge_km']+=l
    comps={}
    for i,(g,a,label,known) in data.items():
        if not known:continue
        k=find(i)
        if k not in comps:comps[k]=[g,label,0.,0,i]
        c=comps[k];c[2]+=a;c[3]+=1;c[4]=min(c[4],i)
    by_group=defaultdict(list); by_type=defaultdict(list)
    for g,label,a,n,i in comps.values():
        by_group[g].append((a,n,i));by_type[(g,label)].append((a,n,i))
    def stats(c):
        aa=[a for a,n,i in c];total=sum(aa)
        return {'component_count':len(c),'associated_area_km2':total,
                'components_per_100000_km2':len(c)*100000/total if total else None,
                'component_area_p10_km2':quantile(aa,.1),'component_area_p50_km2':quantile(aa,.5),'component_area_p90_km2':quantile(aa,.9),
                'max_component_km2':max(aa,default=None),
                'single_hex_component_area_share':sum(a for a,n,i in c if n==1)/total if total else None,
                'largest_component_area_share':max(aa)/total if total else None,
                'largest_components':[{'canonical_hex_id':i,'associated_area_km2':a,'nodes':n} for a,n,i in sorted(c,key=lambda x:(-x[0],x[2]))[:10]]}
    out=[]
    type_stats=defaultdict(dict)
    for (g,label),c in sorted(by_type.items()):type_stats[g][label]=stats(c)
    for g,v in sorted(groups.items()):
        v.update(stats(by_group[g]))
        v.update(scope_id=g[0],parent_id=g[1],known_area_share=v['known_area_km2']/v['parent_area_km2'],
                 known_edge_share=v['known_edges']/v['edges'] if v['edges'] else None,
                 known_edge_length_share=v['known_edge_km']/v['edge_km'] if v['edge_km'] else None,
                 different_edge_share=v['different_edges']/v['known_edges'] if v['known_edges'] else None,
                 different_edge_length_share=v['different_edge_km']/v['known_edge_km'] if v['known_edge_km'] else None,
                 different_boundary_km_per_1000_parent_km2=1000*v['different_edge_km']/v['parent_area_km2'],
                 by_type=type_stats[g])
        out.append(v)
    return {'status':'METRICS_ONLY','nodes':len(data),'edges':len(seen),'groups':out,
            'limitations':'Completeness attested by adapter, not verified here. Components describe display labels on supplied graph; associated area is not exact subtype area. Unknown/mixed excluded. Fragmentation is not a physical error by itself.'}


def self_test():
    def nodes(labels):return [dict(hex_id=str(i),parent_id='polar',scope_id='test',area_km2=10,subbiome=l) for i,l in enumerate(labels)]
    def edges(pairs):return [dict(a=str(a),b=str(b),edge_km=2) for a,b in pairs]
    e=edges([(0,1),(1,2),(2,3)])
    def go(l,e=e):return audit(nodes(l),e,True)['groups'][0]
    r=go('AAAA');assert r['component_count']==1 and r['different_edges']==0
    r=go('AABB');assert r['component_count']==2 and r['different_edges']==1 and r['largest_component_area_share']==.5
    s=go('ABAB');assert s['component_count']==4 and s['different_edge_share']>r['different_edge_share'] and s['single_hex_component_area_share']==1
    r=go('AAAA',edges([(0,1),(2,3)]));assert r['component_count']==2
    r=go('ABBA',e+edges([(3,0)]));assert r['component_count']==2 and r['different_edges']==2
    r=go(['A','unknown','mixed','A']);assert r['known_area_share']==.5 and r['component_count']==2 and r['different_edge_share'] is None
    assert audit(list(reversed(nodes('ABBA'))),list(reversed(e)),True)==audit(nodes('ABBA'),e,True)
    for n,ed,c in [(nodes('AAAA'),e,False),(nodes('AAAA'),e+edges([(1,0)]),True),(nodes('AAAA'),edges([(0,9)]),True),(nodes('AAAA'),edges([(0,0)]),True)]:
        try:audit(n,ed,c)
        except ValueError:pass
        else:raise AssertionError('invalid graph accepted')
    print('8 synthetic test groups passed; TerraSpan itself was not tested.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('nodes',nargs='?');p.add_argument('edges',nargs='?');p.add_argument('--complete-graph',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--output',default='polar_spatial.json');a=p.parse_args()
    if a.self_test:self_test();return 0
    if not a.nodes or not a.edges:p.error('provide node and edge CSVs or --self-test')
    try:
        with open(a.nodes,encoding='utf-8-sig',newline='') as n,open(a.edges,encoding='utf-8-sig',newline='') as e:
            nn,ee=csv.DictReader(n),csv.DictReader(e)
            if not set(['hex_id','parent_id','scope_id','area_km2','subbiome']).issubset(nn.fieldnames or []):raise ValueError('invalid node headers')
            if not set(['a','b','edge_km']).issubset(ee.fieldnames or []):raise ValueError('invalid edge headers')
            r=audit(nn,ee,a.complete_graph)
        Path(a.output).write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(r['status'],r['nodes'],r['edges'],a.output);return 0
    except (ValueError,OSError) as exc:print(str(exc),file=sys.stderr);return 2
if __name__=='__main__':sys.exit(main())
