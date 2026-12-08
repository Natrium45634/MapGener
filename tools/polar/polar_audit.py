#!/usr/bin/env python3
"""Independent CSV audit. See START_HERE.md for semantics; no TerraSpan imports."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict, Counter
from pathlib import Path

FIELDS = ('hex_id lat_deg area_km2 elevation_m land_fraction grounded_ice_fraction '
          'barren_fraction ice_thickness_m t_warmest_c swi_c_month snowfall_mmwe_yr '
          'snow_sublimation_mmwe_yr drift_net_mmwe_yr runoff_mmwe_yr smb_mmwe_yr '
          'history_years subbiome').split()
EPS = 1e-6
MISSING = {'', 'null', 'none', 'nan', 'unknown', 'na', 'n/a'}
LAT_EDGES = [0,50,55,60,65,70,75,80,85,90]
Z_EDGES = [-math.inf,500,1500,2500,3000,4000,5000,math.inf]

def number(v):
    if v is None or str(v).strip().lower() in MISSING:
        return None
    n = float(v)
    if not math.isfinite(n):
        raise ValueError(f'nonfinite number: {v}')
    return n

def band(v, edges):
    for a,b in zip(edges, edges[1:]):
        if a <= v < b or (v == b == edges[-1]):
            return f'{a:g}..{b:g}'
    return 'unknown'

def audit(rows, smb_tol=0.1, smb_warn=10.0, history_warn=1000.0):
    counts = Counter(); unknown = Counter(); examples = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(float))
    subtypes = defaultdict(lambda: {'dominant_hex_count':0,'associated_barren_area_km2':0.0})
    seen=set(); nrows=0
    def flag(kind, code, ident, **detail):
        counts[f'{kind}:{code}'] += 1
        if len(examples[code]) < 30:
            examples[code].append({'hex_id':ident, **detail})
    for row in rows:
        nrows+=1
        if any(f not in row for f in FIELDS):
            raise ValueError('missing CSV fields: '+ ', '.join(f for f in FIELDS if f not in row))
        ident=str(row['hex_id'] or '').strip()
        if not ident or ident in seen:
            flag('error','duplicate_or_empty_hex_id',ident)
        seen.add(ident)
        try:
            d={f:number(row[f]) for f in FIELDS if f not in ('hex_id','subbiome')}
        except (ValueError,TypeError) as e:
            raise ValueError(f'hex {ident}: {e}') from e
        for k,v in d.items():
            if v is None: unknown[k]+=1
        lat, area, z = (d[k] for k in ('lat_deg','area_km2','elevation_m'))
        land, ice, barren, H = (d[k] for k in ('land_fraction','grounded_ice_fraction','barren_fraction','ice_thickness_m'))
        valid=True
        if lat is None or abs(lat)>90 or area is None or area<=0:
            flag('error','invalid_geometry',ident,lat=lat,area=area); valid=False
        for name,v in [('land',land),('grounded_ice',ice),('barren',barren)]:
            if v is None:
                flag('unknown','missing_fraction',ident,field=name); valid=False
            elif v < -EPS or v > 1+EPS:
                flag('error','fraction_out_of_range',ident,field=name,value=v); valid=False
        if valid and ice+barren>land+EPS:
            flag('error','ice_barren_overlap_or_exceeds_land',ident,land=land,ice=ice,barren=barren); valid=False
        if H is not None:
            if H<0 or (ice is not None and ((ice>EPS and H<=0) or (ice==0 and H>EPS))):
                flag('error','ice_thickness_inconsistent',ident,ice_fraction=ice,thickness_m=H)
        for k in ['snowfall_mmwe_yr','snow_sublimation_mmwe_yr','runoff_mmwe_yr','swi_c_month','history_years']:
            if d[k] is not None and d[k]<0:
                flag('error','negative_nonnegative_field',ident,field=k,value=d[k])
        if d['t_warmest_c'] is not None and d['swi_c_month'] is not None:
            t=d['t_warmest_c']; s=d['swi_c_month']
            if s+EPS<max(0,t) or s>12*max(0,t)+EPS:
                flag('error','swi_inconsistent',ident,t_warmest_c=t,swi=s)
        keys=['snowfall_mmwe_yr','snow_sublimation_mmwe_yr','drift_net_mmwe_yr','runoff_mmwe_yr','smb_mmwe_yr']
        if all(d[k] is not None for k in keys):
            snow,sub,drift,runoff,smb=(d[k] for k in keys)
            residual=smb-(snow+drift-sub-runoff)
            if abs(residual)>smb_tol:
                flag('error','simplified_smb_residual',ident,residual_mmwe_yr=residual)
        else:
            flag('unknown','smb_missing',ident)
        if not valid: continue
        sb=str(row['subbiome'] or '').strip()
        if barren>EPS:
            if sb.lower() in MISSING:
                sb='unresolved'; flag('unknown','subtype_missing',ident)
            subtypes[sb]['dominant_hex_count']+=1
            subtypes[sb]['associated_barren_area_km2']+=area*barren
        if (barren>EPS and ice<=EPS and d['smb_mmwe_yr'] is not None and d['smb_mmwe_yr']>smb_warn):
            if d['history_years'] is None or d['history_years']<history_warn:
                flag('unknown','positive_smb_barren_history_short_or_unknown',ident)
            else:
                flag('warning','positive_smb_barren_inspect_flux_history',ident,smb_mmwe_yr=d['smb_mmwe_yr'],history_years=d['history_years'],barren_km2=area*barren)
        hem='N' if lat>=0 else 'S'
        gkeys=['global',f'{hem}:{band(abs(lat),LAT_EDGES)}',f'{hem}:{band(abs(lat),LAT_EDGES)}:z={band(z,Z_EDGES) if z is not None else "unknown"}']
        for g in gkeys:
            a=groups[g]; a['hexes']+=1; a['total_area_km2']+=area; a['land_area_km2']+=area*land
            a['grounded_ice_area_km2']+=area*ice; a['barren_area_km2']+=area*barren
            if H is not None: a['ice_volume_known_km3']+=area*ice*H/1000; a['ice_area_with_thickness_km2']+=area*ice
            if d['smb_mmwe_yr'] is not None: a['smb_known_land_area_km2']+=area*land
    if not nrows: raise ValueError('empty CSV')
    for a in groups.values():
        l=a['land_area_km2']; a['grounded_ice_share_of_land']=a['grounded_ice_area_km2']/l if l else None
        a['barren_share_of_land']=a['barren_area_km2']/l if l else None
    hard=sum(v for k,v in counts.items() if k.startswith('error:'))
    return {'rows':nrows,'status':'FAIL' if hard else 'NO_HARD_ERRORS', 'hard_errors':hard,
            'counts':dict(counts),'unknown_fields':dict(unknown),'examples':dict(examples),
            'groups':dict(groups),'dominant_label_associated_area_NOT_exact_subtype_area':dict(subtypes),
            'thresholds':{'fraction_tolerance':EPS,'smb_tolerance_mmwe_yr':smb_tol,'positive_smb_warning_mmwe_yr':smb_warn,'history_warning_years':history_warn},
            'limitation':'Not a physical validation of ice dynamics; warning is not evidence of a bug. Unknown is not pass.'}

def self_test():
    base=dict(zip(FIELDS,['a',80,541.266,500,1,0,1,0,2,3,20,20,0,0,0,50000,'POLAR_GRAVEL_DESERT']))
    assert audit([base])['hard_errors']==0
    bad={**base,'grounded_ice_fraction':0.5,'ice_thickness_m':0,'smb_mmwe_yr':30}
    r=audit([bad]); assert r['hard_errors']==3, r
    r=audit([{**base,'snow_sublimation_mmwe_yr':0,'smb_mmwe_yr':20}]); assert r['hard_errors']==0 and r['counts']['warning:positive_smb_barren_inspect_flux_history']==1
    r=audit([{**base,'smb_mmwe_yr':''}]); assert r['counts']['unknown:smb_missing']==1
    r=audit([base,{**base,'hex_id':'b','lat_deg':-80,'grounded_ice_fraction':0.75,'barren_fraction':0.25,'ice_thickness_m':1000}]); assert abs(r['groups']['global']['grounded_ice_share_of_land']-.375)<EPS
    assert abs(20*50000/917-1090.51254)<.001
    assert audit([base,base])['counts']['error:duplicate_or_empty_hex_id']==1
    print('7 synthetic self-tests passed. TerraSpan itself was not tested.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('csv',nargs='?'); p.add_argument('--output',default='polar_audit.json'); p.add_argument('--self-test',action='store_true'); p.add_argument('--smb-tol',type=float,default=.1); p.add_argument('--smb-warning',type=float,default=10); p.add_argument('--history-warning',type=float,default=1000); a=p.parse_args()
    if a.self_test: self_test(); return 0
    if not a.csv: p.error('provide CSV or --self-test')
    try:
        if not all(math.isfinite(x) and x>=0 for x in (a.smb_tol,a.smb_warning,a.history_warning)): raise ValueError('invalid thresholds')
        with open(a.csv,encoding='utf-8-sig',newline='') as f: r=audit(csv.DictReader(f),a.smb_tol,a.smb_warning,a.history_warning)
        Path(a.output).write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        print(r['status'], 'rows:',r['rows'],'hard errors:',r['hard_errors'],'report:',a.output)
        return int(r['hard_errors']>0)
    except (ValueError,OSError) as e:
        print(f'Invalid input/output: {e}',file=sys.stderr); return 2
if __name__=='__main__': sys.exit(main())
