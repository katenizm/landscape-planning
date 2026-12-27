import os,sys,json,gzip,hashlib
from pathlib import Path
from contextlib import ExitStack
import geopandas as g,numpy as np,pandas as pd,rasterio as r,shapely as sh
from rasterio.enums import Resampling
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path.cwd().parent))
os.environ['MPLCONFIGDIR']=str(Path.cwd()/'cache')
from src import grid,landscape as l,scenarios as s
url='https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N51E084_Map.tif'
if not Path('cover.tif').exists():
 with r.open(url) as a:
  w=r.windows.from_bounds(85.86,51.85,86.085,52.01,a.transform).round_offsets().round_lengths()
  with r.open('cover.tif','w',driver='GTiff',count=1,width=w.width,height=w.height,transform=a.window_transform(w),crs=a.crs,dtype='uint8',nodata=0) as b:b.write(a.read(1,window=w),1)
crs=32645
rel=next(t for t in json.load(open('nom.json')) if t['osm_id']==1875749 and t['osm_type']=='relation')
boundary=g.GeoSeries([sh.geometry.shape(rel['geojson'])],crs=4326).to_crs(crs)
boundary.to_file('boundary.gpkg')
mo=boundary.iloc[0]
assert mo.is_valid
b=g.GeoDataFrame(grid._create_grid_records(mo,500)[0],crs=crs)
b.geometry=b.intersection(mo)
assert abs(b.area.sum()-mo.area)<.01
print('area',mo.area,len(b))
osm=json.load(open('osm.json'))
assert not osm.get('remark')
rows=[]
for e in osm['elements']:
 t=e['tags'];xy=[(v['lon'],v['lat']) for v in e['geometry']]
 if len(xy)<2:continue
 for kind,ok in [('water',t.get('waterway') in ('river','stream') or t.get('natural')=='water'),('buildings',t.get('building','no')!='no')]:
  if ok:
   polygon=xy[0]==xy[-1] and len(xy)>3 and (kind=='buildings' or t.get('natural')=='water')
   if kind=='buildings' and not polygon:continue
   rows.append(dict(kind=kind,osm_id=e['id'],geometry=sh.make_valid(sh.Polygon(xy)) if polygon else sh.LineString(xy)))
v=g.GeoDataFrame(rows,crs=4326).to_crs(crs)
v=v[v.intersects(mo.buffer(1000))]
print(v.kind.value_counts())
v.to_file('ways.gpkg')
for kind,col in [('water','hydro_distance_m'),('buildings','development_distance_m')]:
 tree=sh.STRtree(v[v.kind==kind].geometry.values)
 b[col]=tree.query_nearest(b.geometry.values,return_distance=True,all_matches=False)[1]
tiles=[np.frombuffer(gzip.open('N51E0%d.gz'%i).read(),dtype='>i2').reshape(3601,3601) for i in [85,86]]
dem=np.hstack([tiles[0][:,:-1],tiles[1]])[:541,3096:3961:2]
with r.open('dem.tif','w',driver='GTiff',width=dem.shape[1],height=len(dem),count=1,dtype='int16',nodata=-32768,crs=4326,transform=r.transform.from_origin(85+(3096-1)/3600,52+.5/3600,2/3600,1/3600)) as dst:dst.write(dem.astype('int16'),1)
with ExitStack() as stack:
 for slope in [True,False]:
  ds=l._open_working_raster(stack,Path('dem.tif' if slope else 'cover.tif'),b.crs,Resampling.bilinear if slope else Resampling.nearest,'input')
  if slope:data,valid=l._slope_array(ds)
  else:
   a=ds.read(1,masked=True);data=a.data;valid=~np.ma.getmaskarray(a)
  values=[];shares=[]
  for geom in b.geometry:
   x,n=l._values_inside_geometry(data,valid,ds.transform,geom)
   shares.append(len(x)/n if n else 0)
   values.append((x.mean() if slope else np.isin(x,[10,20,30,90,100]).mean()) if len(x) else np.nan)
  b['slope_degrees' if slope else 'natural_cover_share']=values
  b['slope_valid_share' if slope else 'natural_cover_valid_share']=shares
b['norm_status']='not_assessed'
stats=[]
for p,folder in [('recreation_tourism','recreation_tourism_trial'),('residential','housing_trial_v2'),('industrial','industrial_trial'),('transport_infrastructure','transport_infrastructure_trial')]:
 pars=list(s._demonstration_parameters(p).values())
 path=Path('../data/output')/folder/'scenario_result.csv'
 for place,q in [('Gorno',b),('Baikal',pd.read_csv(path) if path.exists() else None)]:
  if q is None:continue
  raw=sum(q[t.source_field].map(lambda x:s._normalize_value(x,t) if pd.notna(x) else np.nan)*t.weight for t in pars)
  if place=='Baikal':
   assert np.allclose(raw,q.sensitivity_index,equal_nan=True)
  for version,score in [('raw',raw),('unit',raw/sum(t.weight for t in pars))]:
   mode=score.map(lambda x:s._landscape_mode(x) if pd.notna(x) else 'not_calculated')
   if place=='Baikal' and version=='raw':assert (mode==q.landscape_mode).all()
   if place=='Gorno':
    q[p+'_'+version]=score;q[p+'_'+version+'_mode']=mode
   a=q.inside_area_m2/1e6;valid=score.notna()
   for m in ['intensive_development','extensive_development','limited_development','preservation','not_calculated']:
    z=mode==m
    stats.append(dict(place=place,profile=p,version=version,mode=m,n=z.sum(),km2=a[z].sum(),pct_all=100*a[z].sum()/a.sum(),pct_valid=100*a[z].sum()/a[valid].sum() if m!='not_calculated' else np.nan,mean_index=score.mean(),median_index=score.median(),area_mean_index=(a*score).sum()/a[valid].sum(),total_km2=a.sum()))
b.to_file('grid.gpkg')
b.drop(columns='geometry').to_csv('cells.csv',index=False)
df=pd.DataFrame(stats)
if not (df.place=="Baikal").any() and Path("baikal_reference.csv").exists():
 df=pd.concat([df,pd.read_csv("baikal_reference.csv")],ignore_index=True)
assert np.allclose(df.groupby(["place","profile","version"]).pct_all.sum(),100)
df.to_csv('summary.csv',index=False)
print(df.iloc[:20,[0,2,3,4,5,6,7,8]].round(4).to_string(index=False))
Path('checksums.txt').write_text(''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+f+'\n' for f in ['nom.json','osm.json','N51E085.gz','N51E086.gz','cover.tif','dem.tif','cells.csv','summary.csv']))
