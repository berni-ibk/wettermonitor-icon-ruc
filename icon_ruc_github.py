# ============================================================
# WETTERMONITOR.AT – ICON-D2-RUC TIROL
# 27 Prognosestunden, 9 Parameter einschließlich Niederschlagssumme, Bewölkung, Böen und Schnee
# + echte interpolierte Modellwerte für Klick-Popups
# Ausführung auf GitHub Actions (keine Colab-Abhängigkeit)
# ============================================================
import sys, subprocess, importlib.util, re, json, gc, shutil, hashlib, html
from pathlib import Path
from datetime import datetime, timezone, timedelta
from urllib.parse import quote, unquote

PACKAGES = {'numpy':'numpy','scipy':'scipy','matplotlib':'matplotlib','requests':'requests','PIL':'pillow','eccodes':'eccodes','netCDF4':'netCDF4'}
missing = [package for module,package in PACKAGES.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install','-q',*missing])

import numpy as np
import requests
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.colorbar import ColorbarBase
from PIL import Image
from netCDF4 import Dataset
from eccodes import codes_grib_new_from_file, codes_get, codes_get_array, codes_release

# Kartengrenzen identisch zum funktionierenden Viewer
LON_MIN,LON_MAX = 9.70,13.10
LAT_MIN,LAT_MAX = 46.65,47.85
GRID_MARGIN = 0.15
WIDTH,HEIGHT = 1600,1200
VALUE_WIDTH,VALUE_HEIGHT = 800,600
HOURS = list(range(1,28))

# Standorte, deren interpolierte RUC-Modellwerte zusätzlich direkt
# in die Metadaten geschrieben werden. Diese Punktwerte werden vom
# Modelllauf-Archiv verwendet; die Karten-/PNG-Ausgabe bleibt unverändert.
POINT_LOCATIONS = {
    'sieglanger': {
        'name': 'Sieglanger / Innsbruck-West',
        'lat': 47.2602,
        'lon': 11.344,
    },
    'innsbruck_flughafen': {
        'name': 'Innsbruck Flughafen',
        'lat': 47.2600,
        'lon': 11.35667,
    },
}
DWD_ROOT = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-d2-ruc/p/'
OUT = Path('output')
TMP = Path('temp')
CACHE = Path('cache')
for folder in (OUT,TMP,CACHE): folder.mkdir(parents=True,exist_ok=True)
for p in ([] if "--grid-only" in sys.argv else OUT.iterdir()):
    if p.is_file(): p.unlink()
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import local
from tempfile import TemporaryDirectory
worker=local()
def fetch_hour(url,path):
    if not hasattr(worker,'session'):
        worker.session=requests.Session()
    for attempt in range(3):
        try:
            return download(url,path,20)
        except requests.RequestException as exc:
            status=exc.response.status_code if exc.response is not None else None
            if attempt==2 or status not in (None,408,429,500,502,503,504):
                raise
            wait=exc.response.headers.get('Retry-After','') if status else ''
            if wait and (not wait.isdigit() or int(wait)>90): raise
            time.sleep(max(int(wait or 0),2**(attempt+1)))

GRID_NC = TMP/'grid.nc'
PARAMS = {
 'temperature_2m':{'dwd':'T_2M','name':'Temperatur 2 m','unit':'°C','short_names':('2t','T_2M'),'limits':(-5,25),'cmap':'turbo','legend':'icon_d2_ruc_legende.png','decimals':1},
 'precipitation':{'dwd':'TOT_PREC','name':'Niederschlag 1 h','unit':'mm','short_names':('tp','TOT_PREC'),'limits':(0,20),'cmap':'ruc_blau','legend':'icon_d2_ruc_niederschlag_legende.png','decimals':2},
 'precipitation_sum':{'dwd':'TOT_PREC','name':'Niederschlagssumme','unit':'mm','short_names':('tp','TOT_PREC'),'limits':(0,50),'cmap':'ruc_blau','legend':'icon_d2_ruc_niederschlagssumme_legende.png','decimals':2},
 'cloud_cover':{'dwd':'CLCT','name':'Bewölkung','unit':'%','short_names':('tcc','CLCT'),'limits':(0,100),'cmap':'cloud_gray','legend':'icon_d2_ruc_bewoelkung_legende.png','decimals':0},
 'cloud_low':{'dwd':'CLCL','name':'Bewölkung tief','unit':'%','short_names':('lcc','CLCL'),'limits':(0,100),'cmap':'cloud_gray','legend':'icon_d2_ruc_cloud_low_legende.png','decimals':0},
 'cloud_mid':{'dwd':'CLCM','name':'Bewölkung mittel','unit':'%','short_names':('mcc','CLCM'),'limits':(0,100),'cmap':'cloud_gray','legend':'icon_d2_ruc_cloud_mid_legende.png','decimals':0},
 'cloud_high':{'dwd':'CLCH','name':'Bewölkung hoch','unit':'%','short_names':('hcc','CLCH'),'limits':(0,100),'cmap':'cloud_gray','legend':'icon_d2_ruc_cloud_high_legende.png','decimals':0},
 'wind_gusts':{'dwd':'VMAX_10M','name':'Windböen','unit':'km/h','short_names':('10fg','VMAX_10M','gust'),'limits':(0,120),'cmap':'gust_ruc','legend':'icon_d2_ruc_boen_legende.png','decimals':1},
 'snowfall':{'dwd':'SNOW_GSP','name':'Schneefall (Wasseräquivalent) 1 h','unit':'mm','short_names':('sf','SNOW_GSP','asnow'),'limits':(0,10),'cmap':'snow_ruc','legend':'icon_d2_ruc_schneefall_legende.png','decimals':2}
}


# Feste Farbstufen: dieselben Grenzen und Farben wie im HTML-Viewer.
# Farbübergänge erfolgen sprunghaft, Modell- und Klickwerte bleiben unverändert.
COLOR_LEVELS = {
    'temperature_2m': [-5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0],
    'precipitation': [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 7, 10, 15, 20],
    'precipitation_sum': [0, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50],
    'cloud_cover': [0.0, 8.33333, 16.66667, 25.0, 33.33333, 41.66667, 50.0, 58.33333, 66.66667, 75.0, 83.33333, 91.66667, 100.0],
    'cloud_low': [0.0, 8.33333, 16.66667, 25.0, 33.33333, 41.66667, 50.0, 58.33333, 66.66667, 75.0, 83.33333, 91.66667, 100.0],
    'cloud_mid': [0.0, 8.33333, 16.66667, 25.0, 33.33333, 41.66667, 50.0, 58.33333, 66.66667, 75.0, 83.33333, 91.66667, 100.0],
    'cloud_high': [0.0, 8.33333, 16.66667, 25.0, 33.33333, 41.66667, 50.0, 58.33333, 66.66667, 75.0, 83.33333, 91.66667, 100.0],
    'wind_gusts': [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
    'snowfall': [0, 0.05, 0.1, 0.2, 0.4, 0.6, 1, 1.5, 2.5, 4, 6, 8, 10],
}
COLOR_STEPS = {
    'temperature_2m': ['#3b2f80', '#466be3', '#3ba0fd', '#1ad2d2', '#32f298', '#80ff53', '#bef434', '#eecf3a', '#fe9e2f', '#f26014', '#d02f05', '#9b0f01'],
    'precipitation': ['#e6f4ff', '#cfe9ff', '#b6ddff', '#98ceff', '#79bdff', '#5caaf7', '#4296eb', '#2f82dc', '#206dc8', '#1459b2', '#0d4896', '#083979'],
    'precipitation_sum': ['#e6f4ff', '#d3ecff', '#bee3ff', '#a6d6ff', '#8cc7ff', '#70b6fa', '#56a3ef', '#3f8ee0', '#2e79cf', '#1f63bb', '#114f9f', '#083d82'],
    'cloud_cover': [(0.7, 0.73, 0.77, 0.045), (0.66, 0.69, 0.73, 0.09), (0.61, 0.64, 0.68, 0.15), (0.56, 0.59, 0.63, 0.22), (0.51, 0.54, 0.58, 0.3), (0.46, 0.49, 0.53, 0.39), (0.42, 0.45, 0.49, 0.48), (0.38, 0.41, 0.45, 0.57), (0.34, 0.37, 0.41, 0.66), (0.3, 0.33, 0.37, 0.74), (0.26, 0.29, 0.33, 0.81), (0.23, 0.26, 0.3, 0.87)],
    'cloud_low': [(0.7, 0.73, 0.77, 0.045), (0.66, 0.69, 0.73, 0.09), (0.61, 0.64, 0.68, 0.15), (0.56, 0.59, 0.63, 0.22), (0.51, 0.54, 0.58, 0.3), (0.46, 0.49, 0.53, 0.39), (0.42, 0.45, 0.49, 0.48), (0.38, 0.41, 0.45, 0.57), (0.34, 0.37, 0.41, 0.66), (0.3, 0.33, 0.37, 0.74), (0.26, 0.29, 0.33, 0.81), (0.23, 0.26, 0.3, 0.87)],
    'cloud_mid': [(0.7, 0.73, 0.77, 0.045), (0.66, 0.69, 0.73, 0.09), (0.61, 0.64, 0.68, 0.15), (0.56, 0.59, 0.63, 0.22), (0.51, 0.54, 0.58, 0.3), (0.46, 0.49, 0.53, 0.39), (0.42, 0.45, 0.49, 0.48), (0.38, 0.41, 0.45, 0.57), (0.34, 0.37, 0.41, 0.66), (0.3, 0.33, 0.37, 0.74), (0.26, 0.29, 0.33, 0.81), (0.23, 0.26, 0.3, 0.87)],
    'cloud_high': [(0.7, 0.73, 0.77, 0.045), (0.66, 0.69, 0.73, 0.09), (0.61, 0.64, 0.68, 0.15), (0.56, 0.59, 0.63, 0.22), (0.51, 0.54, 0.58, 0.3), (0.46, 0.49, 0.53, 0.39), (0.42, 0.45, 0.49, 0.48), (0.38, 0.41, 0.45, 0.57), (0.34, 0.37, 0.41, 0.66), (0.3, 0.33, 0.37, 0.74), (0.26, 0.29, 0.33, 0.81), (0.23, 0.26, 0.3, 0.87)],
    'wind_gusts': ['#e9f5dc', '#d3e99c', '#a8d453', '#f2e45e', '#ffc344', '#ffa132', '#f7832e', '#e86428', '#d4413b', '#b92b59', '#913074', '#662381'],
    'snowfall': ['#9edcfb', '#7cccf9', '#58b7f0', '#389fe4', '#2584d7', '#286aca', '#3557bc', '#4549af', '#60319e', '#582785', '#421f6e', '#30135b'],
}

def get_cmap(param):
    return ListedColormap(COLOR_STEPS[param], name=param+"_stufen")

def get_norm(param):
    return BoundaryNorm(COLOR_LEVELS[param], len(COLOR_STEPS[param]), clip=True)

def download(url, path, limit_mb):
    total=0
    try:
        with worker.session.get(url,stream=True,timeout=(30,120)) as r:
            r.raise_for_status()
            if int(r.headers.get('Content-Length','0')) > limit_mb*1024**2:
                raise RuntimeError('Download überschreitet Größenlimit')
            with open(path,'wb') as f:
                for block in r.iter_content(chunk_size=1024*1024):
                    if not block: continue
                    total+=len(block)
                    if total > limit_mb*1024**2: raise RuntimeError('Download zu groß')
                    f.write(block)
        if total==0: raise RuntimeError('Leerer Download')
        return total
    except Exception:
        path.unlink(missing_ok=True)
        raise

import tarfile
import time

GRID_UUID = 'c6b12daa91ad64045b26c1b6452a2a20'
GRID_SIZE = 542040
GRID_NAME = 'icon_grid_0047_R19B07_L.nc'
ARCHIVE_URL = ('https://swift.dkrz.de/v1/dkrz_4d992e1b-f237-4258-a2bc-138ca6a1cf59/'
               'icon-model-use-cases/nwp-local-R19B07.tar.bz2')
GRID_CACHE = CACHE/'tirol_grid_0047.npz'
BUNDLED = Path(__file__).resolve().with_name(GRID_CACHE.name)
REGION = np.array([LON_MIN,LON_MAX,LAT_MIN,LAT_MAX,GRID_MARGIN])

def read_cache(path):
    with np.load(path,allow_pickle=False) as d:
        if not np.array_equal(d['region'],REGION):
            raise ValueError('Kartenausschnitt geändert')
        idx=d['indices'].astype('int64')
        x=d['lon'].astype('float64')
        y=d['lat'].astype('float64')
        uid=str(d['grid_uuid'].item())
        count=int(d['total_points'].item())
    if uid!=GRID_UUID or count!=GRID_SIZE:
        raise ValueError('Falsches ICON-Gitter')
    if (idx.ndim!=1 or idx.shape!=x.shape or x.shape!=y.shape or len(idx)<100
        or idx.min()<0 or idx.max()>=count or not np.all(np.diff(idx)>0)
        or not np.isfinite(x).all() or not np.isfinite(y).all()
        or not (LON_MIN-GRID_MARGIN<=x.min()<LON_MIN<LON_MAX<x.max()<=LON_MAX+GRID_MARGIN)
        or not (LAT_MIN-GRID_MARGIN<=y.min()<LAT_MIN<LAT_MAX<y.max()<=LAT_MAX+GRID_MARGIN)):
        raise ValueError('Tirol-Gitter unvollständig')
    return idx,x,y,uid,count

def from_archive():
    # Nur die benötigte Datei lesen. Keine Archivpfade auf der Platte anlegen.
    target='nwp-local-R19B07/grids/'+GRID_NAME
    with requests.get(ARCHIVE_URL,stream=True,timeout=(30,120)) as response:
        response.raise_for_status()
        response.raw.decode_content=True
        with tarfile.open(fileobj=response.raw,mode='r|bz2',bufsize=1024*1024) as archive:
            for member in archive:
                if member.name.removeprefix('./')!=target:
                    continue
                if not member.isfile() or not 0<member.size<=600*1024**2:
                    raise ValueError('Ungültiger Gittereintrag')
                with archive.extractfile(member) as src, GRID_NC.open('wb') as dst:
                    shutil.copyfileobj(src,dst,1024*1024)
                return
    raise ValueError('Gitter fehlt im ICON-Archiv')

def make_cache():
    with Dataset(str(GRID_NC)) as ds:
        uid=str(ds.getncattr('uuidOfHGrid')).replace('-','').lower()
        x=np.degrees(np.asarray(ds.variables['clon'][:]).ravel())
        y=np.degrees(np.asarray(ds.variables['clat'][:]).ravel())
    if uid!=GRID_UUID or x.size!=GRID_SIZE or y.size!=GRID_SIZE:
        raise ValueError(f'Gitter passt nicht zu ICON-D2-RUC: {uid}, {x.size} Punkte')
    idx=np.flatnonzero((x>=LON_MIN-GRID_MARGIN)&(x<=LON_MAX+GRID_MARGIN)&
                       (y>=LAT_MIN-GRID_MARGIN)&(y<=LAT_MAX+GRID_MARGIN))
    part=GRID_CACHE.with_suffix('.part.npz')
    try:
        np.savez_compressed(part,indices=idx.astype('int32'),lon=x[idx],lat=y[idx],
                            grid_uuid=uid,total_points=x.size,region=REGION)
        result=read_cache(part)
        part.replace(GRID_CACHE)
        return result
    finally:
        part.unlink(missing_ok=True)

def get_grid():
    for path in (BUNDLED,GRID_CACHE):
        if path.is_file():
            try:
                result=read_cache(path)
                print('Verwende geprüftes Tirol-Gitter:',path)
                return result
            except Exception as exc:
                print('Gitterdatei verworfen:',path,exc)
    for attempt in range(2):
        try:
            print('Lade ICON-Gitter vom DKRZ:',ARCHIVE_URL,flush=True)
            from_archive()
            return make_cache()
        except Exception as exc:
            if attempt: raise
            print('Gitterabruf fehlgeschlagen:',repr(exc))
            time.sleep(3)
        finally:
            GRID_NC.unlink(missing_ok=True)

grid_indices,lon,lat,grid_uuid,total_points=get_grid()
if '--grid-only' in sys.argv:
    if not BUNDLED.exists():
        shutil.copyfile(GRID_CACHE,BUNDLED)
    read_cache(BUNDLED)
    print('Geprüftes Gitter für das Repository:',BUNDLED)
    sys.exit(0)
print('ICON-Gitterpunkte für Tirol:',len(lon))

r=requests.get(DWD_ROOT+'T_2M/r/',timeout=30)
r.raise_for_status()
links=re.findall(r'href\s*=\s*["\']([^"\']+)["\']',r.text,flags=re.I)
runs=sorted({name for link in links if re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}',name:=unquote(html.unescape(link)).rstrip('/').split('/')[-1])},reverse=True)
if not runs: raise RuntimeError('Keine DWD-Modellläufe gefunden')
print('Neuester gelisteter Modelllauf:',runs[0])

def read_grib(path,param):
    with open(path,'rb') as stream:
        gid=codes_grib_new_from_file(stream)
        if gid is None: raise RuntimeError('GRIB2 nicht dekodierbar')
        try:
            uuid=str(codes_get(gid,'uuidOfHGrid')).replace('-','').lower()
            short=str(codes_get(gid,'shortName'))
            units=str(codes_get(gid,'units'))
            point_count=int(codes_get(gid,'numberOfDataPoints'))
            raw=codes_get_array(gid,'values')
            missing_value=float(codes_get(gid,'missingValue'))
            if param in ('precipitation','snowfall'):
                step_type=str(codes_get(gid,'stepType'))
                start=int(codes_get(gid,'startStep'))
                end=int(codes_get(gid,'endStep'))
            else:
                step_type,start,end='',None,None
        finally:
            codes_release(gid)
    if uuid!=grid_uuid or point_count!=total_points or len(raw)!=total_points:
        raise RuntimeError('GRIB-Gitter stimmt nicht zum Tirol-Gitter')
    if short not in PARAMS[param]['short_names']:
        if param in ('wind_gusts','snowfall'):
            print(f'    DWD-GRIB-Kurzname {param}: {short} (aus {PARAMS[param]["dwd"]})', flush=True)
        else:
            raise RuntimeError('Unerwarteter GRIB-Parameter: '+short)
    selected=np.asarray(raw[grid_indices],dtype=np.float64)
    valid=np.isfinite(selected)&(selected!=missing_value)&(np.abs(selected)<1e20)
    if param=='temperature_2m':
        if units!='K': raise RuntimeError('Temperatureinheit: '+units)
        selected[valid]-=273.15
    elif param=='precipitation':
        if units not in ('kg m**-2','kg m-2','mm'): raise RuntimeError('Niederschlagseinheit: '+units)
    elif param=='wind_gusts':
        if units not in ('m s**-1','m s-1','m/s'):
            raise RuntimeError('Unbekannte Böeneinheit: '+units)
        selected[valid]*=3.6
        selected[valid]=np.maximum(selected[valid],0)
    elif param=='snowfall':
        if units not in ('kg m**-2','kg m-2','mm'):
            raise RuntimeError('Unbekannte Schneefalleinheit: '+units)
    elif param in ('cloud_cover','cloud_low','cloud_mid','cloud_high'):
        if units=='1': selected[valid]*=100
        elif units!='%': raise RuntimeError('Bewölkungseinheit: '+units)
        selected[valid]=np.clip(selected[valid],0,100)
    return selected,valid,step_type,start,end

def mercator_y(degrees):
    radians=np.radians(degrees)
    return np.log(np.tan(np.pi/4+radians/2))
def inverse_mercator(y):
    return np.degrees(2*np.arctan(np.exp(y))-np.pi/2)
def make_target_grid(w,h):
    x=LON_MIN+(np.arange(w)+.5)/w*(LON_MAX-LON_MIN)
    y=inverse_mercator(mercator_y(LAT_MAX)-(np.arange(h)+.5)/h*(mercator_y(LAT_MAX)-mercator_y(LAT_MIN)))
    return np.meshgrid(x,y)
XX,YY=make_target_grid(WIDTH,HEIGHT)
VX,VY=make_target_grid(VALUE_WIDTH,VALUE_HEIGHT)

# 16-Bit-Werte aus zwei 8-Bit-Farbkanälen rekonstruierbar.
# kodierter Wert = round(Wert * 100) + 32768;
# 65535 = fehlender Modellwert. PNG muss verlustfrei bleiben.
def encode_values_png(values,valid,filename):
    pixels=np.full(values.shape,65535,dtype=np.uint16)
    good=valid & np.isfinite(values)
    scaled=np.rint(values[good]*100+32768)
    if np.any((scaled<0)|(scaled>65534)):
        raise RuntimeError('Modellwert außerhalb des PNG-Kodierungsbereichs')
    pixels[good]=scaled.astype(np.uint16)
    rgba=np.empty((*values.shape,4),dtype=np.uint8)
    rgba[:,:,0]=(pixels>>8).astype(np.uint8)
    rgba[:,:,1]=(pixels&255).astype(np.uint8)
    rgba[:,:,2]=0
    rgba[:,:,3]=255
    Image.fromarray(rgba,'RGBA').save(filename,compress_level=3)

def point_values(values, valid, param):
    """Interpolierte Modellwerte an den beiden Archiv-Standorten."""
    if np.count_nonzero(valid) < 100:
        return {}

    tri,_,_=geometry(valid.tobytes())
    interp=mtri.LinearTriInterpolator(tri,values[valid])
    decimals = int(PARAMS[param].get('decimals', 2))
    out = {}

    for key, location in POINT_LOCATIONS.items():
        sampled = np.ma.asarray(
            interp(
                np.array([float(location['lon'])]),
                np.array([float(location['lat'])])
            )
        )

        mask = np.ma.getmaskarray(sampled)
        raw = sampled.filled(np.nan)

        if (
            raw.size == 0
            or bool(mask.ravel()[0])
            or not np.isfinite(raw.ravel()[0])
        ):
            value = None
        else:
            value = round(float(raw.ravel()[0]), decimals)

        out[key] = {
            'name': location['name'],
            'latitude': float(location['lat']),
            'longitude': float(location['lon']),
            'value': value,
        }

    return out


@lru_cache(maxsize=2)
def geometry(mask):
    valid=np.frombuffer(mask,dtype=np.bool_)
    lx,ly=lon[valid],lat[valid]
    tri=mtri.Triangulation(lx,ly)
    tri_lon=lx[tri.triangles]
    tri_lat=ly[tri.triangles]
    dx=np.diff(np.concatenate([tri_lon,tri_lon[:,:1]],axis=1),axis=1)*111.32*np.cos(np.radians((LAT_MIN+LAT_MAX)/2))
    dy=np.diff(np.concatenate([tri_lat,tri_lat[:,:1]],axis=1),axis=1)*111.32
    tri.set_mask(np.max(np.sqrt(dx**2+dy**2),axis=1)>7)
    find=tri.get_trifinder()
    return tri,find(XX,YY),find(VX,VY)

def sample_planes(coeff,ids,x,y):
    # Gleiche lineare Ebenengleichung wie bei Matplotlib, unveränderte Pixelzentren.
    z=coeff[ids,0]*x + coeff[ids,1]*y + coeff[ids,2]
    return np.ma.array(z,mask=(ids<0)|~np.isfinite(z))

def create_maps(values,valid,param,overlay_path,value_path):
    if np.count_nonzero(valid)<100: raise RuntimeError('Zu wenige gültige Modellpunkte')
    tri,big,small=geometry(valid.tobytes())
    coeff=tri.calculate_plane_coefficients(values[valid])
    rendered=sample_planes(coeff,big,XX,YY)
    render_valid=~np.ma.getmaskarray(rendered)&np.isfinite(rendered.filled(np.nan))
    cfg=PARAMS[param]
    cmap=get_cmap(param)
    norm=get_norm(param)
    rgba=cmap(norm(rendered.filled(cfg['limits'][0])),bytes=True)
    # Alpha aus der Colormap erhalten: bei Bewölkung entspricht er der Wolkendeckung.
    rgba[:,:,3]=np.where(render_valid,rgba[:,:,3],0).astype(np.uint8)
    # Beim Niederschlag bleiben trockene Flächen transparent:
    # Das Gelände der Grundkarte bleibt dadurch sichtbar.
    if param in ('precipitation','precipitation_sum','snowfall'):
        rgba[:,:,3]=np.where(render_valid & (rendered.filled(0)>0.0),255,0).astype(np.uint8)
    if param in ('cloud_cover','cloud_low','cloud_mid','cloud_high'):
        rgba[:,:,3]=np.where(render_valid & (rendered.filled(0)>0.0),rgba[:,:,3],0).astype(np.uint8)
    if param == 'wind_gusts':
        rgba[:,:,3]=np.where(render_valid & (rendered.filled(0)>=20.0),220,0).astype(np.uint8)
    if param in ('precipitation','precipitation_sum'):
        n_visible=int(np.count_nonzero(rgba[:,:,3]))
        n_valid=int(np.count_nonzero(render_valid))
        sample=tuple(int(v) for v in rgba.reshape(-1,4)[np.argmax(rgba[:,:,3]>0),:3]) if n_visible else None
        print(f'    BLAUKONTROLLE {overlay_path.name}: {n_visible} sichtbare Niederschlags-Pixel / {n_valid} gueltige Pixel; Beispiel-RGB={sample}',flush=True)
    Image.fromarray(rgba,'RGBA').save(overlay_path,compress_level=3)
    del rgba,rendered
    sampled=sample_planes(coeff,small,VX,VY)
    sampled_good=~np.ma.getmaskarray(sampled)&np.isfinite(sampled.filled(np.nan))
    encode_values_png(sampled.filled(0),sampled_good,value_path)


def create_legend(param):
    cfg=PARAMS[param]
    lo,hi=cfg['limits']
    fig=plt.figure(figsize=(5.8,1.05),dpi=160)
    ax=fig.add_axes([.06,.40,.88,.28])
    if param in ('cloud_cover','cloud_low','cloud_mid','cloud_high'):
        ax.set_facecolor('#e3e9ef')  # Heller Hintergrund für transparente Graustufen
    cb=ColorbarBase(ax,cmap=get_cmap(param),norm=get_norm(param),orientation='horizontal')
    if param=='temperature_2m': ticks=list(range(-5,26,5))
    elif param=='precipitation': ticks=[0,1,2,5,10,15,20]
    elif param=='precipitation_sum': ticks=[0,5,10,20,30,40,50]
    elif param=='wind_gusts': ticks=[0,20,40,60,80,100,120]
    elif param=='snowfall': ticks=[0,1,2,4,6,8,10]
    else: ticks=[0,20,40,60,80,100]
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=10,pad=2)
    fig.savefig(OUT/cfg['legend'],transparent=True,bbox_inches='tight',pad_inches=.06)
    plt.close(fig)

def process_run(run):
    encoded=quote(run,safe='-T')
    with TemporaryDirectory(dir=TMP) as folder:
        pool=ThreadPoolExecutor(max_workers=4)
        try:
            jobs={}
            # Letzte Stunde zuerst, damit fehlende Modellläufe früh auffallen.
            for hour in [HOURS[-1],*HOURS[:-1]]:
                for param,cfg in PARAMS.items():
                    if param=='precipitation_sum': continue
                    path=Path(folder)/f'{param}_{hour}.grib2'
                    url=f'{DWD_ROOT}{cfg["dwd"]}/r/{encoded}/s/PT{hour:03d}H00M.grib2'
                    jobs[param,hour]=(path,pool.submit(fetch_hour,url,path))
                if hour==HOURS[-1]:
                    for _,future in jobs.values(): future.result()
            return render_run(run,jobs)
        finally:
            pool.shutdown(wait=True,cancel_futures=True)

def render_run(run,jobs):
    run_utc=datetime.strptime(run,'%Y-%m-%dT%H:%M').replace(tzinfo=timezone.utc)
    result={}
    for param,cfg in PARAMS.items():
        if param=='precipitation_sum':
            continue  # direkt aus den bereits dekodierten Niederschlagsstunden berechnen
        print('\nParameter:',cfg['name'])
        frames=[]
        previous_accum=None
        previous_end=None
        previous_valid=None
        cumulative_sum=None
        cumulative_valid=None
        sum_frames=[]
        for hour in HOURS:
            path,future=jobs[param,hour]
            print(f'  +{hour:02d} h:',end=' ',flush=True)
            try:
                size=future.result()
                values,valid,step_type,start,end=read_grib(path,param)
            finally:
                path.unlink(missing_ok=True)
            if param in ('precipitation','snowfall'):
                if step_type!='accum' or end!=hour:
                    raise RuntimeError(f'Unerwartetes Niederschlagsintervall: {step_type} {start}-{end} h')
                if start==hour-1:
                    hourly=values.copy()
                elif start==0:
                    if hour==1:
                        hourly=values.copy()
                    else:
                        if previous_accum is None or previous_end!=hour-1 or previous_valid is None:
                            raise RuntimeError('Vorherige Niederschlagsakkumulation fehlt')
                        valid=valid&previous_valid
                        hourly=values-previous_accum
                else:
                    raise RuntimeError(f'Unbekanntes Niederschlagsintervall {start}-{end} h')
                raw_precip=values.copy()
                raw_valid=valid.copy()
                # Erst NACH der Berechnung aktualisieren, bei +1 h ebenfalls.
                if start==0:
                    previous_accum=values.copy()
                    previous_end=end
                    previous_valid=valid.copy()
                else:
                    previous_accum=previous_end=previous_valid=None
                if np.any(hourly[valid]<-0.01):
                    raise RuntimeError('Negative Niederschlagsdifferenz; Intervalle prüfen')
                values=np.maximum(hourly,0)
                # Niederschlagssumme vom Modellbeginn bis zur Vorhersagestunde.
                # Für Schneefall wird dagegen nur das Stundenintervall ausgegeben.
                # Bei 0-h-Akkumulation direkt den Gesamtwert übernehmen;
                # bei Stundenintervallen die Einzelstunden aufsummieren.
                if param=='precipitation' and start==0:
                    cumulative_sum=np.maximum(raw_precip,0)
                    cumulative_valid=raw_valid.copy()
                elif param=='precipitation':
                    if cumulative_sum is None:
                        cumulative_sum=values.copy()
                        cumulative_valid=valid.copy()
                    else:
                        cumulative_sum=cumulative_sum+values
                        cumulative_valid=np.logical_and(cumulative_valid,valid)
                print(f'Intervall {start}-{end} h |',end=' ')
            png=f'icon_d2_ruc_{param}_{hour:03d}.png'
            value_png=f'icon_d2_ruc_{param}_{hour:03d}_werte.png'
            create_maps(values,valid,param,OUT/png,OUT/value_png)
            frames.append({'forecast_hour':hour,'valid_time_utc':(run_utc+timedelta(hours=hour)).isoformat(),'image':png,'values_image':value_png,'points':point_values(values,valid,param)})
            if param=='precipitation':
                sum_png=f'icon_d2_ruc_precipitation_sum_{hour:03d}.png'
                sum_value_png=f'icon_d2_ruc_precipitation_sum_{hour:03d}_werte.png'
                create_maps(cumulative_sum,cumulative_valid,'precipitation_sum',OUT/sum_png,OUT/sum_value_png)
                sum_frames.append({'forecast_hour':hour,'valid_time_utc':(run_utc+timedelta(hours=hour)).isoformat(),'image':sum_png,'values_image':sum_value_png,'points':point_values(cumulative_sum,cumulative_valid,'precipitation_sum')})
            print(f'OK | {size/1024:.1f} KB')
        result[param]={'name':cfg['name'],'unit':cfg['unit'],'legend':cfg['legend'],'frames':frames}
        if param=='precipitation':
            sum_cfg=PARAMS['precipitation_sum']
            result['precipitation_sum']={'name':sum_cfg['name'],'unit':sum_cfg['unit'],'legend':sum_cfg['legend'],'frames':sum_frames}
    return result,run_utc

selected_data=selected_run=None
for run in runs[:8]:
    stamp=datetime.strptime(run,'%Y-%m-%dT%H:%M').replace(tzinfo=timezone.utc)
    if not timedelta(0)<=datetime.now(timezone.utc)-stamp<=timedelta(hours=8): continue
    started=time.perf_counter()
    print('Prüfe Modelllauf:',run)
    for old in OUT.iterdir():
        if old.is_file(): old.unlink()
    try:
        selected_data,selected_run=process_run(run)
        print(f'Downloads und Karten: {time.perf_counter()-started:.1f} s')
        break
    except Exception as e:
        print('Modelllauf nicht vollständig:',type(e).__name__,str(e))
if selected_data is None:
    raise RuntimeError('Kein vollständiger Modelllauf gefunden. Bitte die Ausgabe senden, noch nichts hochladen.')
for param in PARAMS: create_legend(param)

first=selected_data['temperature_2m']['frames'][0]
metadata={
 'model':'ICON-D2-RUC','provider':'DWD','generated_at_utc':datetime.now(timezone.utc).isoformat(),
 'model_run_utc':selected_run.isoformat(),
 'bounds':[[LAT_MIN,LON_MIN],[LAT_MAX,LON_MAX]],
 'center':[47.2692,11.4041],
 'projection':'EPSG:3857','width':WIDTH,'height':HEIGHT,
 'values_encoding':{'kind':'png-rg16-offset','scale':100,'offset':32768,'missing':65535,'width':VALUE_WIDTH,'height':VALUE_HEIGHT},
 'point_locations':POINT_LOCATIONS,
 'parameters':selected_data,
 'parameter':'temperature_2m','image':first['image'],'legend':PARAMS['temperature_2m']['legend'],
 'valid_time_utc':first['valid_time_utc'],'grid_uuid':grid_uuid
}
JSON_FILE=OUT/'icon_d2_ruc_tirol_metadata.json'
JSON_FILE.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
for param in PARAMS:
    frames=metadata['parameters'][param]['frames']
    if len(frames)!=27: raise RuntimeError('Fehlende Stunden bei '+param)
    for frame in frames:
        for field in ('image','values_image'):
            path=OUT/frame[field]
            if not path.exists(): raise RuntimeError('Fehlende Datei: '+str(path))
            with Image.open(path) as im: im.verify()
    with Image.open(OUT/PARAMS[param]['legend']) as im: im.verify()
    print(param+': 27 Wetterbilder und 27 Wertebilder geprüft')
size=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
print('\nModelllauf UTC:',selected_run.isoformat())
print('Gesamtgröße der Wetterdateien:',round(size/1024**2,2),'MB')
print('Anzahl Ausgabedateien:',len(list(OUT.iterdir())))
for param in PARAMS:
    print('\nVorschau',PARAMS[param]['name'],'+6 h')

print(f'\n✅ Alle {27*len(PARAMS)} Karten und {27*len(PARAMS)} Wertebilder erstellt und geprüft.')
print('Bereit zur vollständigen GitHub-Pages-Prüfung und Veröffentlichung.')
