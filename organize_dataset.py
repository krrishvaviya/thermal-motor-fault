import os, re, glob, random, shutil, zipfile

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, 'raw_download')
TMP = os.path.join(BASE, '_unzipped')
OUT = os.path.join(BASE, 'dataset')
EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

HEALTHY = {'hfl', 'hml', 'hnl', 'healthy', 'normal'}
CORRODED = {'cfl', 'cml', 'cnl', 'corroded', 'corrosion', 'faulty', 'fault'}

for z in glob.glob(os.path.join(RAW, '*.zip')):
    print('Unzipping', z)
    with zipfile.ZipFile(z) as f:
        f.extractall(TMP)

search_root = TMP if os.path.isdir(TMP) else RAW
files = [p for p in glob.glob(os.path.join(search_root, '**', '*'), recursive=True)
         if p.lower().endswith(EXT)]
print('Images found:', len(files))
if not files:
    raise SystemExit('No images found. Put the dataset ZIP (or unzipped folders) in raw_download/')

def label_of(path):
    rel = os.path.relpath(path, search_root).lower()
    tokens = set(re.split(r'[^a-z0-9]+', rel))
    if tokens & CORRODED or 'corrod' in rel:
        return 'corroded'
    if tokens & HEALTHY or 'healthy' in rel:
        return 'healthy'
    return None

groups = {'healthy': [], 'corroded': []}
unknown = []
for p in files:
    l = label_of(p)
    (groups[l] if l else unknown).append(p)

print('healthy:', len(groups['healthy']), ' corroded:', len(groups['corroded']), ' unknown:', len(unknown))
if unknown:
    print('Could not label these (check the names), first 5:')
    for u in unknown[:5]:
        print('  ', os.path.relpath(u, search_root))

random.seed(42)
for cls, items in groups.items():
    random.shuffle(items)
    n = len(items)
    parts = {'train': items[:int(0.7 * n)],
             'val': items[int(0.7 * n):int(0.85 * n)],
             'test': items[int(0.85 * n):]}
    for split, lst in parts.items():
        d = os.path.join(OUT, split, cls)
        os.makedirs(d, exist_ok=True)
        for i, src in enumerate(lst):
            name = f'{i:04d}_' + os.path.basename(src)
            shutil.copy(src, os.path.join(d, name))

print('\nFinal counts:')
for s in ['train', 'val', 'test']:
    for c in ['healthy', 'corroded']:
        d = os.path.join(OUT, s, c)
        k = len([x for x in os.listdir(d) if x.lower().endswith(EXT)])
        print(f'  {s}/{c}: {k}')
shutil.rmtree(TMP, ignore_errors=True)
print('\nDone. Upload the whole dataset folder to Google Drive > motor_project.')
