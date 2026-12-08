"""Frozen original predictions, append-only decisions and exact manual drafts."""
import hashlib
import json
import math
import os
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def new_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)


class Conflict(ValueError):
    pass


def check_points(points, width, height, final=False):
    """Validate, never normalize, clip, smooth, deduplicate or repair vertices."""
    if not isinstance(points, list) or len(points) > 20000 or (final and len(points) < 3):
        raise ValueError('Poligon mora imati najmanje 3 vrha; nacrt može biti prazan.')
    for p in points:
        if not isinstance(p, list) or len(p) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in p):
            raise ValueError('Koordinate vrhova moraju biti konačni brojevi [x,y].')
        if not (0 <= p[0] < width and 0 <= p[1] < height):
            raise ValueError('Vrh je izvan izvornog cropa; nije automatski pomaknut.')
    if final:
        from scripts.ruler_v7.web_reference_annotation import validate_polygon
        validate_polygon(points, width, height)
    return points


def raster(points, size):
    """Derived YOLO/OpenCV bitmap; the separately stored float vertices stay exact."""
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    if points:
        cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 255)
    return mask


def original_polygon(mask):
    """Only return a native contour walk if it reproduces every original pixel."""
    if mask is None or not np.any(mask):
        raise ValueError('Izvorna maska je prazna. Nacrtajte novu konturu ili isključite slučaj.')
    paths, hierarchy = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(paths) != 1:
        raise ValueError('Maska ima više komponenti ili rupe; potreban je novi poligon ili isključenje, bez automatskog popravka.')
    points = paths[0][:, 0, :].tolist()
    if len(points) < 3 or not np.array_equal(raster(points, [mask.shape[1], mask.shape[0]]) > 0, mask > 0):
        raise ValueError('Izvorna maska nije pixel-exact predstavljiva jednim YOLO poligonom. Nacrtajte novu ili isključite.')
    return points


class Catalogue:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / 'catalogue.json'
        self.manifest = json.loads(self.path.read_text())
        self.seal = json.loads((self.root / 'frozen_seal.json').read_text())
        self.cases = self.manifest['cases']
        self.by_id = {r['case_id']: r for r in self.cases}
        self.identity = sha(self.path)
        if not self.cases or len(self.cases) != len(self.by_id):
            raise ValueError('Potrebni su jedinstveni neprazni slučajevi.')
        self.verify()

    def file(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Datoteka nije unutar izoliranog pregleda.')
        return path

    def verify(self):
        if sha(self.path) != self.seal['catalogue_sha256']:
            raise ValueError('Zamrznuti katalog je promijenjen.')
        for name, digest in self.seal['files'].items():
            if sha(self.file(name)) != digest:
                raise ValueError('Izvorna predikcija/crop je promijenjen: ' + name)

    def mask(self, case):
        if not case['original_mask']:
            return None
        mask = cv2.imread(str(self.file(case['original_mask'])), cv2.IMREAD_GRAYSCALE)
        if mask is None or sha(self.file(case['original_mask'])) != case['original_mask_sha256']:
            raise ValueError('Izvorna maska nije dostupna ili je promijenjena.')
        return mask


class Review:
    def __init__(self, catalogue):
        self.catalogue = catalogue
        self.root = catalogue.root
        self.db = self.root / 'decisions.sqlite3'
        self.lock = threading.RLock()
        with self.connection() as con:
            con.executescript('''
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
 id INTEGER PRIMARY KEY,case_id TEXT NOT NULL,case_revision INTEGER NOT NULL,
 client_id TEXT NOT NULL UNIQUE,request_hash TEXT NOT NULL,payload TEXT NOT NULL,event_hash TEXT NOT NULL UNIQUE);
CREATE INDEX IF NOT EXISTS case_history ON events(case_id,id);
CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT,'append-only'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT,'append-only'); END;
''')
            con.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)', ('catalogue_sha256', catalogue.identity))
            if con.execute('SELECT value FROM metadata WHERE key=?', ('catalogue_sha256',)).fetchone()[0] != catalogue.identity:
                raise ValueError('Odluke pripadaju drugom katalogu.')
        self.verify_history()

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.db, timeout=30)) as con:
            con.row_factory = sqlite3.Row
            con.execute('PRAGMA synchronous=FULL')
            with con:
                yield con

    def initial(self, case_id):
        return {'case_id': case_id, 'revision': 0, 'status': 'unreviewed', 'polygon': None,
                'decision': None, 'draft': {'active': False, 'points': [], 'closed': False, 'view': None},
                'last_actor': None, 'updated_at': None}

    def _case(self, con, case_id):
        row = con.execute('SELECT payload FROM events WHERE case_id=? ORDER BY id DESC LIMIT 1', (case_id,)).fetchone()
        return json.loads(row['payload'])['state'] if row else self.initial(case_id)

    def case(self, case_id):
        if case_id not in self.catalogue.by_id:
            raise ValueError('Nepoznat slučaj.')
        with self.lock, self.connection() as con:
            return self._case(con, case_id)

    def snapshot(self):
        with self.lock, self.connection() as con:
            states = {c['case_id']: self.initial(c['case_id']) for c in self.catalogue.cases}
            revision = con.execute('SELECT COALESCE(MAX(id),0) FROM events').fetchone()[0]
            for row in con.execute('SELECT e.id,e.payload FROM events e JOIN (SELECT case_id,MAX(id) AS latest FROM events GROUP BY case_id) x ON e.id=x.latest'):
                payload = json.loads(row['payload'])
                states[payload['state']['case_id']] = payload['state']
        counts = {'total': len(states), **{k: sum(s['status'] == k for s in states.values())
                                         for k in ('confirmed','redrawn','excluded','unreviewed')}}
        return {'revision': revision, 'counts': counts, 'states': states,
                'catalogue_sha256': self.catalogue.identity, 'training_started': False}

    def verify_history(self):
        previous = ''
        revisions = {}
        with self.connection() as con:
            for row in con.execute('SELECT * FROM events ORDER BY id'):
                p = json.loads(row['payload'])
                key = row['case_id']
                if p['previous_hash'] != previous or fingerprint(p) != row['event_hash']:
                    raise ValueError('Lanac odluka/nacrta je promijenjen.')
                if key not in self.catalogue.by_id or row['case_revision'] != revisions.get(key,0)+1:
                    raise ValueError('Identitet ili revizija slučaja ne odgovara.')
                if p['catalogue_sha256'] != self.catalogue.identity:
                    raise ValueError('Događaj ne pripada izvornom katalogu.')
                revisions[key] = row['case_revision'];previous = row['event_hash']

    def update(self, request):
        case_id = request.get('case_id')
        if case_id not in self.catalogue.by_id:
            raise ValueError('Nepoznat slučaj.')
        action = request.get('action')
        if action not in {'draft','confirmed','redrawn','excluded','reset_draft','view'}:
            raise ValueError('Nepoznata radnja.')
        actor = request.get('actor')
        if not isinstance(actor,str) or not 1 <= len(actor.strip()) <= 80:
            raise ValueError('Unesite korisničko ime.')
        client_id = request.get('client_id')
        if not isinstance(client_id,str) or not 8 <= len(client_id) <= 100:
            raise ValueError('Potreban je jedinstven ID zahtjeva.')
        expected = request.get('expected_revision')
        if type(expected) is not int:
            raise ValueError('Potreban je broj revizije.')
        request_hash = fingerprint({k:v for k,v in request.items() if k!='expected_revision'})
        case = self.catalogue.by_id[case_id]
        width,height = case['crop_size']
        if sha(self.catalogue.file(case['crop'])) != case['crop_sha256']:
            raise ValueError('Crop je promijenjen.')
        with self.lock, self.connection() as con:
            con.execute('BEGIN IMMEDIATE')
            old = con.execute('SELECT * FROM events WHERE client_id=?', (client_id,)).fetchone()
            if old:
                if old['request_hash'] != request_hash:
                    raise Conflict('Isti ID zahtjeva ima drukčiji sadržaj.')
                return {'state':json.loads(old['payload'])['state'],'event_id':old['id'],'reused':True}
            state = self._case(con,case_id)
            if state['revision'] != expected:
                raise Conflict('Slučaj je promijenjen u drugoj kartici. Lokalni nacrt je sačuvan; nemojte ga prepisati osvježavanjem.')
            stamp = now()
            if action == 'draft':
                draft = request.get('draft')
                if not isinstance(draft,dict) or type(draft.get('closed')) is not bool:
                    raise ValueError('Neispravan nacrt.')
                check_points(draft.get('points'),width,height)
                if draft['closed'] and len(draft['points']) < 3:
                    raise ValueError('Za zatvaranje su potrebna najmanje tri vrha.')
                state.update(status='unreviewed',polygon=None,decision=None,
                             draft={'active':True,'points':draft['points'],'closed':draft['closed'],'view':draft.get('view')})
            elif action == 'view':
                state['draft']['view'] = request.get('view')
            elif action == 'reset_draft':
                state.update(status='unreviewed',polygon=None,decision=None,
                             draft={'active':False,'points':[],'closed':False,'view':state['draft'].get('view')})
            elif action == 'confirmed':
                points = original_polygon(self.catalogue.mask(case))
                state.update(status='confirmed',polygon=points,
                             decision={'method':'confirmed','actor':actor.strip(),'decided_at':stamp,'client_id':client_id},
                             draft={'active':False,'points':[],'closed':False,'view':state['draft'].get('view')})
            elif action == 'redrawn':
                points = request.get('polygon')
                check_points(points,width,height,final=True)
                if not state['draft']['active'] or not state['draft']['closed'] or points != state['draft']['points']:
                    raise ValueError('Spremite upravo zatvoreni vlastiti nacrt; model se ne zamjenjuje za ručni poligon.')
                if not raster(points,case['crop_size']).any():
                    raise ValueError('Nacrt daje praznu masku; nije automatski popravljen.')
                state.update(status='redrawn',polygon=points,
                             decision={'method':'redrawn','actor':actor.strip(),'decided_at':stamp,'client_id':client_id},
                             draft={**state['draft'],'active':False})
            elif action == 'excluded':
                state.update(status='excluded',polygon=None,
                             decision={'method':'excluded','actor':actor.strip(),'decided_at':stamp,'client_id':client_id,
                                       'reason':str(request.get('reason',''))[:2000]},
                             draft={**state['draft'],'active':False})
            state.update(revision=expected+1,last_actor=actor.strip(),updated_at=stamp)
            previous = con.execute('SELECT event_hash FROM events ORDER BY id DESC LIMIT 1').fetchone()
            payload = {'state':state,'action':action,'actor':actor.strip(),'created_at':stamp,
                       'catalogue_sha256':self.catalogue.identity,'source_sha256':case['source_sha256'],
                       'crop_sha256':case['crop_sha256'],'original_mask_sha256':case['original_mask_sha256'],
                       'previous_hash':previous['event_hash'] if previous else ''}
            event_hash = fingerprint(payload)
            cursor = con.execute('INSERT INTO events(case_id,case_revision,client_id,request_hash,payload,event_hash) VALUES (?,?,?,?,?,?)',
                                 (case_id,state['revision'],client_id,request_hash,canonical(payload),event_hash))
            return {'state':state,'event_id':cursor.lastrowid,'reused':False}

    def backup(self):
        with self.lock:
            self.verify_history()
            folder = self.root / 'decision_backups' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            folder.mkdir(parents=True,exist_ok=False)
            with closing(sqlite3.connect(self.db.as_uri()+'?mode=ro',uri=True)) as src,closing(sqlite3.connect(folder/'decisions.sqlite3')) as dst:
                src.backup(dst)
                if dst.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
                    raise ValueError('Sigurnosna kopija odluka nije valjana.')
            new_json(folder/'snapshot.json',self.snapshot())
            new_json(folder/'seal.json',{'files':{p.name:sha(p) for p in folder.iterdir() if p.is_file()}})
            return str(folder)
