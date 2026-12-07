"""Exclusive, resumable program-preparation ownership for cooperating workers."""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime,timezone
import json,os,time,uuid


@contextmanager
def source_claim(directory,key,owner,*,stop=lambda:False,waiting=lambda:None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if Path(key).name!=key:raise ValueError('Claim key must be a simple candidate ID.')
    path=directory/(key+'.lock');token=uuid.uuid4().hex
    record={'candidate_id':key,'owner':owner,'token':token,'pid':os.getpid(),
            'started_utc':datetime.now(timezone.utc).isoformat()}
    while True:
        if stop():yield None;return
        try:
            with path.open('x',encoding='utf-8') as stream:
                json.dump(record,stream);stream.flush();os.fsync(stream.fileno())
            break
        except FileExistsError:
            waiting();time.sleep(1)
    try:
        yield record
    finally:
        current=json.loads(path.read_text())
        if current['token']!=token:raise RuntimeError('Preparation claim ownership changed; preserve the claim.')
        path.unlink()  # Only this exact, owned transient lock; no result deleted.
