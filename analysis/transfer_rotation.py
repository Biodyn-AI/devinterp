"""Exploratory application of the same blind schedules to the paired wording test."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'format'))
from score import collect
from rotation import rotation,FAMILIES,emit_csv
rows=[]
for f in FAMILIES:
    for phrase in (0,1):
        x=collect(f,phrase)
        mask=x['eligible']
        for visits in (4,6,8):
            rec=rotation(x['release'][:,mask],x['contrast'][mask],visits/16)
            print(f,phrase,visits,rec)
            rows.append(dict(model=f,phrase=phrase,count=visits,**rec))
emit_csv('transfer_rotation.csv',rows)
