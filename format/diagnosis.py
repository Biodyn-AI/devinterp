"""Exploratory alternative feedback comparator on both refusal formats."""
from score import FAMILIES, collect, simulate
for i,family in enumerate(FAMILIES):
    for j in (0,1):
        p=collect(family,j)
        use=p['eligible']
        estimates=simulate(p['release'][:,use],p['margin'][use],43200+i*100+10*j)
        print(family,j,'margin',estimates['contrast'],'random',estimates['random'])
