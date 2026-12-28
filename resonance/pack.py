"""Save only derived numeric traces and operating points from simulated cases."""
import json
import numpy as np
from identify import trace, LINES
from results import jobs, TABLE


def pack():
    fields = ['relative',*LINES,*[f'{q}{b}' for b in (4,20,21) for q in 'PQV']]
    data = {}
    for job in jobs():
        tag = job['tag']
        if job.get('kind') == 'astr':
            continue
        for rate in ([100,500] if tag in ('b4','b20','b21') else [100]):
            t,d,info = trace(tag,rate)
            data[tag+'_info'] = json.dumps(info)
            data[tag+'_'+str(rate)] = np.column_stack([d[k] for k in fields])
    np.savez_compressed(TABLE/'synthetic.npz',fields=fields,**data)


if __name__ == '__main__':
    pack()
