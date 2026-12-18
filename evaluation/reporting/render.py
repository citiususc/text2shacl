"""Self-contained tables and inline SVG, projected only from canonical metrics."""
from html import escape
import json
import math

BLOCKS=[('A. Identity and reproducibility','identity'),('B. Persisted official metrics','official'),
        ('C. Structural metrics','structural'),('D. Structural discrepancies','discrepancies'),
        ('E. Execution and functional outcomes','execution'),('F. Reviews and Assumptions','reviews'),
        ('G. Efficiency','efficiency'),('H. Component observations','components')]


def _text(value):
    if value is None:
        return 'unknown / N/A (consult state and coverage)'
    if isinstance(value,(dict,list)):
        return json.dumps(value,ensure_ascii=False,sort_keys=True)
    return str(value)


def table(rows,caption):
    if not rows:
        return '<p>No observations recorded for '+escape(caption)+'.</p>'
    fields=list(dict.fromkeys(k for row in rows for k in row))
    return ('<div class="table-scroll"><table><caption>'+escape(caption)+'</caption><thead><tr>'+
        ''.join('<th scope="col">'+escape(str(k))+'</th>' for k in fields)+'</tr></thead><tbody>'+
        ''.join('<tr>'+''.join('<td>'+escape(_text(row.get(k)))+'</td>' for k in fields)+'</tr>' for row in rows)+
        '</tbody></table></div>')


def _tables(value,label):
    if isinstance(value,list) and value and all(isinstance(v,dict) for v in value):
        return table(value,label)
    if isinstance(value,dict):
        leaves=[dict(field=k,value=v) for k,v in value.items() if not isinstance(v,(dict,list))]
        pieces=[table(leaves,label)] if leaves else []
        for k,v in value.items():
            if isinstance(v,(dict,list)):
                pieces.append(_tables(v,label+' / '+str(k)))
        return '\n'.join(pieces) or '<p>No recorded fields: '+escape(label)+'.</p>'
    if isinstance(value,list):
        return table([dict(value=v) for v in value],label)
    return table([dict(value=value)],label)


def bars(values,title,*,fraction=False):
    measured=[(str(k),v) for k,v in values.items() if isinstance(v,(int,float)) and math.isfinite(v) and v>=0]
    if not measured:
        return '<p>Chart unavailable: '+escape(title)+'.</p>'
    maximum=1 if fraction else max([v for _,v in measured]+[1])
    height=50+34*len(measured)
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 760 {height}" aria-label="'+escape(title,quote=True)+'">',
         '<title>'+escape(title)+'</title>']
    for i,(name,value) in enumerate(measured):
        y=30+34*i
        label=f'{value:.3f}' if fraction else str(value)
        out.append(f'<text x="4" y="{y+17}">'+escape(name)+'</text>')
        out.append(f'<rect x="250" y="{y}" width="{400*value/maximum:.3f}" height="24" fill="#2563a6"/>')
        out.append(f'<text x="665" y="{y+17}">'+escape(label)+'</text>')
    out.append('</svg>')
    return '\n'.join(out)


def render(report):
    campaigns=report.get('campaigns') or [report]
    body=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>Text2SHACL report</title><style>body{font:15px system-ui;max-width:1250px;margin:2em auto;padding:1em;color:#182a3a}h2,h3{border-bottom:1px solid #ccd5de}table{border-collapse:collapse;width:100%;margin:1em 0}caption{text-align:left;font-weight:bold;padding:.5em 0}td,th{border:1px solid #ccd5de;padding:.45em;text-align:left;vertical-align:top;overflow-wrap:anywhere;max-width:50em}th{background:#edf3f8}.table-scroll{overflow:auto}svg{max-width:850px;width:100%;background:#f8fafc}text{font:14px system-ui}nav a{margin-right:1em}section{margin-bottom:2em}</style></head><body>',
        '<h1>Text2SHACL evaluation report</h1>',
        '<p>Offline persisted evidence. Null means unavailable, never measured zero. Read state, support and methodological notes beside each value.</p>']
    for index,campaign in enumerate(campaigns):
        body.append('<h2>'+escape(str(campaign['identity'].get('run_id','Unknown run')))+'</h2>')
        body.append('<nav>'+''.join(f'<a href="#campaign-{index}-{chr(65+i)}">{chr(65+i)}</a>' for i in range(8))+'</nav>')
        for i,(title,key) in enumerate(BLOCKS):
            body.extend([f'<section id="campaign-{index}-{chr(65+i)}"><h3>'+escape(title)+'</h3>'])
            if key=='execution':
                body.append(bars(campaign['execution']['translation_statuses'],'Completed translation outcomes (counts)'))
            if key=='structural':
                dashboard=campaign['structural'].get('dashboard') or {}
                body.append(bars({k:(dashboard.get(k,{}).get('global',{}).get('micro') or {}).get('f1')
                    for k in ('targets','paths','constraints')},'Scoped structural micro F1 (0–1)',fraction=True))
            body.append(_tables(campaign[key],title))
            body.append('</section>')
        body.extend(['<h3>Coverage, limitations and warnings</h3>',_tables(
            {k:campaign[k] for k in ('coverage','populations','warnings','limitations')},'Methodological notes')])
    if 'comparisons' in report:
        body.append('<h2>Paired primary comparisons</h2>')
        for i,comparison in enumerate(report['comparisons'],1):
            body.append(_tables(comparison,f'Run {i} versus baseline run 0'))
    body.append('</body></html>')
    return '\n'.join(body)+'\n'
