"""Report-only structural views. Existing scientific metrics remain unchanged."""
from rdflib import Graph, SH
from .atoms.atoms import from_text
from .atoms.compare import compare, scores


def _pool(rows):
    out = {'micro': scores(*(sum(r[k] for r in rows) for k in ('tp','fp','fn'))) if rows else
           {k:None for k in ('tp','fp','fn','precision','recall','f1','gold_count','pred_count','vacuous')},
           'support_cases': len(rows), 'empty_denominator_cases': sum(r['vacuous'] for r in rows)}
    out['macro'] = {}
    for key in ('precision','recall','f1'):
        defined = [r[key] for r in rows if r[key] is not None]
        out['macro'][key] = sum(defined)/len(defined) if defined else None
        out['macro'][key+'_support'] = len(defined)
    return out


def _path_type(path):
    if path[0] == 'I':
        return 'predicate'
    if path[0] == 'sequence':
        return 'sequence'
    if path[0] == 'structure' and len(path[1]) == 1:
        return path[1][0][0].split('#')[-1]
    return path[0]


def _formal_atoms(atoms):
    result=set()
    for target,path,component,value,severity in atoms:
        if component=='qualified':
            params=dict(value)
            shape=params.get(str(SH.qualifiedValueShape))
            disjoint=params.get(str(SH.qualifiedValueShapesDisjoint),('boolean',False))
            for name in ('qualifiedMinCount','qualifiedMaxCount'):
                if str(SH[name]) in params:
                    result.add((target,path,name[0].upper()+name[1:]+'ConstraintComponent',
                                (shape,params[str(SH[name])],disjoint),severity))
        else:
            result.add((target,path,component[0].upper()+component[1:]+'ConstraintComponent',value,severity))
    return result


def case_comparison(gold, prediction):
    g, p = from_text(gold), from_text(prediction)
    compared = compare(g, p)
    groups = {'targets': (g.targets,p.targets,lambda x: x[0]),
              'paths': (g.paths,p.paths,lambda x: _path_type(x[1])),
              'constraints': (_formal_atoms(g.atoms),_formal_atoms(p.atoms),lambda x: x[2])}
    views = {}
    for family,(a,b,kind) in groups.items():
        names = {kind(x) for x in a | b}
        views[family] = None if compared['families'] is None else {
            'global': scores(len(a&b),len(b-a),len(a-b)),
            'by_type': {name:scores(len({x for x in a&b if kind(x)==name}),
                                    len({x for x in b-a if kind(x)==name}),
                                    len({x for x in a-b if kind(x)==name})) for name in sorted(names)}}
    return compared, views


def dashboard(records,complete_view=True):
    out = {}
    for family in ('targets','paths','constraints'):
        rows = [r['views'][family] for r in records if r['views'][family] is not None]
        types = sorted({t for r in rows for t in r['by_type']})
        out[family] = {'global':_pool([r['global'] for r in rows]),
            'by_type':{t:_pool([r['by_type'].get(t,scores(0,0,0)) for r in rows]) for t in types}}
    out['method'] = ('Scoped canonical atom sets, exact RDF-term/content normalization from atoms; macro P/R/F1 '
                     'exclude undefined denominators separately. Implicit class targets are class targets; custom '
                     'targets and SPARQL semantics are unsupported. Qualified min/max each form one SHACL component '
                     'including their shared value-shape/disjoint parameters. Pattern/flags and closed/ignoredProperties '
                     'are single components. Atom and tuple methods remain separate.')
    out['by_subset'] = {s: {f:_pool([r['views'][f]['global'] for r in records
        if r['subset']==s and r['views'][f] is not None]) for f in ('targets','paths','constraints')}
        for s in sorted({r['subset'] for r in records})}
    out['scope']='All computed cases, including partial extraction; inspect status counts and complete_only.'
    out['status_counts']={s:sum(r.get('status')==s for r in records) for s in sorted({r.get('status','unknown') for r in records})}
    if complete_view:
        out['complete_only']=dashboard([r for r in records if r.get('status')=='complete'],False)
    return out


def sparql(gold, prediction):
    def queries(text):
        if text is None:
            return None
        try:
            graph = Graph().parse(data=text,format='turtle')
            return {' '.join(str(q).split()) for pred in (SH.select,SH.ask) for q in graph.objects(None,pred)}
        except Exception:
            return None
    a,b = queries(gold),queries(prediction)
    return {'state':'unknown' if a is None or b is None else 'recorded',
            'syntactic_exact': scores(len(a&b),len(b-a),len(a-b)) if a is not None and b is not None else None,
            'semantic_equivalence':'undecidable',
            'criterion':'Whitespace-normalized query string equality only; no semantic implication.'}
