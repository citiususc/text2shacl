"""Current layout: the full workflow, its registered variants (the ablations and few_shot, each a subclass of
full in one module under workflows/), and reusable phase-owned agents."""
from tests.support.paths import ROOT as TEST_ROOT
import ast
import importlib
import inspect
from pathlib import Path
import tempfile

ROOT = TEST_ROOT
SRC = ROOT / 'src' / 'text2shacl'
from text2shacl import workflows
from text2shacl.workflows.base import Agent, TranslationWorkflow

CHECKS = []
PHASES = ('understanding', 'generation', 'composition', 'review')
WORKFLOW_FILES = {'__init__.py', 'workflow.py', 'system_state.py'}
# The registered workflows (six systems, never flags on full) and the modules of full's variants.
SYSTEMS = ('few_shot', 'full', 'without_correction', 'without_decomposer', 'without_semantic_ir',
           'without_understanding')
VARIANT_MODULES = {'ablations.py', 'few_shot.py'}


def check(name, condition):
    CHECKS.append(bool(condition))
    print(('ok   ' if condition else 'FAIL ') + name)


def discover(package=None):
    package = Path(package) if package else SRC / 'workflows'
    return sorted(p.name for p in package.iterdir() if p.is_dir() and (p / 'workflow.py').is_file())


def imported(path):
    tree = ast.parse(path.read_text())
    return {n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}


def defined_agents(root):
    found = {}
    for phase in PHASES:
        for path in (root / phase).rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ClassDef) and any(isinstance(b.value if isinstance(b, ast.Subscript) else b, ast.Name)
                                                               and (b.value if isinstance(b, ast.Subscript) else b).id == 'Agent' for b in node.bases):
                    found.setdefault(node.name, []).append(path.relative_to(root).as_posix())
    return found


def registered_agents():
    """Implementation name -> its module path, over every registered workflow's agent specs whose implementation is
    an Agent class (a variant's specs name full's agents and the components it adds)."""
    import sys
    expected = {}
    for name in workflows.available_systems():
        cls = type(workflows.create_system(name))
        module = sys.modules[cls.__module__]
        for spec in cls.agent_specs:
            implementation = getattr(module, spec.implementation, None)
            if inspect.isclass(implementation) and issubclass(implementation, Agent):
                expected[spec.implementation] = (implementation.__module__.removeprefix('text2shacl.')
                                                 .replace('.', '/') + '.py')
    return expected


def layout_problems(root, expected):
    problems = []
    workflow = root / 'workflows' / 'full'
    entries = {p.name for p in workflow.iterdir() if p.name != '__pycache__'}
    for name in sorted(WORKFLOW_FILES - entries):
        problems.append('missing workflow file: ' + name)
    for name in sorted(entries - WORKFLOW_FILES):
        problems.append('unexpected workflow entry: ' + name)
    found = defined_agents(root)
    for name in sorted(set(found) | set(expected)):
        if found.get(name) != [expected.get(name)]:
            problems.append('agent ownership: ' + name)
    for phase in PHASES:
        for path in (root / phase).rglob('*.py'):
            names = imported(path)
            if any(n.split('.')[0] == 'langgraph' for n in names):
                problems.append('component imports LangGraph: ' + path.relative_to(root).as_posix())
            if any(n == 'text2shacl.workflows.full' or n.startswith('text2shacl.workflows.full.') for n in names):
                problems.append('component imports full: ' + path.relative_to(root).as_posix())
    return problems


def system_cls():
    return importlib.import_module('text2shacl.workflows.full.workflow').FullWorkflow


def main():
    systems = discover()
    check('workflow.py discovers exactly full', systems == ['full'])
    check('registry holds full (the default) and its registered variants', workflows.available_systems() == SYSTEMS
          and workflows.default_system() == workflows.resolve_system_name() == 'full')
    variants = [type(workflows.create_system(name)) for name in SYSTEMS if name != 'full']
    check('every variant is a subclass of full, under its own name, defined in workflows/',
          all(issubclass(c, system_cls()) and c.name in SYSTEMS and c.__module__.rsplit('.', 1)[-1] + '.py'
              in VARIANT_MODULES for c in variants))
    system = importlib.import_module('text2shacl.workflows.full.workflow')
    cls = system.FullWorkflow
    check('full exports and constructs its concrete workflow', issubclass(cls, TranslationWorkflow)
          and workflows.FullWorkflow is cls and importlib.import_module('text2shacl.workflows.full').FullWorkflow is cls
          and type(workflows.create_system('full')) is cls and cls.name == 'full')
    expected = {}
    classes = {}
    for spec in system.AGENT_SPECS:
        implementation = getattr(system, spec.implementation)
        classes[spec.agent_id] = implementation
        expected[spec.implementation] = implementation.__module__.removeprefix('text2shacl.').replace('.', '/') + '.py'
    variant_agents = registered_agents()
    check('the variants reuse full\'s agents unchanged (same implementation, same module)',
          all(variant_agents[k] == v for k, v in expected.items()))
    problems = layout_problems(SRC, variant_agents)
    check(f'one definition per agent, in its reusable phase; only orchestration under full: {problems}', not problems)
    check('every conceptual agent is an Agent with the declared identity and implementation',
          len(expected) == len(classes) == len(system.AGENT_SPECS)
          and all(inspect.isclass(c) and issubclass(c, Agent) and c.name == aid
                  and c.__module__.split('.')[1] in PHASES for aid, c in classes.items())
          and all(getattr(importlib.import_module(c.__module__), c.__name__) is c for c in classes.values()))
    described = cls().describe_execution_graph()
    installed = {n['id'] for n in described['technical']['nodes']}
    conceptual = {s.agent_id for n, s in system.NODE_SPECS.items() if n in installed and s.visual and s.agent_id}
    check('description names exactly the installed conceptual agents',
          {a['agent_id'] for a in described['agents']} == conceptual and conceptual <= set(classes))
    users = [p.relative_to(SRC).as_posix() for p in SRC.rglob('*.py')
             if any(n.split('.')[0] == 'langgraph' for n in imported(p))]
    check(f'LangGraph belongs only to full/workflow.py: {users}', users == ['workflows/full/workflow.py'])
    check('workflows has only registry, base, shared state, full and the variants\' modules',
          {p.name for p in (SRC / 'workflows').iterdir() if p.name != '__pycache__'}
          == {'__init__.py', 'base.py', 'registry.py', 'state.py', 'full', *VARIANT_MODULES})
    check('tracing is reusable infrastructure without LangGraph or a concrete workflow',
          all(not any(n.split('.')[0] == 'langgraph' or n.startswith('text2shacl.workflows.full')
                      for n in imported(p)) for p in (SRC / 'runtime' / 'tracing').rglob('*.py')))
    check('retired application package is absent and never imported', not (SRC / 'application').exists()
          and all(not any(n == 'text2shacl.application' or n.startswith('text2shacl.application.')
                          for n in imported(p)) for p in SRC.rglob('*.py')))
    with tempfile.TemporaryDirectory(prefix='layout-test-') as tmp:
        root = Path(tmp)
        full = root / 'workflows' / 'full'
        full.mkdir(parents=True)
        for name in WORKFLOW_FILES:
            (full / name).write_text('')
        phase = root / 'generation'
        phase.mkdir()
        (phase / 'planner.py').write_text('class PlannerAgent(Agent): pass\n')
        wanted = {'PlannerAgent': 'generation/planner.py'}
        check('valid temporary current layout is accepted', not layout_problems(root, wanted) and discover(root / 'workflows') == ['full'])
        (full / 'stray.py').write_text('')
        (full / 'system_state.py').unlink()
        (phase / 'duplicate.py').write_text('class PlannerAgent(Agent): pass\nclass UnregisteredAgent(Agent): pass\n')
        (phase / 'planner.py').write_text('import langgraph\nimport text2shacl.workflows.full.workflow\nclass PlannerAgent(Agent): pass\n')
        found = layout_problems(root, wanted)
        check('temporary violations detect missing/stray workflow files, duplicate/unregistered agents, graph and orchestrator imports',
              {'missing workflow file: system_state.py', 'unexpected workflow entry: stray.py',
               'agent ownership: PlannerAgent', 'agent ownership: UnregisteredAgent',
               'component imports LangGraph: generation/planner.py', 'component imports full: generation/planner.py'} <= set(found))
    print(f"{len(CHECKS)} checks, {'all passed' if all(CHECKS) else 'FAILED'}")
    return 0 if all(CHECKS) else 1


if __name__ == '__main__':
    raise SystemExit(main())
