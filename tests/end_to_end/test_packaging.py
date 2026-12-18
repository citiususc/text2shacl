"""Package resources and a provider-free installed workflow contract.

Can be copied to /tmp and run with the wheel-installed interpreter. No repo
paths are added to sys.path, so an installed test cannot accidentally use src/.
"""
from importlib import resources
from pathlib import Path
import sys

CHECKS = []


def check(name, condition):
    CHECKS.append(bool(condition))
    print(('ok  ' if condition else 'FAIL') + name)


def main():
    import text2shacl
    package = resources.files('text2shacl')
    expected = {'resources/guidance/default_shacl_generation_guidance.txt': None, 'resources/registries': '*.yaml',
                'resources/guidance': '*.txt', 'resources/prompts': '*/*.json',
                'resources/validation': '*.ttl'}
    for path, pattern in expected.items():
        target = package.joinpath(path)
        check('resource ' + path, target.is_file() if pattern is None else bool(list(Path(str(target)).glob(pattern))))
    check('no historical package imported', not any(n == 'shard' or n.startswith('shard.') for n in sys.modules))
    from langchain_core.messages import AIMessage
    from text2shacl.workflows import FullWorkflow, GenerationRequest

    class Fake:
        calls = 0
        def invoke(self, messages):
            self.calls += 1
            return AIMessage(content='{"constraints": []}')

    fake = Fake()
    result = FullWorkflow(models={'default': fake}).generate(GenerationRequest(
        constraint='Every Book has an ISBN.', ontology='@prefix owl: <http://www.w3.org/2002/07/owl#> . <urn:Book> a owl:Class .'))
    check('fake workflow completes and fails closed on empty decomposition', fake.calls > 0 and not result.valid)
    print('package imported from', text2shacl.__file__)
    ok = all(CHECKS)
    print(f"{len(CHECKS)} checks, {'all passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
