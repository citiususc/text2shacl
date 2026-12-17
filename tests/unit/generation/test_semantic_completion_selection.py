"""An unsafe artifact can never be selected as a best version."""
from text2shacl.composition.review_records import best_version
CHECKS=[]
def check(name,cond):
    CHECKS.append(bool(cond)); print(('PASS' if cond else 'FAIL')+': '+name)
def main():
    safe={'version':1,'validation_status':'INVALID','structurally_usable':True,'iri_safe':True}
    unsafe={**safe,'version':2,'validation_status':'VALID','iri_safe':False}
    check('unsafe version excluded',best_version([safe,unsafe])==safe)
    check('all unsafe means no version',best_version([unsafe]) is None)
    check('checks record excludes unsafe',best_version([{**safe,'checks':[{'layer':'IRI_SAFETY','code':'unauthorized_iri','status':'FAIL'}]}]) is None)
    assert all(CHECKS)
    print(f'{len(CHECKS)} checks, all passed')
if __name__=='__main__':main()
