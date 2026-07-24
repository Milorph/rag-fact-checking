from common import dataset

from claim_extraction import predict as step1
from src.part2 import informationretrieval as step2
import predict as step3


def pipeline(query: str, k: int = 5) -> bool:

    print(f'Claim: {query}')

    result1 = step1.func_part1(query)
    if result1 is None or not result1['check_worthy']:

        print('The claim is not check-worthy')

        return False

    evidence = step2.information_retrieval(q=query, k=k)
    if evidence is None or len(evidence) == 0:

        print('No evidence found')

        return False

    relationships = step3.func_part3(query, evidence)

    print('Relationships:')
    for r in relationships:

        print(f"\tEvidence: {r.evidence}")
        print(f"\tRelation: {r.relation}, Score: {r.score}")

    majority = len(evidence) // 2 + 1

    supports = [r for r in relationships if r.relation == 'SUPPORTS']
    refutes = [r for r in relationships if r.relation == 'REFUTES']

    if len(supports) >= majority:

        print('Verdict: SUPPORTS')

    elif len(refutes) >= majority:

        print('Verdict: REFUTES')

    else:

        print('Verdict: NOT ENOUGH EVIDENCE')

    return True