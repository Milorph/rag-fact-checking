from common import dataset

from claim_extraction import predict as step1
from src.part2 import informationretrieval as step2
import predict as step3


def pipeline(query: str, k: int = 5) -> None:

    result1 = step1.func_part1(query)
    if result1 is None or not result1['check_worthy']:

        print('The claim is not check-worthy')

        return

    evidence = step2.information_retrieval(q=query, k=k)
    if evidence is None or len(evidence) == 0:

        print('No evidence found')
        
        return

    relationships = step3.func_part3(query, evidence)

    majority = len(evidence) // 2 + 1

    supports = [r for r in relationships if r.relation == 'SUPPORTS']
    if len(supports) >= majority:

        print('SUPPORTS')
        for support in supports:

            print(f"\tEvidence: {support.evidence}, Score: {support.score}")
        
        return

    refutes = [r for r in relationships if r.relation == 'REFUTES']
    if len(refutes) >= majority:

        print('REFUTES')
        for refute in refutes:

            print(f"\tEvidence: {refute.evidence}, Score: {refute.score}")

        return

    print('NOT ENOUGH EVIDENCE')

    return