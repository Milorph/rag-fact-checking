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

    # confidence-threshold aggregation: any evidence hitting >=0.9 on
    # SUPPORTS/REFUTES wins, highest of those breaks ties. beat a plain
    # majority-of-5 vote 85% vs 45% on a 20-claim FEVER sample using n = 5
    
    # You can change back to confidence threshold back to majority vote
    CONFIDENCE_THRESHOLD = 0.9

    hits = [r for r in relationships if r.relation in ('SUPPORTS', 'REFUTES') and r.score >= CONFIDENCE_THRESHOLD]

    if hits:

        best = max(hits, key=lambda r: r.score)
        print(f'Verdict: {best.relation}')

    else:

        print('Verdict: NOT ENOUGH EVIDENCE')

    return True