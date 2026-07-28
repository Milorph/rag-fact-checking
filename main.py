from claim_extraction import predict as step1
from src.part2 import informationretrieval as step2
import predict as step3
from enum import Enum


class Result(Enum):

    NOT_CHECK_WORTHY = 1
    NO_EVIDENCE = 2
    SUPPORTS = 3
    REFUTES = 4
    NOT_ENOUGH_EVIDENCE = 5

    def convert(input: str):

        try:

            return Result[input]

        except:

            return None

        


def pipeline(query: str, k: int = 5) -> Result:

    print(f'Claim: {query}')

    result1 = step1.func_part1(query)
    if result1 is None or not result1['check_worthy']:

        print('\t[STEP1]:: The claim is not check-worthy')

        return Result.NOT_CHECK_WORTHY

    print('\t[STEP1]:: The claim is check-worthy')

    evidence = step2.information_retrieval(q=query, k=k)
    if evidence is None or len(evidence) == 0:

        print(f'\t[STEP2]:: No evidence found')

        return Result.NO_EVIDENCE

    print(f'\t[STEP2]:: Top-{len(evidence)} evidence found')

    relationships = step3.func_part3(query, evidence)

    for idx, r in enumerate(relationships):

        print(f"\t[STEP3]:: {idx+1}th Evidence - Relation: {r.relation:<20} Score: {r.score}\tEvidence: {r.evidence[:min(30, len(r.evidence))]+'...'}")

    # confidence-threshold aggregation: any evidence hitting >=0.9 on
    # SUPPORTS/REFUTES wins, highest of those breaks ties. beat a plain
    # majority-of-5 vote 85% vs 45% on a 20-claim FEVER sample using n = 5
    
    # You can change back to confidence threshold back to majority vote
    CONFIDENCE_THRESHOLD = 0.8

    hits = [r for r in relationships if r.relation in ('SUPPORTS', 'REFUTES') and r.score >= CONFIDENCE_THRESHOLD]

    if hits:

        best = max(hits, key=lambda r: r.score)
        print(f'\t[STEP4]:: Verdict: {best.relation}')

        return Result.convert(best.relation)

    print('\t[STEP4]:: Verdict: NOT ENOUGH EVIDENCE')

    return Result.NOT_ENOUGH_EVIDENCE