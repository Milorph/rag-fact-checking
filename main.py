

def main(input: str, k: int = 5) -> None:

    check_worthy = func_part1(input)
    if not check_worthy:

        print('The claim is not check-worthy')

        return

    evidence = func_part2(input, k)
    if evidence is None or len(evidence) == 0:

        print('No evidence found')
        
        return

    relationships = func_part3(input, evidence)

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